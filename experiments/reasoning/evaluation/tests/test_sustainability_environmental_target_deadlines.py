"""Offline regression cases for the final target-membership contract."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parent / 'sustainability_environmental_target_deadlines.py'
if not MODULE.exists():
    MODULE = Path(__file__).resolve().parents[1] / 'sustainability_environmental_target_deadlines.py'
spec = importlib.util.spec_from_file_location('target_evaluator_test', MODULE)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


class TargetEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.gt_file, self.src_file, self.audit_file, self.pred_file, self.map_file = [self.root / n for n in ['gt.json','source.json','gt_audit.json','pred.json','map.json']]
        self.source = [{'id':1,'tot_text_raw':'Emissions targets 2030 and 2040; water positive 2030.'},
                       {'id':2,'tot_text_raw':'All renewable electricity by 2025.'},
                       {'id':3,'tot_text_raw':'No environmental target deadline is given.'}]
        self.gold = [{'id':1,'targets':[{'topic':'emissions','target_year':2030},{'topic':'emissions','target_year':2040},{'topic':'water','target_year':2030}]},
                     {'id':2,'targets':[{'topic':'renewable_energy','target_year':2025}]}, {'id':3,'targets':[]}]
        self.audit = {'annotation_status':'synthetic test reference','documents':[]}
        for row,gt in zip(self.source,self.gold):
            text=row['tot_text_raw']; evidence=[{'start':0,'end':len(text),'text':text}]
            self.audit['documents'].append({'id':row['id'],'company':f"Company {row['id']}",
                'review_notes':'Synthetic test.','reviewed_topics':list(ev.TOPICS),
                'source_text_sha256':ev.sha256(text.encode()),
                'targets':[{**t,'reason':'Synthetic target.','needs_review':False,'evidence':copy.deepcopy(evidence)} for t in gt['targets']], 'exclusions':[]})
        self.perfect=[{'topic':'emissions','targets':[{'report_id':'1','target_year':2030},{'report_id':'1','target_year':2040}]},
                      {'topic':'water','targets':[{'report_id':'1','target_year':2030}]},
                      {'topic':'renewable_energy','targets':[{'report_id':'2','target_year':2025}]}]
        self.persist()

    def persist(self):
        self.gt_file.write_text(json.dumps(self.gold)); self.src_file.write_text(json.dumps(self.source))
        self.audit.update(source_sha256=ev.sha256(self.src_file.read_bytes()),ground_truth_sha256=ev.sha256(self.gt_file.read_bytes()))
        self.audit_file.write_text(json.dumps(self.audit))

    def score(self,pred,mapped=None):
        self.pred_file.write_text(json.dumps(pred))
        if mapped is not None:self.map_file.write_text(json.dumps(mapped))
        return ev.evaluate_results('test',self.pred_file,self.gt_file,self.src_file,audit_file=self.audit_file,
                                  map_results_file=self.map_file if mapped is not None else None)

    def test_perfect_multiple_topic_groups(self):
        r=self.score(self.perfect)
        self.assertEqual(r['membership_micro_f1'],1)
        self.assertEqual(r['membership_counts']['tp'],4)
        self.assertEqual(r['document_count'],3)
        self.assertEqual(r['document_exact_match_rate'],1)
        self.assertIsNone(r['per_topic']['waste']['f1'])
        self.assertEqual(r['output_diagnostics']['omitted_topics'],['waste'])

    def test_wrong_year_is_one_fp_and_one_fn(self):
        p=copy.deepcopy(self.perfect);p[0]['targets'][0]['target_year']=2020
        r=self.score(p)
        self.assertEqual(r['membership_counts'],{'tp':3,'fp':1,'fn':1,'precision':.75,'recall':.75,'f1':.75})
        self.assertEqual(r['missing_memberships'],[{'report_id':'1','topic':'emissions','target_year':2030}])

    def test_missing_milestone_not_collapsed_by_report(self):
        p=copy.deepcopy(self.perfect);p[0]['targets'].pop()
        self.assertAlmostEqual(self.score(p)['membership_micro_f1'],6/7)

    def test_wrong_topic_is_wrong_membership(self):
        p=copy.deepcopy(self.perfect);p[1]['topic']='waste'
        self.assertEqual(self.score(p)['membership_counts']['fp'],1)
        self.assertEqual(self.score(p)['membership_counts']['fn'],1)

    def test_micro_weighting_not_macro(self):
        r=self.score([self.perfect[0]])
        self.assertAlmostEqual(r['membership_micro_f1'],2/3)
        self.assertEqual(r['membership_counts']['fn'],2)

    def test_empty_and_missing_groups_penalize_recall(self):
        for p in [[],[{'topic':'emissions','targets':[]}]]:
            r=self.score(p);self.assertEqual(r['membership_micro_f1'],0);self.assertEqual(r['membership_counts']['fn'],4)
        self.assertTrue(self.score([])['output_diagnostics']['no_final_output'])

    def test_order_and_explicit_empty_groups(self):
        p=copy.deepcopy(self.perfect);p.reverse();p[-1]['targets'].reverse()
        p.append({'topic':'waste','targets':[]})
        self.assertEqual(self.score(p)['membership_micro_f1'],1)

    def test_one_topic_dict_supported(self):
        self.assertAlmostEqual(self.score(self.perfect[0])['membership_micro_f1'],2/3)

    def test_extra_negative_report_does_not_get_free_credit(self):
        p=copy.deepcopy(self.perfect);p.append({'topic':'waste','targets':[{'report_id':'3','target_year':2030}]})
        self.assertAlmostEqual(self.score(p)['membership_micro_f1'],8/9)

    def test_metadata_never_substitutes_for_predictions(self):
        p={'topic':'emissions','targets':[],'lineage':self.gold,'_counts_prereduce_x':500,'cost':10}
        self.assertEqual(self.score(p)['membership_micro_f1'],0)

    def test_wrong_prediction_types_and_missing_fields_fail(self):
        bad=[[{'topic':'emissions','targets':[{'report_id':1,'target_year':2030}]}],
             [{'topic':None,'targets':[]}], [{'topic':1,'targets':[]}],
             [{'topic':'','targets':[]}], [{'topic':'  ','targets':[]}],
             [{'topic':'emissions','targets':[{'report_id':'','target_year':2030}]}],
             [{'topic':'emissions','targets':[{'report_id':'  ','target_year':2030}]}],
             [{'topic':'emissions','targets':[{'report_id':'1'}]}],
             [{'topic':'emissions','targets':[{'report_id':'1','target_year':'2030'}]}],
             [{'topic':'emissions','targets':[{'report_id':'1','target_year':True}]}],
             [{'topic':'emissions','targets':[{'report_id':'1','target_year':2030.0}]}],
             [{'topic':'emissions','targets':[{'report_id':'1','target_year':2030,'quote':'x'}]}]]
        for p in bad:
            with self.subTest(p=p),self.assertRaises(ValueError):self.score(p)

    def test_wrong_output_shapes_fail(self):
        for p in [{},None,2,[None],{'target_index':[]},{'topic':'emissions','targets':{}}]:
            with self.subTest(p=p),self.assertRaises(ValueError):self.score(p)

    def test_map_diagnostic_cannot_replace_final_score(self):
        r=self.score([],self.gold)
        self.assertEqual(r['membership_micro_f1'],0)
        self.assertEqual(r['map_diagnostics']['membership_counts']['f1'],1)
        self.assertEqual(len(r['map_diagnostics']['reduction_dropped_memberships']),4)
        self.assertFalse(r['map_diagnostics']['reduce_matches_map_memberships'])

    def test_missing_map_rows_and_extra_fields(self):
        mapped=[{**self.gold[0],'tot_text_raw':'ignored'}]
        r=self.score(self.perfect,mapped)
        self.assertEqual(r['map_diagnostics']['missing_output_ids'],['2','3'])
        self.assertEqual(len(r['map_diagnostics']['reduction_added_memberships']),1)

    def test_invalid_map_ids_duplicate_rows_and_types_fail(self):
        cases=[self.gold+[self.gold[0]],[{'id':999,'targets':[]}],[{'id':1,'targets':None}],
               [{'id':1,'targets':[{'topic':'','target_year':2030}]}],
               [{'id':1,'targets':[{'topic':False,'target_year':2030}]}],
               [{'id':1,'targets':[{'topic':'safety','target_year':'2030'}]}],
               [{'id':1,'targets':[{'topic':'safety'}]}]]
        for mapped in cases:
            with self.subTest(mapped=mapped),self.assertRaises(ValueError):self.score(self.perfect,mapped)

    def test_unknown_topic_predictions_remain_false_positives(self):
        p=copy.deepcopy(self.perfect)+[
            {'topic':'health_and_safety','targets':[{'report_id':'1','target_year':2030}]},
            {'topic':'safety','targets':[{'report_id':'2','target_year':2025}]}]
        r=self.score(p)
        self.assertEqual(r['evaluator_version'],'1.1')
        self.assertEqual(r['membership_counts'],{'tp':4,'fp':2,'fn':0,
            'precision':2/3,'recall':1,'f1':.8})
        self.assertEqual(r['output_diagnostics']['unknown_topics'],['health_and_safety','safety'])
        self.assertEqual(r['per_topic']['safety']['fp'],1)
        self.assertFalse(r['per_topic']['safety']['is_reference_topic'])
        self.assertEqual(r['output_diagnostics']['invalid_membership_count'],2)
        self.assertEqual(len(r['extra_memberships']),2)

    def test_unknown_report_ids_are_scored_and_visible_in_aggregates(self):
        p=copy.deepcopy(self.perfect)
        p[0]['targets'].append({'report_id':'999','target_year':2030})
        p.append({'topic':'safety','targets':[{'report_id':'999','target_year':2040}]})
        r=self.score(p)
        self.assertEqual(r['document_count'],3)
        self.assertEqual(r['evaluated_report_count'],4)
        self.assertEqual(r['document_exact_match_rate'],.75)
        self.assertEqual(r['output_diagnostics']['unknown_report_ids'],['999'])
        extra=next(row for row in r['per_report'] if row['id']=='999')
        self.assertFalse(extra['is_reference_report'])
        self.assertIsNone(extra['company'])
        self.assertEqual(extra['membership_counts']['fp'],2)
        self.assertEqual(extra['expected_targets'],[])
        for count in ['tp','fp','fn']:
            self.assertEqual(sum(row['membership_counts'][count] for row in r['per_report']),r['membership_counts'][count])
            self.assertEqual(sum(row[count] for row in r['per_topic'].values()),r['membership_counts'][count])
        self.assertEqual(r['predicted_membership_count'],sum(row['predicted_count'] for row in r['per_topic'].values()))

    def test_unknown_labels_and_ids_are_not_normalized(self):
        p=copy.deepcopy(self.perfect)
        p[0]['targets'][0]['report_id']=' 1'
        p[1]['topic']='water '
        r=self.score(p)
        self.assertEqual(r['membership_counts']['tp'],2)
        self.assertEqual(r['membership_counts']['fp'],2)
        self.assertEqual(r['membership_counts']['fn'],2)
        self.assertEqual(r['output_diagnostics']['unknown_report_ids'],[' 1'])
        self.assertEqual(r['output_diagnostics']['unknown_topics'],['water '])

    def test_duplicate_final_groups_and_triples_score_the_union(self):
        p=copy.deepcopy(self.perfect)
        p[0]['targets'].append(copy.deepcopy(p[0]['targets'][0]))
        p.append(copy.deepcopy(p[0]))
        p.append({'topic':'emissions','targets':[]})
        r=self.score(p)
        self.assertEqual(r['membership_micro_f1'],1)
        d=r['output_diagnostics']
        self.assertEqual(d['duplicate_topic_group_count'],2)
        self.assertEqual(d['raw_membership_count'],8)
        self.assertEqual(d['unique_membership_count'],4)
        self.assertEqual(d['duplicate_membership_count'],4)
        self.assertEqual(d['duplicate_memberships'][0],{
            'report_id':'1','topic':'emissions','target_year':2030,'occurrences':4,'duplicate_count':3})
        self.assertEqual(d['duplicate_memberships'][1]['occurrences'],2)
        self.assertEqual(d['empty_topic_groups'],['emissions'])

    def test_duplicate_unknown_predictions_are_one_false_positive_per_triple(self):
        bad={'topic':'safety','targets':[{'report_id':'999','target_year':2030}]*2}
        r=self.score(copy.deepcopy(self.perfect)+[bad,bad])
        self.assertEqual(r['membership_counts']['fp'],1)
        self.assertAlmostEqual(r['membership_micro_f1'],8/9)
        self.assertEqual(r['output_diagnostics']['invalid_membership_count'],1)
        self.assertEqual(r['output_diagnostics']['duplicate_membership_count'],3)

    def test_unknown_empty_group_is_visible_but_adds_no_membership(self):
        r=self.score(copy.deepcopy(self.perfect)+[{'topic':'safety','targets':[]}])
        self.assertEqual(r['membership_micro_f1'],1)
        self.assertEqual(r['output_diagnostics']['unknown_topics'],['safety'])
        self.assertEqual(r['per_topic']['safety']['predicted_count'],0)
        self.assertIsNone(r['per_topic']['safety']['f1'])

    def test_map_unknown_topics_and_duplicate_pairs_are_diagnostics(self):
        mapped=copy.deepcopy(self.gold)
        mapped[0]['targets']*=2
        mapped[0]['targets'] += [{'topic':'safety','target_year':2025}]*2
        r=self.score(self.perfect,mapped)
        self.assertEqual(r['membership_micro_f1'],1)
        d=r['map_diagnostics']
        self.assertEqual(d['membership_counts']['fp'],1)
        self.assertAlmostEqual(d['membership_counts']['f1'],8/9)
        self.assertEqual(d['duplicate_membership_count'],4)
        self.assertEqual(d['raw_membership_count'],9)
        self.assertEqual(d['unique_membership_count'],5)
        self.assertEqual(d['unknown_topics'],['safety'])
        self.assertEqual(d['reduction_dropped_memberships'],[
            {'report_id':'1','topic':'safety','target_year':2025}])

    def test_unknown_predictions_survive_review_sensitivity_filter(self):
        self.audit['documents'][0]['targets'][0]['needs_review']=True;self.persist()
        p=copy.deepcopy(self.perfect)
        p[0]['targets'].pop(0)
        p.append({'topic':'safety','targets':[{'report_id':'1','target_year':2030},
                                             {'report_id':'999','target_year':2030}]})
        r=self.score(p)
        self.assertEqual(r['membership_counts']['fp'],2)
        self.assertEqual(r['excluding_review_flagged_memberships']['fp'],2)
        self.assertEqual(r['excluding_review_flagged_memberships']['fn'],0)
        self.assertEqual(r['excluding_review_flagged_memberships']['f1'],.75)

    def test_reference_unknown_topics_and_duplicate_targets_remain_errors(self):
        self.gold[0]['targets'][0]['topic']='safety';self.persist()
        with self.assertRaisesRegex(ValueError,'Unknown topic'):
            self.score(self.perfect)
        self.gold[0]['targets'][0]['topic']='emissions'
        self.gold[0]['targets'].append(copy.deepcopy(self.gold[0]['targets'][0]));self.persist()
        with self.assertRaisesRegex(ValueError,'duplicate target'):
            self.score(self.perfect)

    def test_flags_change_only_sensitivity_score(self):
        self.audit['documents'][0]['targets'][0]['needs_review']=True;self.persist()
        p=copy.deepcopy(self.perfect);p[0]['targets'].pop(0)
        r=self.score(p)
        self.assertAlmostEqual(r['membership_micro_f1'],6/7)
        self.assertEqual(r['excluding_review_flagged_memberships']['f1'],1)
        self.assertEqual(len(r['review_flagged_memberships']),1)

    def test_flagged_unknown_deadline_masks_whole_report_topic_only(self):
        text=self.source[2]['tot_text_raw']
        self.audit['documents'][2]['exclusions']=[{'topic':'waste','reason':'Deadline is unreadable.','needs_review':True,'evidence':[{'start':0,'end':len(text),'text':text}]}]
        self.persist();p=copy.deepcopy(self.perfect)+[{'topic':'waste','targets':[{'report_id':'3','target_year':2030}]}]
        r=self.score(p);self.assertAlmostEqual(r['membership_micro_f1'],8/9);self.assertEqual(r['excluding_review_flagged_memberships']['f1'],1)

    def test_flagged_exclusion_ignores_only_its_exact_triple(self):
        text=self.source[2]['tot_text_raw']
        self.audit['documents'][2]['exclusions']=[{'topic':'waste','target_year':2030,
            'reason':'Date association is ambiguous.','needs_review':True,
            'evidence':[{'start':0,'end':len(text),'text':text}]}]
        self.persist()
        p=copy.deepcopy(self.perfect)+[{'topic':'waste','targets':[
            {'report_id':'3','target_year':2030},{'report_id':'3','target_year':2040}]}]
        r=self.score(p)
        self.assertEqual(r['membership_counts']['fp'],2)
        self.assertEqual(r['excluding_review_flagged_memberships']['fp'],1)
        self.assertAlmostEqual(r['excluding_review_flagged_memberships']['f1'],8/9)

    def test_empty_gold_and_prediction_is_undefined_f1(self):
        for row,doc in zip(self.gold,self.audit['documents']):row['targets']=[];doc['targets']=[]
        self.persist();self.assertIsNone(self.score([])['membership_micro_f1'])

    def test_source_hash_and_offsets_enforced(self):
        self.src_file.write_text('[]')
        with self.assertRaises(ValueError):self.score(self.perfect)
        self.persist();self.audit['documents'][0]['targets'][0]['evidence'][0]['start']=1;self.persist()
        with self.assertRaisesRegex(ValueError,'offset mismatch'):self.score(self.perfect)

    def test_reference_audit_target_agreement(self):
        self.audit['documents'][0]['targets'].pop();self.persist()
        with self.assertRaisesRegex(ValueError,'target mismatch'):self.score(self.perfect)

    def test_all_topics_must_be_reviewed(self):
        self.audit['documents'][0]['reviewed_topics'].pop();self.persist()
        with self.assertRaisesRegex(ValueError,'all four topics'):self.score(self.perfect)

    def test_hash_checks_with_matching_ids(self):
        tampered=copy.deepcopy(self.source);tampered[0]['tot_text_raw']+=' changed'
        self.src_file.write_text(json.dumps(tampered))
        with self.assertRaisesRegex(ValueError,'Source file hash mismatch'):self.score(self.perfect)
        self.persist();self.gt_file.write_text(self.gt_file.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'Ground-truth hash mismatch'):self.score(self.perfect)
        self.persist();self.audit['documents'][0]['source_text_sha256']='bad';self.persist()
        with self.assertRaisesRegex(ValueError,'Source text hash mismatch'):self.score(self.perfect)

    def test_duplicate_json_keys_fail_in_prediction_and_reference(self):
        self.pred_file.write_text('[{"topic":"emissions","targets":[{"report_id":"1","target_year":2040,"target_year":2030}]}]')
        with self.assertRaisesRegex(ValueError,'Duplicate JSON key'):
            ev.evaluate_results('test',self.pred_file,self.gt_file,self.src_file,audit_file=self.audit_file)
        with self.assertRaisesRegex(ValueError,'Duplicate JSON key'):
            ev.load_json('{"id":1,"id":2}')

    def test_cli_will_not_overwrite_hardlinked_input(self):
        self.pred_file.write_text(json.dumps(self.perfect));alias=self.root/'linked.json'
        os.link(self.gt_file,alias);before=self.gt_file.read_bytes()
        with self.assertRaises(SystemExit):
            ev.main([str(self.pred_file),'--ground-truth',str(self.gt_file),'--source',str(self.src_file),'--audit',str(self.audit_file),'--output',str(alias)])
        self.assertEqual(self.gt_file.read_bytes(),before)

    def test_cli_will_not_overwrite_an_input(self):
        self.pred_file.write_text(json.dumps(self.perfect))
        with self.assertRaises(SystemExit):ev.main([str(self.pred_file),'--ground-truth',str(self.gt_file),'--source',str(self.src_file),'--audit',str(self.audit_file),'--output',str(self.gt_file)])


if __name__=='__main__':unittest.main()
