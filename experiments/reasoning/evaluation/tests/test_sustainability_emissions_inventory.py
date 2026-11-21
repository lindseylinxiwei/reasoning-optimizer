"""Offline regressions for numerical semantics, evidence diagnostics, and ID coverage."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.reasoning.evaluation import sustainability_emissions_inventory as ev


class QuantityTests(unittest.TestCase):
    def assertCounts(self, pred, truth, tp, fp, fn):
        result = ev.compare_numbers(pred, truth)
        self.assertEqual((result['tp'],result['fp'],result['fn']), (tp,fp,fn), result)

    def test_synonyms_and_grouping(self):
        self.assertCounts('5226 metric tonnes of CO₂ equivalent', '5,226 tCO2e',1,0,0)
        self.assertCounts('57,256 CO2E metric tons','57256 tCO2e',1,0,0)
        self.assertCounts('27.560,98 tCO2eq','27,560.98 tonnes CO2e',1,0,0)
        self.assertCounts('3 483 tonnes CO2e','3,483 tCO2e',1,0,0)

    def test_long_decimal_precision(self):
        self.assertCounts('22,192.9316 t-CO2e','22192.9316 metric tons CO2e',1,0,0)
        self.assertCounts('22,192.9317 tCO2e','22,192.9316 tCO2e',0,1,1)

    def test_units_scale_and_gas_must_match(self):
        for pred in ('55.7 tCO2e','55.7 million tCO2','55,700,000 tCO2e','55.7','55.7 million tCO2e/employee'):
            with self.subTest(pred=pred): self.assertCounts(pred,'55.7 million metric tons CO2e',0,1,1)

    def test_qualifiers(self):
        self.assertCounts('estimated 24 MTCO2e','24 tCO2e',1,0,0)
        self.assertCounts('about 24 tCO2e','approximately 24 tCO2e',1,0,0)
        self.assertCounts('<24 tCO2e','24 tCO2e',0,1,1)
        self.assertCounts('about 24 tCO2e','24 tCO2e',0,1,1)

    def test_two_methods_order_partial_swapped_and_duplicate(self):
        gt='Location-based: 43,445 tCO2e; market-based: 7,715 tCO2e'
        self.assertCounts('Market-based: 7715 tCO2e; location-based: 43445 tCO2e',gt,2,0,0)
        self.assertCounts('Market-based: 7715 tCO2e Location-based: 43445 tCO2e',gt,2,0,0)
        self.assertCounts('market-based: 7,715 tCO2e',gt,1,0,1)
        self.assertCounts('7,715 tCO2e',gt,0,1,2)
        self.assertCounts('Market-based: 43445 tCO2e; location-based: 7715 tCO2e',gt,0,2,2)
        self.assertCounts('Location-based: 43445 tCO2e; Location-based: 43445 tCO2e',gt,1,1,1)

    def test_single_method_optional_but_not_wrong(self):
        self.assertCounts('100 tCO2e','market-based: 100 tCO2e',1,0,0)
        self.assertCounts('location-based: 100 tCO2e','market-based: 100 tCO2e',0,1,1)

    def test_extra_claims_not_silently_discarded(self):
        self.assertCounts('10 tCO2e; unparseable extra claim','10 tCO2e',1,1,0)
        self.assertCounts('2021: 10 tCO2e','10 tCO2e',0,1,1)
        self.assertCounts('0 tCO2e','',0,1,0)
        self.assertCounts('','10 tCO2e',0,0,1)

    def test_jaccard_half_and_empty(self):
        self.assertEqual(ev.jaccard('a b','a b c d'),.5)
        self.assertEqual(ev.jaccard('',''),0)
        self.assertEqual(ev.jaccard('Scope 1 emissions','emissions scope 1'),1)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pred_path = Path(self.tmp.name)/'predictions.json'
        self.gt = json.loads(ev.DEFAULT_GROUND_TRUTH.read_text())
        self.positive_slots = sum(bool(r[s]["number"]) for r in self.gt for s in ev.SCOPES)

    def evaluate(self, rows):
        self.pred_path.write_text(json.dumps(rows))
        return ev.evaluate_results('test',self.pred_path)

    def test_reference_integrity_and_perfect_output(self):
        result=self.evaluate(self.gt)
        self.assertEqual(result['document_count'],40)
        self.assertEqual(result['scope_count'],80)
        self.assertEqual(result['number_micro_f1'],1)
        self.assertEqual(result['joint_micro_f1'],1)
        self.assertEqual(result['combined_score'],1)
        self.assertEqual(result['primary_metric'],'combined_score')
        self.assertTrue(all(r['source_grounded'] for d in result['per_report'] for r in d['scopes'].values() if r['quote_present']))
        self.assertEqual(result['metrics']['reference_overlap_recall']['rate'],1)
        self.assertEqual(set(result['metrics']), {'combined_score','joint_micro_f1','number_micro_f1','reference_overlap_recall','reference_overlap_precision'})
        self.assertEqual(result['metrics']['reference_overlap_precision']['rate'],1)

    def test_all_omitted_counts_all_40_and_positive_false_negatives(self):
        result=self.evaluate([])
        self.assertEqual(len(result['missing_output_ids']),40)
        self.assertEqual(result['number_micro_f1'],0)
        self.assertEqual(result['combined_score'],0)
        self.assertEqual(result['joint_micro_f1'],0)
        self.assertEqual(sum(r['numbers']['fn'] for d in result['per_report'] for r in d['scopes'].values()),39)
        self.assertEqual(result['metrics']['reference_overlap_precision']['denominator'],0)
        self.assertIsNone(result['metrics']['reference_overlap_precision']['rate'])
        self.assertEqual(result['metrics']['reference_overlap_recall']['denominator'],self.positive_slots)
        self.assertEqual(result['metrics']['reference_overlap_recall']['rate'],0)

    def test_overlap_threshold_is_inclusive_in_scores_and_diagnostics(self):
        for score, expected in ((.4999, 0), (.5, 1), (.5001, 1)):
            with self.subTest(score=score), patch.object(ev, 'jaccard', return_value=score):
                result = self.evaluate(self.gt)
            self.assertEqual(result['joint_micro_f1'],expected)
            self.assertAlmostEqual(result['combined_score'],.8+.2*expected)
            self.assertEqual(result['metrics']['reference_overlap_recall']['rate'], expected)
            self.assertEqual(result['metrics']['reference_overlap_precision']['rate'], expected)
            self.assertEqual(result['error_counts'].get('low_reference_overlap', 0), 0 if expected else self.positive_slots)
            # A matched, unflagged reference must not enter alternative-quote review.
            flagged={(r['id'], r['scope']) for r in result['review_flagged_slots']}
            unflagged=[r for r in result['pending_evidence_review'] if (r['id'], r['scope']) not in flagged]
            self.assertEqual(bool(unflagged), not bool(expected))

    def test_omitting_negative_records_does_not_reduce_number_score(self):
        rows=[r for r in self.gt if any(r[s]['number'] for s in ev.SCOPES)]
        result=self.evaluate(rows)
        self.assertEqual(result['number_micro_f1'],1)
        self.assertEqual(result['document_count'],40)
        self.assertGreater(len(result['missing_output_ids']),0)

    def test_source_grounding_independent_of_number_and_jaccard(self):
        rows=copy.deepcopy(self.gt)
        slot=next(r['scope_1'] for r in rows if r['scope_1']['number'])
        slot['span']+=' This invented closing sentence is not in the source.'
        result=self.evaluate(rows)
        self.assertEqual(result['number_micro_f1'],1)
        self.assertEqual(result['error_counts']['quote_not_verbatim_in_source'],1)
        self.assertTrue(any(r['source_grounded'] is False for d in result['per_report'] for r in d['scopes'].values()))
        # A high-overlap fabricated suffix still passes overlap, proving the two
        # metrics cannot substitute for one another.
        self.assertEqual(result['metrics']['reference_overlap_recall']['rate'],1)

    def test_grounded_unrelated_quote_is_not_evidence(self):
        rows=copy.deepcopy(self.gt)
        source={r['id']:r['tot_text_raw'] for r in json.loads(ev.DEFAULT_SOURCE.read_text())}
        row=next(r for r in rows if r['scope_1']['number'])
        row['scope_1']['span']=source[row['id']][:100]
        result=self.evaluate(rows)
        self.assertTrue(all(r['source_grounded'] for d in result['per_report'] for r in d['scopes'].values() if r['quote_present']))
        self.assertLess(result['metrics']['reference_overlap_recall']['rate'],1)
        self.assertTrue(result['pending_evidence_review'])

    def test_duplicate_unknown_and_malformed_ids_fail(self):
        for rows in ([self.gt[0],self.gt[0]],[{'id':'unknown'}],[{'scope_1':{}}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError): self.evaluate(rows)

    def test_schema_errors_fail_instead_of_becoming_abstentions(self):
        for change in ({'number':123,'span':''},{'number':''},None):
            rows=copy.deepcopy(self.gt);rows[0]['scope_1']=change
            with self.subTest(change=change), self.assertRaises(ValueError): self.evaluate(rows)

    def test_changed_reference_source_or_offsets_fail(self):
        audit_path=ev.DEFAULT_GROUND_TRUTH.with_name(ev.DEFAULT_GROUND_TRUTH.stem+'_audit.json')
        audit=json.loads(audit_path.read_text())
        altered=Path(self.tmp.name)/'audit.json'
        audit['source_sha256']='bad';altered.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError,'Source file hash'): ev.load_reference(ev.DEFAULT_GROUND_TRUTH,ev.DEFAULT_SOURCE,altered)
        audit=json.loads(audit_path.read_text());audit['ground_truth_sha256']='bad';altered.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError,'Ground-truth hash'): ev.load_reference(ev.DEFAULT_GROUND_TRUTH,ev.DEFAULT_SOURCE,altered)
        audit=json.loads(audit_path.read_text());audit['documents'][0]['scopes']['scope_1']['accepted_spans'][0]['start']+=1;altered.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError,'offset mismatch'): ev.load_reference(ev.DEFAULT_GROUND_TRUTH,ev.DEFAULT_SOURCE,altered)


if __name__=='__main__':
    unittest.main()
