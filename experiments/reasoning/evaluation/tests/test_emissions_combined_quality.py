"""Offline scoring and search-dispatch regressions; never instantiate an LLM/search."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from experiments.reasoning.evaluation import get_scorer
from experiments.reasoning.evaluation import sustainability_emissions_inventory as ev

ROOT=Path(__file__).resolve().parents[4]

class CombinedQualityTests(unittest.TestCase):
    def row(self,pred,truth,passes):
        return {'numbers':ev.compare_numbers(pred,truth),'reference_overlap_pass':passes,
                'expected_present':bool(truth),'quote_present':True}

    def test_correct_number_without_matching_evidence_gets_partial_credit(self):
        row=self.row('10 tCO2e','10 tCO2e',False)
        self.assertEqual(ev.joint_counts(row['numbers'],False),{'tp':0,'fp':1,'fn':1})
        m=ev.summarize([row])
        self.assertEqual(m['number_micro_f1'],1)
        self.assertEqual(m['joint_micro_f1'],0)
        self.assertEqual(m['combined_score'],.8)

    def test_wrong_value_or_missing_unit_gets_no_bonus_for_perfect_quote(self):
        for value in ['11 tCO2e','10','10 tCO2']:
            with self.subTest(value=value):
                m=ev.summarize([self.row(value,'10 tCO2e',True)])
                self.assertEqual(m['combined_score'],0)
                self.assertEqual(m['joint_micro_f1'],0)

    def test_evidence_cannot_be_borrowed_from_another_scope(self):
        rows=[self.row('10 tCO2e','10 tCO2e',False),self.row('30 tCO2e','20 tCO2e',True)]
        m=ev.summarize(rows)
        self.assertEqual(m['number_micro_f1'],.5)
        self.assertEqual(m['joint_micro_f1'],0)
        self.assertEqual(m['combined_score'],.4)

    def test_partial_scope_two_match_preserves_quantity_denominators(self):
        row=self.row('Market-based: 10 tCO2e; location-based: 21 tCO2e',
                     'Market-based: 10 tCO2e; location-based: 20 tCO2e',True)
        self.assertEqual(ev.joint_counts(row['numbers'],True),{'tp':1,'fp':1,'fn':1})
        self.assertEqual(ev.summarize([row])['combined_score'],.5)
        self.assertEqual(ev.joint_counts(row['numbers'],False),{'tp':0,'fp':2,'fn':2})

    def test_micro_aggregation_and_empty_negative_slots(self):
        rows=[self.row('10 tCO2e','10 tCO2e',True),
              self.row('market-based: 10 tCO2e; location-based: 20 tCO2e',
                       'market-based: 10 tCO2e; location-based: 20 tCO2e',False)]
        m=ev.summarize(rows)
        self.assertAlmostEqual(m['joint_micro_f1'],1/3)
        self.assertAlmostEqual(m['combined_score'],.8+.2/3)
        rows.extend([self.row('','',False)]*100)
        self.assertEqual(ev.summarize(rows)['combined_score'],m['combined_score'])
        self.assertIsNone(ev.summarize([])['combined_score'])


class SearchQualityDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Execute the actual metric assignment and evaluation method in isolation.
        # Loading the whole search module imports unrelated remote services; this
        # tests dispatch without running constructors, model calls, or a search.
        tree=ast.parse((ROOT/'docetl/mcts/mcts.py').read_text())
        klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MCTS')
        init=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        assignment=next(n for n in ast.walk(init) if isinstance(n,ast.Assign) and
                        any(isinstance(t,ast.Attribute) and t.attr=='dataset_metrics' for t in n.targets))
        holder=SimpleNamespace();exec(compile(ast.Module(body=[assignment],type_ignores=[]),'mcts-map','exec'),{'self':holder})
        cls.metric_map=holder.dataset_metrics
        fn=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_node')
        ns={'Node':object};exec(compile(ast.Module(body=[fn],type_ignores=[]),'mcts-evaluate','exec'),ns)
        cls.evaluate_node=staticmethod(ns['evaluate_node'])
        cls.utils_tree=ast.parse((ROOT/'experiments/reasoning/evaluation/utils.py').read_text())

    def node(self):
        return SimpleNamespace(cost=1,parsed_yaml={'pipeline':{'output':{'path':'unused.json'}}},
                               yaml_file_path='unused.yaml',get_id=lambda:'test',_log_inf_occurrence=Mock())

    def test_mcts_uses_combined_score_not_first_numeric_metric(self):
        search=SimpleNamespace(dataset_name='sustainability_emissions_inventory',dataset_metrics=self.metric_map,
                               evaluate_func=lambda *a:{'number_micro_f1':.99,'combined_score':.42})
        self.assertEqual(self.evaluate_node(search,self.node()),.42)

    def test_mcts_rejects_legacy_result_without_quality(self):
        search=SimpleNamespace(dataset_name='sustainability_emissions_inventory',dataset_metrics=self.metric_map,
                               evaluate_func=lambda *a:{'number_micro_f1':.99})
        node=self.node();self.assertEqual(self.evaluate_node(search,node),float('-inf'))
        node._log_inf_occurrence.assert_called_once()

    def test_pareto_reporting_uses_combined_quality(self):
        fn=next(n for n in self.utils_tree.body if isinstance(n,ast.FunctionDef) and n.name=='identify_pareto_frontier')
        ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'pareto-report','exec'),ns)
        rows=[{'file':'high-number','cost':1,'number_micro_f1':.99,'combined_score':.5},
              {'file':'high-quality','cost':1,'number_micro_f1':.8,'combined_score':.7}]
        result=ns['identify_pareto_frontier'](rows,'sustainability_emissions_inventory')
        self.assertEqual([r['file'] for r in result if r['on_frontier']],['high-quality'])

    def test_registry_and_search_scorer_use_new_formula(self):
        rows=json.loads(ev.DEFAULT_GROUND_TRUTH.read_text())
        for row in rows:
            for scope in ev.SCOPES: row[scope]['span']=''
        # Numbers remain perfect, while all evidence is missing: expected Q=.8.
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'output.json';p.write_text(json.dumps(rows))
            registered=get_scorer('sustainability_emissions_inventory')(str(p),str(ev.DEFAULT_GROUND_TRUTH))
            self.assertEqual(registered['combined_score'],.8)
            fn=next(n for n in self.utils_tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_evaluate_func')
            ns={'label_free_container':lambda:False,'emissions_inventory_evaluate':ev.evaluate_results}
            exec(compile(ast.Module(body=[fn],type_ignores=[]),'search-scorer','exec'),ns)
            result=ns['get_evaluate_func']('sustainability_emissions_inventory','train')('test',str(p))
            search=SimpleNamespace(dataset_name='sustainability_emissions_inventory',dataset_metrics=self.metric_map,
                                   evaluate_func=lambda *a:result)
            self.assertEqual(self.evaluate_node(search,self.node()),.8)
            self.assertEqual(result['joint_counts']['tp'],0)
            self.assertEqual(result['joint_counts']['fp'],39)
            self.assertEqual(result['joint_counts']['fn'],39)

if __name__=='__main__':unittest.main()
