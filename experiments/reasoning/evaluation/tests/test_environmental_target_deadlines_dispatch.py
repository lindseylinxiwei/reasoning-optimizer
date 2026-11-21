"""Offline integration checks: train reference, scorer dispatch and search quality."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from experiments.reasoning.evaluation import get_scorer
from experiments.reasoning.evaluation import sustainability_environmental_target_deadlines as ev

ROOT=Path(__file__).resolve().parents[4]
WORKLOAD='sustainability_environmental_target_deadlines'

class TargetDispatchTests(unittest.TestCase):
    def test_reference_and_registered_train_dispatch(self):
        expected=ROOT/'experiments/reasoning/data/sustainability_environmental_target_deadlines_train_expected_reduce.json'
        result=get_scorer(WORKLOAD)(str(expected),str(ev.DEFAULT_GROUND_TRUTH))
        self.assertEqual(result['document_count'],40)
        self.assertEqual(result['primary_metric'],'membership_micro_f1')
        self.assertEqual(result['membership_micro_f1'],1)
        # Exercise the real dispatcher without importing unrelated scorers that
        # download sentiment resources at import time.
        tree=ast.parse((ROOT/'experiments/reasoning/evaluation/utils.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_evaluate_func')
        ns={'label_free_container':lambda:False,'target_deadlines_evaluate':ev.evaluate_results}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'get-evaluate-func','exec'),ns)
        self.assertEqual(ns['get_evaluate_func'](WORKLOAD,'train')('test',expected)['membership_micro_f1'],1)
        with self.assertRaisesRegex(ValueError,"only for mode='train'"):
            ns['get_evaluate_func'](WORKLOAD,'test')

    def test_search_uses_membership_f1_and_rejects_missing_score(self):
        tree=ast.parse((ROOT/'docetl/mcts/mcts.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MCTS')
        init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        assign=next(n for n in ast.walk(init) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='dataset_metrics' for t in n.targets))
        holder=SimpleNamespace();exec(compile(ast.Module(body=[assign],type_ignores=[]),'metric-map','exec'),{'self':holder})
        self.assertEqual(holder.dataset_metrics[WORKLOAD],'membership_micro_f1')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_node')
        ns={'Node':object};exec(compile(ast.Module(body=[fn],type_ignores=[]),'evaluate-node','exec'),ns)
        node=SimpleNamespace(cost=1,parsed_yaml={'pipeline':{'output':{'path':'unused.json'}}},yaml_file_path='unused.yaml',get_id=lambda:'test',_log_inf_occurrence=Mock())
        search=SimpleNamespace(dataset_name=WORKLOAD,dataset_metrics=holder.dataset_metrics,evaluate_func=lambda *args:{'document_count':40,'membership_micro_f1':.6})
        self.assertEqual(ns['evaluate_node'](search,node),.6)
        search.evaluate_func=lambda *args:{'document_count':40}
        self.assertEqual(ns['evaluate_node'](search,node),float('-inf'))
        search.evaluate_func=lambda *args:{'membership_micro_f1':None}
        self.assertEqual(ns['evaluate_node'](search,node),float('-inf'))

    def test_pareto_uses_membership_f1(self):
        tree=ast.parse((ROOT/'experiments/reasoning/evaluation/utils.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='identify_pareto_frontier')
        ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'pareto','exec'),ns)
        rows=[{'file':'a','cost':1,'membership_micro_f1':.8,'document_exact_match_rate':.5},
              {'file':'b','cost':1,'membership_micro_f1':.6,'document_exact_match_rate':.9}]
        frontier=ns['identify_pareto_frontier'](rows,WORKLOAD)
        self.assertEqual([r['file'] for r in frontier if r['on_frontier']],['a'])

if __name__=='__main__':unittest.main()
