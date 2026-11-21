"""Run the environmental target deadlines map-unnest-reduce baseline on train40 with an auditable call ledger."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import inspect
import os
import shutil
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

MODELS = ('gemini-3.1-flash-lite', 'gemini-3.7-flash')
TOPICS = ('emissions', 'renewable_energy', 'water', 'waste')
MAP_OP = 'extract_environmental_target_deadlines'
UNNEST_OP = 'unnest_environmental_targets'
REDUCE_OP = 'aggregate_environmental_targets_by_topic'


def load_pricing(path, model):
    pricing = json.loads(path.read_text())
    if pricing.get('model') not in (model, 'gemini/' + model):
        raise ValueError('Pricing model does not match the requested endpoint')
    for key in ('input_per_million', 'cached_input_per_million', 'output_including_thinking_per_million'):
        if type(pricing.get(key)) not in (int, float) or not 0 <= pricing[key] < float('inf'):
            raise ValueError(f'Invalid required pricing field: {key}')
    for key in ('max_input_tokens', 'max_output_tokens'):
        if type(pricing.get(key)) is not int or pricing[key] <= 0:
            raise ValueError(f'Invalid required model limit: {key}')
    if not all(isinstance(pricing.get(k), str) and pricing[k] for k in ('source', 'verified_date')):
        raise ValueError('Pricing needs source and verified_date')
    allowed = pricing.get('expected_provider_models')
    if not isinstance(allowed, list) or not allowed or not all(isinstance(x, str) and x for x in allowed):
        raise ValueError('Pricing requires exact expected_provider_models')
    return pricing


def reduce_groups(rows, prompt_template, render):
    # Preserve ordered rows, including multiple deadline years for the same ID.
    grouped = {}
    for row in rows:
        topic = row['topic']
        if not isinstance(topic, str) or not topic.strip():
            raise RuntimeError('Reduction requires a nonempty string topic')
        grouped.setdefault(topic, []).append({k: row[k] for k in ('id', 'topic', 'target_year')})
    return {topic: {'rows': group, 'prompt': render(prompt_template,
            {'inputs': group, 'reduce_key': {'topic': topic}})} for topic, group in grouped.items()}


def provider_transform_hook(original):
    signature = inspect.signature(original)
    def transform(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        raw = bound.arguments['raw_response'].json()
        response = original(self, *args, **kwargs)
        response._hidden_params['baseline_provider_model'] = raw.get('modelVersion')
        response._hidden_params['baseline_raw_usage'] = copy.deepcopy(raw.get('usageMetadata'))
        return response
    return transform



def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(rows):
    return [{k: v for k, v in row.items() if k != "tot_text_raw" and not k.startswith("_observability_")} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pricing-json", required=True, type=Path, help="Verified per-model rates, limits and expected provider modelVersions")
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume-map-from", type=Path, help="Reuse verified all40 map checkpoint from a prior run; execute real unnest and reduce only")
    parser.add_argument("--pipeline", type=Path, help="Alternative DocETL YAML; baseline by default")
    parser.add_argument("--ground-truth", type=Path, help="Pinned scoring reference; defaults to current train reference")
    args = parser.parse_args()
    pricing = load_pricing(args.pricing_json, args.model)
    root = args.repo_root or Path(__file__).resolve().parents[2]
    if not (root / "docetl/runner.py").is_file():
        raise SystemExit(f"Not the repository root: {root}; pass --repo-root")
    root = root.resolve()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite a nonempty run directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    from dotenv import load_dotenv
    load_dotenv(root / ".env", override=True)
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["DOCETL_HOME_DIR"] = str(out / "cache")
    import yaml
    base_path = args.pipeline or root / "experiments/reasoning/pipelines/sustainability_environmental_target_deadlines.yaml"
    base_path = base_path if base_path.is_absolute() else root / base_path
    gt_path = args.ground_truth or root / "experiments/reasoning/data/sustainability_environmental_target_deadlines_train_gt.json"
    gt_path = gt_path if gt_path.is_absolute() else root / gt_path
    audit_path = gt_path.with_name(gt_path.stem + "_audit.json")
    config = copy.deepcopy(yaml.safe_load(base_path.read_text()))
    source = Path(config["datasets"]["company_reports"]["path"])
    source = source if source.is_absolute() else root / source
    docs = json.loads(source.read_text())
    if len(docs) != 40 or len({d['id'] for d in docs}) != 40:
        raise SystemExit("Expected exactly 40 distinct train report IDs")
    if any(set(d) != {"id", "tot_text_raw"} or not d['tot_text_raw'] for d in docs):
        raise SystemExit("Expected label-free id/tot_text_raw input records")
    expected_ops = [(MAP_OP, 'map'), (UNNEST_OP, 'unnest'), (REDUCE_OP, 'reduce')]
    if [(op['name'], op['type']) for op in config['operations']] != expected_ops:
        raise SystemExit('This runner requires the unchanged environmental target deadlines map-unnest-reduce baseline')
    if config['operations'][2]['reduce_key'] != 'topic':
        raise SystemExit('Expected topic-specific reduction')
    # Freeze all scoring inputs before any provider calls. Reference data never enters prompts.
    reference = out / 'reference'
    reference.mkdir()
    shutil.copyfile(base_path, out / 'base_pipeline.yaml')
    shutil.copyfile(source, reference / 'source.json')
    shutil.copyfile(gt_path, reference / gt_path.name)
    shutil.copyfile(audit_path, reference / audit_path.name)
    source, gt_path, audit_path = reference / 'source.json', reference / gt_path.name, reference / audit_path.name
    evaluator_path = root / 'experiments/reasoning/evaluation/sustainability_environmental_target_deadlines.py'
    shutil.copyfile(evaluator_path, reference / 'evaluator.py')
    spec = importlib.util.spec_from_file_location('_target_baseline_evaluator', reference / 'evaluator.py')
    evaluator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = evaluator
    spec.loader.exec_module(evaluator)
    evaluator.load_reference(gt_path, source, audit_path)
    model = "gemini/" + args.model
    input_rate, cached_rate, output_rate = (pricing[k] for k in ('input_per_million', 'cached_input_per_million', 'output_including_thinking_per_million'))
    config.update(default_model=model, bypass_cache=True)
    config.pop("intermediate_dir", None)
    config["datasets"]["company_reports"]["path"] = str(source)
    config["pipeline"]["output"]["path"] = str(out / "output.json")
    config["pipeline"]["output"].pop("intermediate_dir", None)
    for op in config["operations"]:
        if op["type"] in ("map", "reduce"):
            op.update(model=model, bypass_cache=True, timeout=240, max_retries_per_timeout=0)
            if op["type"] == "map":
                op["max_batch_size"] = 2
    (out / "pipeline.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    metadata = {"status": "prepared", "model": model, "created_utc": datetime.now(timezone.utc).isoformat(),
                "source": str(source), "source_sha256": sha(source), "source_count": len(docs),
                "source_ids": [d['id'] for d in docs], "base_pipeline_sha256": sha(out / 'base_pipeline.yaml'),
                "run_pipeline_sha256": sha(out / "pipeline.yaml"), "pricing": pricing, "pricing_source_sha256": sha(args.pricing_json),
                "concurrency_limit": 4, "provider_timeout_seconds": 180, "operation_timeout_seconds": 240,
                "max_provider_attempts_per_operator_id": 3, "sdk_retries": 0, "docetl_timeout_retries": 0,
                "cache": "DocETL bypass; isolated cache; no intermediate reuse; provider cached usage recorded",
                "timing": "perf_counter around load_run_save, excluding imports, token-encoder warmup and runner construction"}
    metadata['evaluator_sha256'] = sha(reference / 'evaluator.py')
    metadata['reference_sha256'] = sha(gt_path)
    metadata['reference_file'] = str(gt_path)
    metadata['audit_sha256'] = sha(audit_path)
    resumed_rows, prior_calls, resume_info = None, [], None
    if args.resume_map_from:
        prior = args.resume_map_from.resolve()
        prior_meta = json.loads((prior / 'run_metadata.json').read_text())
        for key in ('model', 'source_sha256', 'base_pipeline_sha256', 'reference_sha256', 'audit_sha256'):
            if prior_meta.get(key) != metadata.get(key):
                raise SystemExit(f'Resume provenance mismatch: {key}')
        checkpoint = prior / f'{MAP_OP}.json'
        mapped = json.loads(checkpoint.read_text())
        source_by_id = {r['id']: r for r in docs}
        if (not isinstance(mapped, list) or len(mapped) != 40
                or len({r.get('id') for r in mapped}) != 40
                or {r.get('id') for r in mapped} != set(source_by_id)):
            raise SystemExit('Resume map checkpoint must contain exactly the same 40 IDs')
        if any('targets' not in row or not isinstance(row['targets'], list) for row in mapped):
            raise SystemExit('Resume map checkpoint needs unchanged target lists')
        resumed_rows = [{**source_by_id[row['id']], **row,
                         'tot_text_raw': source_by_id[row['id']]['tot_text_raw']} for row in mapped]
        prior_ledger = prior / 'calls.jsonl'
        prior_calls = [json.loads(line) for line in prior_ledger.read_text().splitlines() if line.strip()]
        if any(row['operator'] != MAP_OP for row in prior_calls):
            raise SystemExit('Resume requires a map-only prior provider ledger; do not discard already billed reduce calls')
        if {row['id'] for row in prior_calls if row['status'] == 'success'} != set(source_by_id):
            raise SystemExit('Prior ledger does not establish successful map calls for all40 IDs')
        if any(row.get('requested_model') != model for row in prior_calls):
            raise SystemExit('Prior map ledger requested a different model')
        resume_info = {'prior_run': str(prior), 'checkpoint_sha256': sha(checkpoint),
                       'prior_ledger_sha256': sha(prior_ledger), 'prior_metadata_sha256': sha(prior / 'run_metadata.json'),
                       'reused_map_calls': len(prior_calls),
                       'reused_map_known_cost_usd': sum(row.get('cost_usd') or 0 for row in prior_calls),
                       'reused_cost_complete': all(row.get('cost_usd') is not None for row in prior_calls),
                       'prior_evaluator_sha256': prior_meta.get('evaluator_sha256'),
                       'current_evaluator_sha256': metadata['evaluator_sha256'],
                       'evaluator_changed': prior_meta.get('evaluator_sha256') != metadata['evaluator_sha256'],
                       'reference_policy': 'Source, base YAML, GT and audit unchanged; current frozen evaluator may differ explicitly.',
                       'accounting': 'Prior map ledger copied separately; no map requests rerun. Combined cost adds reused map cost once to new reduce ledger.'}
        shutil.copyfile(checkpoint, out / 'reused_map_checkpoint.json')
        shutil.copyfile(prior_ledger, out / 'reused_map_calls.jsonl')
        metadata['resume_map'] = resume_info
        metadata['cache'] += '; explicit verified prior map checkpoint reuse'
        save(out / 'resume_map.json', resume_info)
    save(out / "pricing.json", pricing)
    save(out / "run_metadata.json", metadata)
    if args.prepare_only:
        print(json.dumps({"status": "prepared", "output_dir": str(out), "model": model}))
        return 0
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        raise SystemExit("Missing Google/Gemini API credentials")
    import litellm
    import tiktoken
    from docetl.runner import DSLRunner
    from docetl.operations.utils import api, strict_render
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig
    tiktoken.encoding_for_model("gpt-4o")  # Warm the tokenizer before concurrent calls.
    litellm.register_model({model: {"max_input_tokens": pricing["max_input_tokens"], "max_output_tokens": pricing["max_output_tokens"],
        "input_cost_per_token": input_rate / 1e6, "output_cost_per_token": output_rate / 1e6,
        "cache_read_input_token_cost": cached_rate / 1e6,
        "litellm_provider": "gemini", "mode": "chat", "supports_function_calling": True,
        "supports_response_schema": True}})
    metadata['litellm_version'] = importlib.metadata.version('litellm')
    calls, operations, attempts = [], [], {}
    lock, semaphore = threading.Lock(), threading.BoundedSemaphore(4)
    identity_failure = threading.Event()
    current_op = {"name": None, "input_rows": [], "groups": {}}
    original_completion, original_run = api.completion, DSLRunner._run_operation
    retryable = (litellm.RateLimitError, litellm.APIConnectionError, litellm.ServiceUnavailableError)

    def record(row):
        with lock:
            row['call_index'] = len(calls) + 1
            calls.append(row)
            with (out / 'calls.jsonl').open('a') as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        print(f"CALL {row['operator']} id={row['id']} attempt={row['attempt']} {row['status']}", flush=True)

    def completion(*a, **kw):
        if identity_failure.is_set():
            raise RuntimeError('Stopped after provider identity/usage mismatch; refusing queued call')
        requested = kw.get('model', a[0] if a else None)
        if requested != model:
            raise RuntimeError('Unexpected model; refusing provider call')
        messages = kw.get('messages', [])
        contents = [m.get('content', '') for m in messages if isinstance(m.get('content'), str)]
        op_name = current_op['name']
        if op_name == MAP_OP:
            matches = [d['id'] for d in docs if any(d['tot_text_raw'] in c for c in contents)]
            if len(matches) != 1:
                raise RuntimeError('Complete source did not match exactly one report; refusing truncated/unidentified call')
            rid = matches[0]
        elif op_name == REDUCE_OP:
            matches = [topic for topic, group in current_op['groups'].items()
                       if any(group['prompt'] in c for c in contents)]
            if len(matches) != 1:
                raise RuntimeError('Complete topic reduction prompt missing; refusing partial/unidentified call')
            rid = matches[0]
        else:
            raise RuntimeError('Unexpected operator; refusing provider call')
        op = op_name
        with lock:
            key = (op, rid)
            attempt = attempts.get(key, 0) + 1
            attempts[key] = attempt
        if attempt > 3:
            raise RuntimeError('Provider attempt bound exceeded; refusing call')
        row = {'operator': op, 'id': rid, 'attempt': attempt, 'requested_model': model,
               'cost_usd': None, 'status': 'error'}
        if op == REDUCE_OP:
            group = current_op['groups'][rid]
            row['topic'] = rid
            row['input_rows'] = group['rows']
            row['verified_prompt_sha256'] = hashlib.sha256(group['prompt'].encode()).hexdigest()
        kw.update(num_retries=0, timeout=180)
        start = time.perf_counter()
        try:
            with semaphore:
                if identity_failure.is_set():
                    row.update(status='blocked', cost_usd=0.0)
                    raise RuntimeError('Stopped after provider identity/usage mismatch; no request sent')
                response = original_completion(*a, **kw)
            row.update(returned_model=response.model, response_id=getattr(response, 'id', None),
                       response=response.model_dump(), usage=response.usage.model_dump())
            row['actual_provider_model'] = response._hidden_params.get('baseline_provider_model')
            row['raw_usage_metadata'] = response._hidden_params.get('baseline_raw_usage')
            if row['actual_provider_model'] not in pricing['expected_provider_models'] or not isinstance(row['raw_usage_metadata'], dict):
                identity_failure.set()
                raise RuntimeError('Missing/unexpected provider modelVersion or raw usage; refusing guessed pricing')
            usage = row['usage']
            prompt, tokens = usage.get('prompt_tokens'), usage.get('completion_tokens')
            cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
            if not isinstance(prompt, int) or not isinstance(tokens, int) or not 0 <= cached <= prompt:
                raise RuntimeError('Missing or invalid usage; refusing zero cost estimate')
            cost = ((prompt - cached) * input_rate + cached * cached_rate + tokens * output_rate) / 1e6
            response._completion_cost = cost
            row.update(status='success', cost_usd=cost)
            return response
        except Exception as exc:
            row['error_type'] = type(exc).__name__
            # DocETL retries these classes. Recreate without provider text/URLs/keys.
            if isinstance(exc, retryable) and attempt < 3:
                raise type(exc)(message=f'Provider request failed, attempt {attempt}/3',
                                llm_provider='gemini', model=model) from None
            raise RuntimeError(f'Provider call failed for {op}/{rid}: {type(exc).__name__}; no further automatic retries') from None
        finally:
            row['elapsed_seconds'] = time.perf_counter() - start
            record(row)

    def run_operation(runner, op_config, input_data, *a, **kw):
        # The runner also invokes its synthesized scan with input_data=None.
        if op_config['type'] not in ('map', 'unnest', 'reduce'):
            return original_run(runner, op_config, input_data, *a, **kw)
        name = op_config['name']
        current_op['name'] = name
        current_op['input_rows'] = list(input_data)
        current_op['groups'] = reduce_groups(input_data, op_config['prompt'], strict_render) if name == REDUCE_OP else {}
        item = {'operator': name, 'type': op_config['type'], 'input_count': len(input_data),
                'input_ids': [r['id'] for r in input_data], 'status': 'running'}
        operations.append(item)
        start = time.perf_counter()
        try:
            if name == MAP_OP and resumed_rows is not None:
                if kw.get('return_instance'):
                    raise RuntimeError('Resume supports baseline execution only, not optimizer instance requests')
                if [r['id'] for r in input_data] != [r['id'] for r in docs]:
                    raise RuntimeError('Resume input order/IDs changed')
                rows = copy.deepcopy(resumed_rows)
                result = rows
                item.update(reused_from=str(args.resume_map_from), new_provider_calls=0,
                            reused_cost_usd=resume_info['reused_map_known_cost_usd'])
            else:
                result = original_run(runner, op_config, input_data, *a, **kw)
                rows = result[0] if kw.get('return_instance') else result
            item.update(status='success', output_count=len(rows))
            if op_config['type'] == 'map':
                item['output_ids'] = [r['id'] for r in rows]
                if len(rows) != 40 or set(item['output_ids']) != set(item['input_ids']):
                    raise RuntimeError('Map did not return all 40 source IDs; refusing incomplete baseline')
            if name == UNNEST_OP:
                expected = [(r['id'], t['topic'], t['target_year']) for r in input_data for t in r['targets']]
                actual = [(r['id'], r['topic'], r['target_year']) for r in rows]
                if actual != expected:
                    raise RuntimeError('Deterministic unnest changed target rows or repeated report IDs')
                item['output_ids'] = [r['id'] for r in rows]
                item['output_memberships'] = [{'id': r['id'], 'topic': r['topic'], 'target_year': r['target_year']} for r in rows]
            if name == REDUCE_OP:
                item['output_topics'] = [r.get('topic') for r in rows]
            save(out / f'{name}.json', compact(rows))
            return result
        except Exception as exc:
            item.update(status='failed', error_type=type(exc).__name__)
            raise
        finally:
            item['elapsed_seconds'] = time.perf_counter() - start
            save(out / 'operations.json', operations)

    runner = DSLRunner(config, max_threads=4)
    status, error_type, error_message, scores = 'success', None, None, None
    started = time.perf_counter()
    try:
        with patch.object(api, 'completion', completion), patch.object(DSLRunner, '_run_operation', run_operation), \
             patch.object(VertexGeminiConfig, '_transform_google_generate_content_to_openai_model_response',
                          provider_transform_hook(VertexGeminiConfig._transform_google_generate_content_to_openai_model_response)):
            runner.load_run_save()
    except Exception as exc:
        status, error_type = 'failed', type(exc).__name__
        # Wrapper messages contain only operation/ID/error class, never provider details.
        error_message = str(exc) if isinstance(exc, RuntimeError) else 'Pipeline failed; inspect call and operation ledgers'
    elapsed = time.perf_counter() - started
    if status == 'success':
        try:
            scores = evaluator.evaluate_results(args.model, str(out / 'output.json'), gt_path, source,
                audit_file=audit_path, map_results_file=out / 'extract_environmental_target_deadlines.json')
            save(out / 'evaluation.json', scores)
        except Exception as exc:
            status, error_type, error_message = 'evaluation_failed', type(exc).__name__, 'Offline evaluator failed'
    successful = [r for r in calls if r['status'] == 'success']
    summary = {'status': status, 'error_type': error_type, 'error_message': error_message,
               'model': model, 'wall_seconds': elapsed, 'membership_micro_f1': scores.get('membership_micro_f1') if scores else None,
               'primary_metric': scores.get('primary_metric') if scores else None,
               'membership_counts': scores.get('membership_counts') if scores else None,
               'cost_by_operator_usd': {op['name']: sum(r['cost_usd'] or 0 for r in calls if r['operator'] == op['name']) for op in config['operations']},
               'known_cost_usd': sum(r['cost_usd'] or 0 for r in calls), 'engine_cost_usd': runner.total_cost,
               'calls': len(calls), 'successful_calls': len(successful),
               'failed_calls': sum(r['status'] == 'error' for r in calls),
               'blocked_calls': sum(r['status'] == 'blocked' for r in calls), 'cost_complete': all(r['cost_usd'] is not None for r in calls),
               'prompt_tokens': sum(r['usage']['prompt_tokens'] for r in successful),
               'completion_tokens_including_thinking': sum(r['usage']['completion_tokens'] for r in successful),
               'cached_input_tokens': sum((r['usage'].get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0 for r in successful),
               'thinking_tokens': sum((r['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens', r['usage'].get('reasoning_tokens', 0)) or 0 for r in successful),
               'operations': operations, 'billing_note': pricing.get('basis', 'Usage-based published token estimate; not an invoice; thinking counted once'),
               'actual_provider_models': sorted({r['actual_provider_model'] for r in calls if r.get('actual_provider_model')})}
    if resume_info:
        new_cost = summary['known_cost_usd']
        reused_cost = resume_info['reused_map_known_cost_usd']
        summary.update(new_cost_usd=new_cost, reused_map_cost_usd=reused_cost,
                       known_cost_usd=new_cost + reused_cost,
                       reused_map_calls=len(prior_calls), combined_calls=len(calls) + len(prior_calls),
                       cost_complete=summary['cost_complete'] and resume_info['reused_cost_complete'],
                       engine_cost_scope='New execution only; reused map cost is accounted separately',
                       call_and_token_counts_scope='New calls only; prior map ledger is reused_map_calls.jsonl')
        summary['cost_by_operator_usd'][MAP_OP] += reused_cost
        summary['actual_provider_models'] = sorted(set(summary['actual_provider_models']) |
            {r['actual_provider_model'] for r in prior_calls if r.get('actual_provider_model')})
        summary['resume_map'] = resume_info
    metadata.update(status=status, summary=summary)
    metadata['runner_sha256'] = sha(Path(__file__))
    save(out / 'run_metadata.json', metadata)
    save(out / 'summary.json', summary)
    print(json.dumps({'output_dir': str(out), **summary}, ensure_ascii=False), flush=True)
    return 0 if status == 'success' else 1


if __name__ == '__main__':
    raise SystemExit(main())
