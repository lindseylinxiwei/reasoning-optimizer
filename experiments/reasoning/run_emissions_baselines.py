"""Run an emissions inventory pipeline on train40 with an auditable call ledger."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

RATES = {"gemini-3.5-flash-lite": (.30, .03, 2.50),
         "gemini-3.8-flash": (.75, .075, 3.75)}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(rows):
    return [{k: v for k, v in row.items() if k != "tot_text_raw" and not k.startswith("_observability_")} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(RATES))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--pipeline", type=Path, help="Alternative DocETL YAML; baseline by default")
    parser.add_argument("--ground-truth", type=Path, help="Pinned scoring reference; defaults to current train reference")
    args = parser.parse_args()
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
    base_path = args.pipeline or root / "experiments/reasoning/pipelines/sustainability_emissions_inventory.yaml"
    base_path = base_path if base_path.is_absolute() else root / base_path
    gt_path = args.ground_truth or root / "experiments/reasoning/data/sustainability_emissions_inventory_train_gt.json"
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
    model = "gemini/" + args.model
    input_rate, cached_rate, output_rate = RATES[args.model]
    config.update(default_model=model, bypass_cache=True)
    config.pop("intermediate_dir", None)
    config["datasets"]["company_reports"]["path"] = str(source)
    config["pipeline"]["output"]["path"] = str(out / "output.json")
    config["pipeline"]["output"].pop("intermediate_dir", None)
    for op in config["operations"]:
        if op["type"] in ("filter", "map"):
            op.update(model=model, bypass_cache=True, max_batch_size=2,
                      timeout=240, max_retries_per_timeout=0)
    (out / "pipeline.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    pricing = {"currency": "USD", "verified_date": "2026-11-09",
               "model": model, "input_per_million": input_rate,
               "cached_input_per_million": cached_rate, "output_including_thinking_per_million": output_rate,
               "flash_rate_valid_through": "2026-12-31" if args.model == "gemini-3.8-flash" else None,
               "source": "https://ai.google.dev/gemini-api/docs/pricing",
               "basis": "Published standard paid-tier token estimate, not invoice; free credits excluded. Provider cached tokens priced separately. Thinking already included in completion_tokens."}
    metadata = {"status": "prepared", "model": model, "created_utc": datetime.now(timezone.utc).isoformat(),
                "source": str(source), "source_sha256": sha(source), "source_count": len(docs),
                "source_ids": [d['id'] for d in docs], "base_pipeline_sha256": sha(base_path),
                "run_pipeline_sha256": sha(out / "pipeline.yaml"), "pricing": pricing,
                "concurrency_limit": 4, "provider_timeout_seconds": 180, "operation_timeout_seconds": 240,
                "max_provider_attempts_per_operator_id": 3, "sdk_retries": 0, "docetl_timeout_retries": 0,
                "cache": "DocETL bypass; isolated cache; no intermediate reuse; provider cached usage recorded",
                "timing": "perf_counter around load_run_save, excluding imports, token-encoder warmup and runner construction"}
    metadata['evaluator_sha256'] = sha(root / 'experiments/reasoning/evaluation/sustainability_emissions_inventory.py')
    metadata['reference_sha256'] = sha(gt_path)
    metadata['reference_file'] = str(gt_path)
    metadata['audit_sha256'] = sha(audit_path)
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
    from docetl.operations.utils import api
    tiktoken.encoding_for_model("gpt-4o")  # Warm the tokenizer before concurrent calls.
    litellm.register_model({model: {"max_input_tokens": 1048576, "max_output_tokens": 65536,
        "input_cost_per_token": input_rate / 1e6, "output_cost_per_token": output_rate / 1e6,
        "cache_read_input_token_cost": cached_rate / 1e6,
        "litellm_provider": "gemini", "mode": "chat", "supports_function_calling": True,
        "supports_response_schema": True}})
    metadata['litellm_version'] = importlib.metadata.version('litellm')
    calls, operations, attempts = [], [], {}
    lock, semaphore = threading.Lock(), threading.BoundedSemaphore(4)
    current_op = {"name": None, "input_rows": {}}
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
        requested = kw.get('model', a[0] if a else None)
        if requested != model:
            raise RuntimeError('Unexpected model; refusing provider call')
        messages = kw.get('messages', [])
        contents = [m.get('content', '') for m in messages if isinstance(m.get('content'), str)]
        op_name = current_op['name']
        if op_name in ('collect_emissions_candidates', 'select_emissions_totals'):
            field = 'indexed_report' if op_name == 'collect_emissions_candidates' else 'candidate_contexts'
            matches = [rid for rid, d in current_op['input_rows'].items()
                       if any(f"Document ID: {rid}\n" in c and d[field] in c for c in contents)]
        else:
            matches = [d['id'] for d in docs if any(d['tot_text_raw'] in c for c in contents)]
        if len(matches) != 1:
            raise RuntimeError('Complete expected operator input did not match exactly one report; refusing truncated/unidentified call')
        rid, op = matches[0], current_op['name']
        with lock:
            key = (op, rid)
            attempt = attempts.get(key, 0) + 1
            attempts[key] = attempt
        if attempt > 3:
            raise RuntimeError('Provider attempt bound exceeded; refusing call')
        row = {'operator': op, 'id': rid, 'attempt': attempt, 'requested_model': model,
               'cost_usd': None, 'status': 'error'}
        kw.update(num_retries=0, timeout=180)
        start = time.perf_counter()
        try:
            with semaphore:
                response = original_completion(*a, **kw)
            row.update(returned_model=response.model, response_id=getattr(response, 'id', None),
                       response=response.model_dump(), usage=response.usage.model_dump())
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
        if op_config['type'] not in ('filter', 'map', 'code_map'):
            return original_run(runner, op_config, input_data, *a, **kw)
        name = op_config['name']
        current_op['name'] = name
        current_op['input_rows'] = {r['id']: r for r in input_data}
        item = {'operator': name, 'type': op_config['type'], 'input_count': len(input_data),
                'input_ids': [r['id'] for r in input_data], 'status': 'running'}
        operations.append(item)
        start = time.perf_counter()
        try:
            result = original_run(runner, op_config, input_data, *a, **kw)
            rows = result[0] if kw.get('return_instance') else result
            item.update(status='success', output_count=len(rows), output_ids=[r['id'] for r in rows])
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
        with patch.object(api, 'completion', completion), patch.object(DSLRunner, '_run_operation', run_operation):
            runner.load_run_save()
    except Exception as exc:
        status, error_type = 'failed', type(exc).__name__
        # Wrapper messages contain only operation/ID/error class, never provider details.
        error_message = str(exc) if isinstance(exc, RuntimeError) else 'Pipeline failed; inspect call and operation ledgers'
    elapsed = time.perf_counter() - started
    if status == 'success':
        try:
            file = root / 'experiments/reasoning/evaluation/sustainability_emissions_inventory.py'
            spec = importlib.util.spec_from_file_location('_emissions_baseline_evaluator', file)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            scores = module.evaluate_results(args.model, str(out / 'output.json'), gt_path, source, audit_file=audit_path)
            save(out / 'evaluation.json', scores)
        except Exception as exc:
            status, error_type, error_message = 'evaluation_failed', type(exc).__name__, 'Offline evaluator failed'
    successful = [r for r in calls if r['status'] == 'success']
    summary = {'status': status, 'error_type': error_type, 'error_message': error_message,
               'model': model, 'wall_seconds': elapsed, 'number_micro_f1': scores.get('number_micro_f1') if scores else None,
               'primary_metric': scores.get('primary_metric') if scores else None,
               'combined_score': scores.get('combined_score') if scores else None,
               'joint_micro_f1': scores.get('joint_micro_f1') if scores else None,
               'reference_overlap': {k: v for k, v in scores['metrics'].items() if k.startswith('reference_overlap_')} if scores else None,
               'known_cost_usd': sum(r['cost_usd'] or 0 for r in calls), 'engine_cost_usd': runner.total_cost,
               'calls': len(calls), 'successful_calls': len(successful),
               'failed_calls': len(calls) - len(successful), 'cost_complete': all(r['cost_usd'] is not None for r in calls),
               'prompt_tokens': sum(r['usage']['prompt_tokens'] for r in successful),
               'completion_tokens_including_thinking': sum(r['usage']['completion_tokens'] for r in successful),
               'cached_input_tokens': sum((r['usage'].get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0 for r in successful),
               'thinking_tokens': sum((r['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens', r['usage'].get('reasoning_tokens', 0)) or 0 for r in successful),
               'operations': operations, 'billing_note': pricing['basis']}
    metadata.update(status=status, summary=summary)
    save(out / 'run_metadata.json', metadata)
    save(out / 'summary.json', summary)
    print(json.dumps({'output_dir': str(out), **summary}, ensure_ascii=False), flush=True)
    return 0 if status == 'success' else 1


if __name__ == '__main__':
    raise SystemExit(main())
