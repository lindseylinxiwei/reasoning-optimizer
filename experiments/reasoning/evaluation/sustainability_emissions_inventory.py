"""Offline scoring for the two-scope sustainability emissions extraction workload.

Search quality = 0.8 * number_micro_f1 + 0.2 * joint_micro_f1.
Retains number F1 and reference-overlap precision/recall as diagnostics.
Per-report evidence diagnostics are retained for error review;
neither verbatim grounding nor lexical overlap establishes semantic entailment.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = ROOT / 'experiments/reasoning/data/train/sustainability.json'
DEFAULT_GROUND_TRUTH = ROOT / 'experiments/reasoning/data/sustainability_emissions_inventory_train_gt.json'
SCOPES = ('scope_1', 'scope_2')
EVALUATOR_VERSION = '1.3'
PRIMARY_METRIC = 'combined_score'
NUMBER_WEIGHT = 0.8
JOINT_WEIGHT = 0.2
METHOD = re.compile(r'\b(location|market)[\s-]*based\b', re.I)
# Lenient mode (opt-in, evaluate_results(..., lenient=True)): formatting-only normalization of predicted
# and reference quantities before parsing. No unit conversion, CO2 stays distinct from CO2e, and values are
# never rounded; it only removes wording that the strict parser rejects although the quantity is the same.
LENIENT = False
NUMBER = r'[+-]?(?:\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?|\d{1,3}(?:[ ,.]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)'


def whitespace(text):
    """Only whitespace normalization for the verbatim-source test."""
    return ' '.join(text.split())


def tokens(text):
    return set(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def jaccard(a, b):
    a, b = tokens(a), tokens(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def decimal_value(text):
    """Accept conventional grouped/decimal notation; keep value exact with Decimal."""
    text = text.replace(' ', '')
    if ',' in text and '.' in text:
        if text.rfind(',') > text.rfind('.'):
            text = text.replace('.', '').replace(',', '.')
        else:
            text = text.replace(',', '')
    elif ',' in text:
        # A single comma followed by 3 digits is a thousands separator, as in
        # these English references. Decimal commas with other widths are accepted.
        text = text.replace(',', '') if re.fullmatch(r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})', text) else text.replace(',', '.')
    elif text.count('.') > 1:
        if not re.fullmatch(r'[+-]?\d{1,3}(\.\d{3})+', text):
            raise ValueError('Invalid grouped number')
        text = text.replace('.', '')
    return str(Decimal(text).normalize())


def unit_key(text):
    """Canonical spelling, not unit conversion. CO2 stays distinct from CO2e."""
    text = text.strip().strip('.').strip()
    text = re.sub(r'carbon dioxide equivalents?', 'co2e', text)
    text = re.sub(r'carbon dioxide', 'co2', text)
    text = re.sub(r'co2\s*-?\s*(?:equivalents?|eq|e)\b', 'co2e', text)
    text = re.sub(r'\bequivalents?\b', 'co2e', text)
    text = re.sub(r'\bof\b', '', text)
    text = re.sub(r'\b(?:mln|millions)\b', 'million', text)
    text = re.sub(r'\b(?:metric\s+)?kiloton(?:ne)?s?\b', 'thousand t', text)
    text = re.sub(r'\bkt(?=\s|co2|$)', 'thousand t', text)
    text = re.sub(r'\bte(?=\s|co2|$)', 't', text)
    text = re.sub(r'\bt\.(?=\s|co2)', 't', text)
    text = re.sub(r'\b(metric\s+)?(?:tonnes?|tons?)\b', 't', text)
    text = re.sub(r'\bmt(?=\s|co2|$)', 't', text)  # MT = metric tons in this corpus
    text = re.sub(r'\s+', '', text).replace('-', '')
    # Both “CO2E metric tons” and “metric tons CO2e” occur in source tables.
    reverse = re.fullmatch(r'(co2e?)(million|thousand)?t', text)
    if reverse:
        text = (reverse[2] or '') + 't' + reverse[1]
    if not re.fullmatch(r'(?:million|thousand)?t(?:co2e?)?', text):
        raise ValueError(f'Unsupported/missing unit or intensity: {text!r}')
    return text


def lenient_text(clean):
    """Applied after case folding. Each rule is a spelling or wording variant seen in model outputs."""
    clean = re.sub(r'(?<=\d)\*+', '', clean)                                  # footnote asterisk: 1,252,038*
    clean = re.sub(r'(?<=\d)[a-d](?=\s)', '', clean)                          # footnote letter: 95,987a tonnes
    clean = re.sub(r'\b(location|market)[\s-]*bas(?:ed|e|is)\b(?:\s+(?:method|emissions))?', r'\1-based', clean)
    clean = re.sub(r'\b(?:approximately|approx\.?|about)\s+|~\s*', '', clean)  # hedges: same value
    clean = re.sub(r'\b(?:annual|global|total|gross)\b', '', clean)
    clean = re.sub(r'\bmetrics\b', 'metric', clean)
    clean = re.sub(r'(?<=\d)\s+1,000\s+(?=(?:metric\s+)?(?:tonnes?|tons?)\b)', ' thousand ', clean)
    clean = re.sub(r'\bmmt\b', 'million t', clean)                            # MMT = million metric tons
    clean = re.sub(r'\bk(?:t|tons?|tonnes?)\b\s*-?\s*', 'thousand t ', clean)
    clean = re.sub(r'\bco\s+2', 'co2', clean)                                  # "co 2eq"
    clean = re.sub(r'\bcoze\b', 'co2e', clean)                                # OCR spelling copied from the report
    # A unit restated in parentheses, e.g. "metric tonnes (t)", "(“tco2e”)", "(mmt)": drop the restatement.
    clean = re.sub(r'\(\s*[“"]?(?:t|tco2e?|million t|t co2e?)[”"]?\s*\)', '', clean)
    clean = re.sub(r'\((co2[^()]*)\)', r'\1', clean)                          # "ton (co2 equivalent)"
    return clean


def parse_number_field(text):
    """Return quantity records plus parse errors; malformed claims are never dropped.

    Supports one quantity, or semicolon/newline-separated method-labeled quantities.
    Multiple method prefixes may also delimit a field without semicolons.
    Estimated is a provenance qualifier, ignored for numeric scoring; approximate
    and inequality qualifiers are retained. No fuzzy numeric matching/conversion.
    """
    if not isinstance(text, str):
        return [], ['number must be a string']
    if not text.strip():
        return [], []
    clean = unicodedata.normalize('NFKC', text)
    # Preserve SI mega-prefix before case folding; uppercase MT remains metric tons.
    clean = re.sub(r'\bMt(?=\s|CO2|$)', 'million tonnes', clean)
    # Unit-heading scale only: do not reinterpret the quantity itself as a scale.
    clean = re.sub(r'(?<=\d)\s+000s(?=\s+(?:metric\s+)?(?:tonnes?|tons?)\b)',
                   ' thousand', clean, flags=re.I)
    clean = clean.casefold()
    clean = clean.replace('–', '-').replace('—', '-').replace('−', '-')
    # Strip optional scope labels; no other years or extraneous numbers are allowed.
    clean = re.sub(r'\bscope\s*[12]\s*[:=-]?\s*', '', clean)
    if LENIENT:
        clean = lenient_text(clean)
    parts = [p.strip() for p in re.split(r';|\n', clean) if p.strip()]
    if len(parts) == 1 and len(list(METHOD.finditer(clean))) > 1:
        matches = list(METHOD.finditer(clean))
        if not clean[:matches[0].start()].strip(' :(),'):
            parts = [clean[m.start():matches[i+1].start() if i+1 < len(matches) else len(clean)] for i,m in enumerate(matches)]
    values, errors = [], []
    for part in parts:
        methods = METHOD.findall(part)
        if len(methods) > 1:
            errors.append(f'Ambiguous method labels: {part}')
            continue
        method = methods[0] if methods else None
        value_text = METHOD.sub('', part).strip(' :(),')
        value_text = re.sub(r'\bestimated\b', '', value_text).strip()
        match = re.fullmatch(r'(approximately|approx\.?|about|~|<|>|≤|≥)?\s*(' + NUMBER + r')\s*([a-z].' + ('*' if LENIENT else '+') + ')', value_text)
        if not match:
            errors.append(f'Cannot parse quantity: {part}')
            continue
        qualifier = match[1] or ''
        if qualifier in ('approximately', 'approx', 'approx.', 'about', '~'):
            qualifier = 'approximately'
        try:
            values.append({'method': method, 'value': decimal_value(match[2]), 'unit': unit_key(match[3]), 'qualifier': qualifier})
        except (ValueError, InvalidOperation) as exc:
            errors.append(f'{part}: {exc}')
    return values, errors


def quantity_key(q, ignore_method=False):
    return (None if ignore_method else q['method'], q['value'], q['unit'], q['qualifier'])


def compare_numbers(pred, truth):
    pv, errors = parse_number_field(pred)
    tv, gt_errors = parse_number_field(truth)
    if gt_errors:
        raise ValueError(f'Invalid reference quantity: {gt_errors}')
    # A method label is optional for a single reference observation, but an
    # explicitly wrong label must fail. With two reference methods, labels matter.
    if len(tv) == 1 and len(pv) == 1:
        if tv[0]['method'] is None or pv[0]['method'] is None:
            ignore = True
        else:
            ignore = False
    else:
        ignore = False
    p = Counter(quantity_key(q, ignore) for q in pv)
    t = Counter(quantity_key(q, ignore) for q in tv)
    tp = sum((p & t).values())
    fp = len(pv) + len(errors) - tp
    fn = len(tv) - tp
    return {'tp': tp, 'fp': fp, 'fn': fn, 'exact': fp == fn == 0, 'parse_errors': errors, 'predicted_quantities': pv, 'expected_quantities': tv}


def prf(tp, fp, fn):
    # Undefined precision/recall are null. F1 is zero if there are gold claims but
    # none predicted; null only when neither gold nor predicted claims exist.
    return {'tp': tp, 'fp': fp, 'fn': fn,
            'precision': tp/(tp+fp) if tp+fp else None,
            'recall': tp/(tp+fn) if tp+fn else None,
            'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def rate(n, d):
    return {'numerator': n, 'denominator': d, 'rate': n/d if d else None}


def index_rows(rows, label):
    if not isinstance(rows, list):
        raise ValueError(f'{label} must be a JSON array')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or isinstance(row.get('id'), bool) or not isinstance(row.get('id'), (int, str)):
            raise ValueError(f'{label}: every row must have an integer/string id')
        key = str(row['id'])
        if key in result:
            raise ValueError(f'{label}: duplicate id {key}')
        result[key] = row
    return result


def validate_slot(slot, label):
    if not isinstance(slot, dict) or set(slot) != {'number', 'span'} or not all(isinstance(slot[k], str) for k in ('number','span')):
        raise ValueError(f'{label}: expected {{number: string, span: string}}')


def load_reference(gt_path, source_path, audit_path):
    gt_bytes, source_bytes = gt_path.read_bytes(), source_path.read_bytes()
    gt = index_rows(json.loads(gt_bytes), 'ground truth')
    source = index_rows(json.loads(source_bytes), 'source')
    audit = json.loads(audit_path.read_text())
    docs = index_rows(audit['documents'], 'audit')
    if not gt or set(gt) != set(source) or set(gt) != set(docs):
        raise ValueError('Reference, source and audit ID sets must match exactly and be nonempty')
    if hashlib.sha256(source_bytes).hexdigest() != audit['source_sha256']:
        raise ValueError('Source file hash mismatch; annotations need revalidation')
    if audit.get('ground_truth_sha256') != hashlib.sha256(gt_bytes).hexdigest():
        raise ValueError('Ground-truth hash mismatch; annotations need revalidation')
    for key, row in gt.items():
        text = source[key]['tot_text_raw']
        if hashlib.sha256(text.encode()).hexdigest() != docs[key]['source_text_sha256']:
            raise ValueError(f'Source text hash mismatch for {key}')
        for scope in SCOPES:
            slot = row.get(scope)
            validate_slot(slot, f'ground truth {key}/{scope}')
            if bool(slot['number']) != bool(slot['span']):
                raise ValueError(f'Reference value/span presence mismatch: {key}/{scope}')
            if parse_number_field(slot['number'])[1]:
                raise ValueError(f'Unparseable reference number: {key}/{scope}')
            refs = docs[key]['scopes'][scope]['accepted_spans']
            if bool(refs) != bool(slot['span']) or (slot['span'] and slot['span'] not in [r['text'] for r in refs]):
                raise ValueError(f'Missing/invalid reference spans: {key}/{scope}')
            for ref in refs:
                a,b = ref['start'],ref['end']
                if not (0 <= a < b <= len(text)) or text[a:b] != ref['text']:
                    raise ValueError(f'Reference span offset mismatch: {key}/{scope}')
            for alias in docs[key]['scopes'][scope].get('number_aliases', []):
                if parse_number_field(alias)[1]:
                    raise ValueError(f'Invalid numeric alias: {key}/{scope}')
        for ref in docs[key].get('reviewed_source_excerpts', []):
            if text[ref['start']:ref['end']] != ref['text']:
                raise ValueError(f'Audit excerpt offset mismatch: {key}')
    return gt, source, docs, audit


def joint_counts(numbers, overlap_pass):
    """Gate each numerical TP on its own scope's accepted-reference overlap.

    Predicted/gold quantity denominators are identical to numerical F1. A correct
    quantity without passing evidence becomes both a joint FP and a joint FN.
    Partial Scope 2 matches still earn one TP per matched method, not per document.
    """
    tp = numbers['tp'] if overlap_pass else 0
    return {'tp': tp, 'fp': numbers['tp'] + numbers['fp'] - tp,
            'fn': numbers['tp'] + numbers['fn'] - tp}


def summarize(rows):
    counts = {k: sum(r['numbers'][k] for r in rows) for k in ('tp','fp','fn')}
    joint = {k: sum(joint_counts(r['numbers'], r['reference_overlap_pass'])[k]
                    for r in rows) for k in ('tp','fp','fn')}
    number_f1, joint_f1 = prf(**counts)['f1'], prf(**joint)['f1']
    # Preserve undefined-score semantics when neither predictions nor gold exist.
    quality = (NUMBER_WEIGHT * number_f1 + JOINT_WEIGHT * joint_f1
               if number_f1 is not None and joint_f1 is not None else None)
    return {'combined_score': quality, 'number_micro_f1': number_f1,
            'joint_micro_f1': joint_f1,
            'reference_overlap_recall': rate(sum(r['reference_overlap_pass'] for r in rows), sum(r['expected_present'] for r in rows)),
            'reference_overlap_precision': rate(sum(r['reference_overlap_pass'] for r in rows), sum(r['quote_present'] for r in rows))}


def evaluate_results(method_name, results_file, ground_truth_file=None, original_json_file=None, *, audit_file=None,
                     lenient=False):
    global LENIENT
    previous, LENIENT = LENIENT, lenient
    try:
        result = _evaluate_results(method_name, results_file, ground_truth_file, original_json_file, audit_file=audit_file)
    finally:
        LENIENT = previous
    result['lenient_units'] = lenient
    return result


def _evaluate_results(method_name, results_file, ground_truth_file=None, original_json_file=None, *, audit_file=None):
    gt_path = Path(ground_truth_file) if ground_truth_file else DEFAULT_GROUND_TRUTH
    source_path = Path(original_json_file) if original_json_file else DEFAULT_SOURCE
    audit_path = Path(audit_file) if audit_file else gt_path.with_name(gt_path.stem + '_audit.json')
    gt, source, docs, audit = load_reference(gt_path, source_path, audit_path)
    pred = index_rows(json.loads(Path(results_file).read_text()), 'predictions')
    if set(pred) - set(gt):
        raise ValueError(f'Unknown prediction IDs: {sorted(set(pred)-set(gt))}')
    per_report, rows, pending = [], [], []
    for key, truth in gt.items():
        report = {'id': truth['id'], 'company': docs[key]['company'], 'missing_output': key not in pred, 'scopes': {}}
        for scope in SCOPES:
            target = truth[scope]
            slot = pred[key].get(scope) if key in pred else {'number':'','span':''}
            validate_slot(slot, f'prediction {key}/{scope}')
            annotation = docs[key]['scopes'][scope]
            # Aliases are explicit, reviewed reference alternatives, never learned
            # automatically from model output. Prefer maximum matching then fewest errors.
            comparisons = [compare_numbers(slot['number'], n) for n in [target['number']] + annotation.get('number_aliases', [])]
            numbers = max(comparisons, key=lambda c: (c['tp'], -c['fp']-c['fn']))
            present = bool(target['number'].strip())
            quote = slot['span'].strip()
            grounded = whitespace(quote) in whitespace(source[key]['tot_text_raw']) if quote else None
            overlap = max((jaccard(quote, s['text']) for s in annotation['accepted_spans']), default=0.0)
            errors = []
            if numbers['fp']: errors.append('extra_or_wrong_value_unit_scale_or_method')
            if numbers['fn']: errors.append('missing_or_wrong_value_unit_scale_or_method')
            if numbers['parse_errors']: errors.append('unparseable_number')
            if bool(slot['number'].strip()) != bool(quote): errors.append('value_span_presence_mismatch')
            if present and not quote: errors.append('missing_evidence')
            if quote and not present: errors.append('unexpected_evidence')
            if quote and not grounded: errors.append('quote_not_verbatim_in_source')
            if quote and present and overlap < .5: errors.append('low_reference_overlap')
            row = {'id': truth['id'], 'scope': scope, 'reference_status': annotation['status'],
                   'needs_human_review': annotation['needs_human_review'],
                   'expected': target, 'predicted': slot, 'numbers': numbers,
                   'expected_present': present, 'quote_present': bool(quote),
                   'source_grounded': grounded, 'reference_jaccard': overlap,
                   'reference_overlap_pass': bool(quote) and present and overlap >= .5,
                   'errors': errors}
            row['joint_counts'] = joint_counts(numbers, row['reference_overlap_pass'])
            report['scopes'][scope] = row
            rows.append(row)
            # A grounded alternative or a prediction contradicting a provisional
            # reference deserves review; never call it hallucination automatically.
            if quote and grounded and (overlap < .5 or annotation['needs_human_review']):
                pending.append({'id':truth['id'],'scope':scope,'number':slot['number'],'span':slot['span'],
                                'reason':'grounded_alternative_or_provisional_reference', 'judgment':None})
        per_report.append(report)
    overall = summarize(rows)
    return {'workload':'sustainability_emissions_inventory', 'evaluator_version':EVALUATOR_VERSION, 'method_name':method_name,
            'annotation_status':audit['annotation_status'], 'primary_metric':PRIMARY_METRIC,
            'combined_score':overall['combined_score'],
            'number_micro_f1':overall['number_micro_f1'],
            'joint_micro_f1':overall['joint_micro_f1'], 'metrics':overall,
            'number_counts':prf(**{k:sum(r['numbers'][k] for r in rows) for k in ('tp','fp','fn')}),
            'joint_counts':prf(**{k:sum(r['joint_counts'][k] for r in rows) for k in ('tp','fp','fn')}),
            'quality_score_rule':{'formula':'0.8 * number_micro_f1 + 0.2 * joint_micro_f1',
                'weights':{'number_micro_f1':NUMBER_WEIGHT,'joint_micro_f1':JOINT_WEIGHT},
                'joint_tp':'Numerically matched quantity whose own scope span passes reference Jaccard >= 0.5',
                'denominators':'Same predicted/reference quantity counts as number F1; malformed numerical claims retain their FP penalties',
                'empty_universe':'Both F1s and combined_score are null when no predicted or reference quantities exist',
                'cost':'Separate search objective; not part of combined_score'},
            'reference_overlap_rule':{'threshold':0.5,'comparison':'>='},
            'by_scope':{scope:summarize([r for r in rows if r['scope']==scope]) for scope in SCOPES},
            'excluding_review_flagged_slots':summarize([r for r in rows if not r['needs_human_review']]),
            'document_count':len(gt), 'scope_count':len(rows), 'output_document_count':len(pred),
            'missing_output_ids':[r['id'] for r in per_report if r['missing_output']],
            'review_flagged_slots':[{'id':r['id'],'scope':r['scope']} for r in rows if r['needs_human_review']],
            'error_counts':dict(Counter(e for r in rows for e in r['errors'])),
            'source_sha256':audit['source_sha256'], 'ground_truth_sha256':audit['ground_truth_sha256'],
            'audit_sha256':hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            'per_report':per_report, 'pending_evidence_review':pending,
            'limitations':['Agent-annotated reference, not independent human gold labels.',
                'Exact numeric values, unit and scale are graded; spelling/grouping normalized. No unit conversion or numeric tolerance.',
                'Source grounding tests only continuous verbatim text after whitespace normalization, not semantic support.',
                'Reference overlap is maximum word-set Jaccard >= 0.5 over finite accepted spans; valid unseen passages can fail. It is not a hallucination rate.',
                'Joint F1 uses scope-level lexical overlap for each matched quantity; it does not independently prove semantic support or source grounding.',
                'Value scoring does not independently validate year/boundary entailment when values coincide; manual evidence review remains necessary.',
                'Missing final rows are empty predictions, with no distinction between filtering and execution loss.',
                'Cost is not inferred from output JSON; use execution logs when experiments are run.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_file', nargs='?', help='Final per-document DocETL JSON array')
    parser.add_argument('--ground-truth', type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--method-name', default='docetl')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-reference', action='store_true', help='Check IDs, hashes, reference values and excerpt offsets; no predictions/model calls')
    args = parser.parse_args(argv)
    audit_path = args.audit or args.ground_truth.with_name(args.ground_truth.stem+'_audit.json')
    if args.output and args.output.resolve() in {p.resolve() for p in [args.ground_truth,args.source,audit_path]+([Path(args.results_file)] if args.results_file else [])}:
        parser.error('Output must not overwrite any input file')
    try:
        if args.validate_reference:
            gt, _, docs, audit = load_reference(args.ground_truth,args.source,audit_path)
            result = {'valid':True,'documents':len(gt),'nonempty_scope_slots':sum(bool(r[k]['number']) for r in gt.values() for k in SCOPES),
                      'review_flagged_slots':sum(d['scopes'][k]['needs_human_review'] for d in docs.values() for k in SCOPES), 'annotation_status':audit['annotation_status']}
        else:
            if not args.results_file: parser.error('results_file is required unless --validate-reference is set')
            result = evaluate_results(args.method_name,args.results_file,args.ground_truth,args.source,audit_file=audit_path)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    payload = json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(payload)
        print(json.dumps(result.get('metrics', result), ensure_ascii=False))
        print(f'Wrote {args.output}')
    else:
        print(payload,end='')


if __name__ == '__main__':
    main()
