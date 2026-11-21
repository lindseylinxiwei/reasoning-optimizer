"""Offline exact membership evaluation for environmental targets grouped by topic.

Score final (report ID, topic, target year) triples; optional map checkpoints
only diagnose extraction/aggregation errors. No model calls or quote scoring.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = ROOT / 'experiments/reasoning/data/train/sustainability.json'
DEFAULT_GROUND_TRUTH = ROOT / 'experiments/reasoning/data/sustainability_environmental_target_deadlines_train_gt.json'
TOPICS = ('emissions', 'renewable_energy', 'water', 'waste')
EVALUATOR_VERSION = '1.1'
PRIMARY_METRIC = 'membership_micro_f1'


def load_json(data):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=unique_keys)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def index_rows(rows, label):
    if not isinstance(rows, list):
        raise ValueError(f'{label} must be a JSON array')
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f'{label}: every row must be an object')
        ident = row.get('id')
        if isinstance(ident, bool) or not isinstance(ident, (str, int)) or not str(ident).strip():
            raise ValueError(f'{label}: invalid report id')
        key = str(ident)
        if key in result:
            raise ValueError(f'{label}: duplicate report id {key}')
        result[key] = row
    return result


def check_topic(topic):
    if not isinstance(topic, str) or topic not in TOPICS:
        raise ValueError(f'Unknown topic: {topic!r}')
    return topic


def check_year(year):
    if type(year) is not int or not 1000 <= year <= 9999:
        raise ValueError(f'target_year must be a four-digit integer: {year!r}')
    return year


def parse_targets(targets, label):
    if not isinstance(targets, list):
        raise ValueError(f'{label}: targets must be an array')
    pairs = set()
    for target in targets:
        if not isinstance(target, dict) or set(target) != {'topic', 'target_year'}:
            raise ValueError(f'{label}: each target needs exactly topic and target_year')
        pair = (check_topic(target['topic']), check_year(target['target_year']))
        if pair in pairs:
            raise ValueError(f'{label}: duplicate target {pair}')
        pairs.add(pair)
    return pairs


def check_evidence(items, text, label, required=False):
    if not isinstance(items, list) or (required and not items):
        raise ValueError(f'{label}: missing/invalid evidence')
    for evidence in items:
        if not isinstance(evidence, dict):
            raise ValueError(f'{label}: invalid excerpt')
        a, b, quote = evidence.get('start'), evidence.get('end'), evidence.get('text')
        if (type(a) is not int or type(b) is not int or not isinstance(quote, str)
                or not quote.strip() or not 0 <= a < b <= len(text) or text[a:b] != quote):
            raise ValueError(f'{label}: source excerpt offset mismatch')


def load_reference(gt_path, source_path, audit_path):
    gt_path, source_path, audit_path = map(Path, (gt_path, source_path, audit_path))
    gt_bytes, source_bytes = gt_path.read_bytes(), source_path.read_bytes()
    gt = index_rows(load_json(gt_bytes), 'ground truth')
    source = index_rows(load_json(source_bytes), 'source')
    audit = load_json(audit_path.read_text())
    if not isinstance(audit, dict):
        raise ValueError('Audit must be an object')
    docs = index_rows(audit.get('documents'), 'audit')
    if not gt or set(gt) != set(source) or set(gt) != set(docs):
        raise ValueError('Reference, source and audit IDs must match exactly and be nonempty')
    if audit.get('source_sha256') != sha256(source_bytes):
        raise ValueError('Source file hash mismatch')
    if audit.get('ground_truth_sha256') != sha256(gt_bytes):
        raise ValueError('Ground-truth hash mismatch')
    if not isinstance(audit.get('annotation_status'), str) or not audit['annotation_status'].strip():
        raise ValueError('Audit must state annotation_status')
    for key, gold in gt.items():
        if set(gold) != {'id', 'targets'}:
            raise ValueError(f'Ground truth {key}: expected id and targets only')
        expected = parse_targets(gold['targets'], f'ground truth {key}')
        text = source[key].get('tot_text_raw')
        if not isinstance(text, str):
            raise ValueError(f'Source text must be a string: {key}')
        doc = docs[key]
        if doc.get('source_text_sha256') != sha256(text.encode()):
            raise ValueError(f'Source text hash mismatch: {key}')
        if not isinstance(doc.get('company'), str) or not isinstance(doc.get('review_notes'), str):
            raise ValueError(f'Audit company/review notes missing: {key}')
        reviewed = doc.get('reviewed_topics')
        if not isinstance(reviewed, list) or len(reviewed) != 4 or set(reviewed) != set(TOPICS):
            raise ValueError(f'Audit must review all four topics: {key}')
        targets, exclusions = doc.get('targets'), doc.get('exclusions')
        if not isinstance(targets, list) or not isinstance(exclusions, list):
            raise ValueError(f'Audit needs target and exclusion lists: {key}')
        observed = set()
        for decision in targets + exclusions:
            if not isinstance(decision, dict):
                raise ValueError(f'Invalid audit decision: {key}')
            topic = check_topic(decision.get('topic'))
            if type(decision.get('needs_review')) is not bool or not isinstance(decision.get('reason'), str) or not decision['reason'].strip():
                raise ValueError(f'Audit decision needs a reason/review flag: {key}')
            if decision.get('target_year') is not None:
                check_year(decision['target_year'])
            check_evidence(decision.get('evidence'), text, f'{key}/{topic}', required=decision in targets)
        for target in targets:
            pair = (target['topic'], check_year(target.get('target_year')))
            if pair in observed:
                raise ValueError(f'Duplicate audit target: {key}/{pair}')
            observed.add(pair)
        if observed != expected:
            raise ValueError(f'Ground-truth/audit target mismatch: {key}')
    return gt, source, docs, audit


def reference_triples(gt):
    return {(key, topic, year) for key, row in gt.items()
            for topic, year in parse_targets(row['targets'], key)}


def topic_sort_key(topic):
    return (TOPICS.index(topic), '') if topic in TOPICS else (len(TOPICS), topic)


def triple_list(triples):
    return [{'report_id': key, 'topic': topic, 'target_year': year}
            for key, topic, year in sorted(triples, key=lambda t: (t[0], topic_sort_key(t[1]), t[2]))]


def prediction_string(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a nonempty string: {value!r}')
    # Preserve spelling and whitespace. Unknown values must score as errors,
    # rather than being repaired or dropped before set comparison.
    return value


def prediction_diagnostics(occurrences, known_ids, observed_topics):
    triples = set(occurrences)
    invalid = {t for t in triples if t[0] not in known_ids or t[1] not in TOPICS}
    duplicates = []
    for target in triple_list(t for t, count in occurrences.items() if count > 1):
        key = (target['report_id'], target['topic'], target['target_year'])
        duplicates.append({**target, 'occurrences': occurrences[key],
                           'duplicate_count': occurrences[key] - 1})
    return {
        'unknown_topics': sorted(set(observed_topics) - set(TOPICS)),
        'unknown_report_ids': sorted({t[0] for t in triples} - set(known_ids)),
        'invalid_membership_count': len(invalid),
        'invalid_memberships': triple_list(invalid),
        'raw_membership_count': sum(occurrences.values()),
        'unique_membership_count': len(triples),
        'duplicate_membership_count': sum(count - 1 for count in occurrences.values()),
        'duplicate_memberships': duplicates,
    }


def parse_final_output(payload, known_ids):
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        raise ValueError('Final reduce output must be a JSON array of topic groups')
    occurrences, group_counts, empty = Counter(), Counter(), []
    for row in payload:
        if not isinstance(row, dict) or 'topic' not in row or 'targets' not in row:
            raise ValueError('Each reduce row must contain topic and targets')
        topic = prediction_string(row['topic'], 'topic')
        group_counts[topic] += 1
        targets = row['targets']
        if not isinstance(targets, list):
            raise ValueError(f'{topic}: targets must be an array')
        if not targets:
            empty.append(topic)
        for target in targets:
            if not isinstance(target, dict) or set(target) != {'report_id', 'target_year'}:
                raise ValueError('Each reduced target needs exactly report_id and target_year')
            key = prediction_string(target['report_id'], 'report_id')
            triple = (key, topic, check_year(target['target_year']))
            occurrences[triple] += 1
    diagnostics = prediction_diagnostics(occurrences, known_ids, group_counts)
    diagnostics.update({
        'no_final_output': not payload,
        'observed_topic_groups': sorted(group_counts, key=topic_sort_key),
        'omitted_topics': [t for t in TOPICS if t not in group_counts],
        'empty_topic_groups': sorted(set(empty), key=topic_sort_key),
        'empty_topic_group_count': len(empty),
        'duplicate_topic_group_count': sum(count - 1 for count in group_counts.values()),
        'duplicate_topic_groups': [
            {'topic': topic, 'occurrences': group_counts[topic],
             'duplicate_count': group_counts[topic] - 1}
            for topic in sorted(group_counts, key=topic_sort_key) if group_counts[topic] > 1],
        'note': 'All distinct predicted triples are scored exactly, including unknown labels and IDs as false positives. Duplicate rows and memberships collapse to their union and are reported. Empty groups contain no memberships; missing gold memberships reduce recall. Metadata is ignored.',
    })
    return set(occurrences), diagnostics


def parse_map_output(payload, known_ids):
    rows = index_rows(payload, 'map output')
    if set(rows) - set(known_ids):
        raise ValueError('Map output contains unknown report IDs')
    occurrences = Counter()
    for key, row in rows.items():
        targets = row.get('targets')
        if not isinstance(targets, list):
            raise ValueError(f'map {key}: targets must be an array')
        for target in targets:
            if not isinstance(target, dict) or set(target) != {'topic', 'target_year'}:
                raise ValueError(f'map {key}: each target needs exactly topic and target_year')
            topic = prediction_string(target['topic'], 'map topic')
            occurrences[(key, topic, check_year(target['target_year']))] += 1
    diagnostics = prediction_diagnostics(occurrences, known_ids, (t[1] for t in occurrences))
    diagnostics['missing_output_ids'] = sorted(set(known_ids) - set(rows))
    return set(occurrences), diagnostics


def score_sets(predicted, expected):
    tp, fp, fn = len(predicted & expected), len(predicted - expected), len(expected - predicted)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def review_masks(docs):
    exact, slots = set(), set()
    for key, doc in docs.items():
        for decision in doc['targets'] + doc['exclusions']:
            if decision['needs_review']:
                if decision.get('target_year') is None:
                    slots.add((key, decision['topic']))
                else:
                    exact.add((key, decision['topic'], decision['target_year']))
    return exact, slots


def evaluate_results(method_name, results_file, ground_truth_file=None, original_json_file=None,
                     *, audit_file=None, map_results_file=None):
    gt_path = Path(ground_truth_file) if ground_truth_file else DEFAULT_GROUND_TRUTH
    source_path = Path(original_json_file) if original_json_file else DEFAULT_SOURCE
    audit_path = Path(audit_file) if audit_file else gt_path.with_name(gt_path.stem + '_audit.json')
    gt, source, docs, audit = load_reference(gt_path, source_path, audit_path)
    expected = reference_triples(gt)
    predicted, diagnostics = parse_final_output(load_json(Path(results_file).read_text()), gt)
    counts = score_sets(predicted, expected)
    flagged, slots = review_masks(docs)
    def unflagged(triples):
        return {t for t in triples if t not in flagged and t[:2] not in slots}
    reports = []
    report_keys = list(gt) + sorted({t[0] for t in predicted} - set(gt))
    for key in report_keys:
        p = {t for t in predicted if t[0] == key}
        g = {t for t in expected if t[0] == key}
        reports.append({'id': gt[key]['id'] if key in gt else key,
                        'company': docs[key]['company'] if key in docs else None,
                        'is_reference_report': key in gt, 'exact_match': p == g,
                        'membership_counts': score_sets(p, g),
                        'expected_targets': [{'topic': t['topic'], 'target_year': t['target_year']} for t in triple_list(g)],
                        'predicted_targets': [{'topic': t['topic'], 'target_year': t['target_year']} for t in triple_list(p)],
                        'missing_memberships': triple_list(g - p), 'extra_memberships': triple_list(p - g)})
    per_topic = {}
    for topic in sorted(set(TOPICS) | set(diagnostics['observed_topic_groups']), key=topic_sort_key):
        p, g = {t for t in predicted if t[1] == topic}, {t for t in expected if t[1] == topic}
        per_topic[topic] = {**score_sets(p, g), 'is_reference_topic': topic in TOPICS,
                            'expected_count': len(g), 'predicted_count': len(p),
                            'missing_memberships': triple_list(g - p), 'extra_memberships': triple_list(p - g)}
    result = {'workload': 'sustainability_environmental_target_deadlines', 'evaluator_version': EVALUATOR_VERSION,
              'method_name': method_name, 'primary_metric': PRIMARY_METRIC, 'membership_micro_f1': counts['f1'],
              'metrics': {'membership_micro_f1': counts['f1'], 'membership_micro_precision': counts['precision'],
                          'membership_micro_recall': counts['recall']}, 'membership_counts': counts,
              'document_count': len(gt), 'evaluated_report_count': len(reports),
              'reference_membership_count': len(expected),
              'predicted_membership_count': len(predicted), 'missing_memberships': triple_list(expected - predicted),
              'extra_memberships': triple_list(predicted - expected), 'exact_match': predicted == expected,
              'document_exact_match_rate': sum(r['exact_match'] for r in reports) / len(reports),
              'document_exact_match_scope': 'Union of reference and predicted report IDs; unknown IDs are nonmatching reports.',
              'per_topic': per_topic, 'per_report': reports, 'output_diagnostics': diagnostics,
              'review_flagged_memberships': triple_list(flagged),
              'review_flagged_report_topics': [{'report_id': k, 'topic': t} for k, t in sorted(slots)],
              'excluding_review_flagged_memberships': score_sets(unflagged(predicted), unflagged(expected)),
              'annotation_status': audit['annotation_status'], 'source_sha256': audit['source_sha256'],
              'ground_truth_sha256': audit['ground_truth_sha256'], 'audit_sha256': sha256(audit_path.read_bytes()),
              'limitations': ['Reference is agent-annotated and source-reviewed, not independently human-validated.',
                              'Only final exact report/topic/year memberships determine the primary score.',
                              'Ordering and duplicate occurrences do not affect set membership; duplicate predictions are reported.',
                              'Unknown nonempty string topics and report IDs remain false positives; malformed types and missing fields fail loudly.',
                              'Reference labels, IDs, duplicate targets, hashes and source offsets are validated strictly.',
                              'Empty/empty sets yield null F1; negative reports add no true positives.',
                              'Quotes are reference audit evidence only; no quote overlap or count scoring.',
                              'Cost comes from execution ledgers, not this offline evaluator.']}
    if map_results_file is not None:
        mapped, map_diagnostics = parse_map_output(load_json(Path(map_results_file).read_text()), gt)
        result['map_diagnostics'] = {**map_diagnostics, 'membership_counts': score_sets(mapped, expected),
            'missing_memberships': triple_list(expected - mapped),
            'extra_memberships': triple_list(mapped - expected),
            'reduction_dropped_memberships': triple_list(mapped - predicted),
            'reduction_added_memberships': triple_list(predicted - mapped),
            'reduce_matches_map_memberships': mapped == predicted,
            'note': 'Map checkpoints diagnose errors; they never substitute for final reduce predictions.'}
    return result


def validate_reference_summary(gt, source, docs, audit):
    triples = reference_triples(gt)
    flags, slots = review_masks(docs)
    return {'valid': True, 'documents': len(gt), 'reports_with_targets': sum(bool(r['targets']) for r in gt.values()),
            'reference_memberships': len(triples), 'per_topic_memberships': {t: sum(x[1] == t for x in triples) for t in TOPICS},
            'review_flagged_memberships': triple_list(flags),
            'review_flagged_report_topics': [{'report_id': k, 'topic': t} for k, t in sorted(slots)],
            'annotation_status': audit['annotation_status'], 'source_sha256': audit['source_sha256'],
            'ground_truth_sha256': audit['ground_truth_sha256'],
            'note': 'Hash/offset checks verify integrity, not semantic annotation completeness.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_file', nargs='?', help='DocETL output array with one row per observed topic')
    parser.add_argument('--ground-truth', type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--map-results', type=Path)
    parser.add_argument('--method-name', default='docetl')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-reference', action='store_true')
    args = parser.parse_args(argv)
    audit_path = args.audit or args.ground_truth.with_name(args.ground_truth.stem + '_audit.json')
    inputs = [args.ground_truth, args.source, audit_path]
    if args.results_file: inputs.append(Path(args.results_file))
    if args.map_results: inputs.append(args.map_results)
    if args.output:
        for path in inputs:
            if (args.output.resolve() == path.resolve() or
                    (args.output.exists() and path.exists() and args.output.samefile(path))):
                parser.error('Output must not overwrite any input file')
    try:
        if args.validate_reference:
            result = validate_reference_summary(*load_reference(args.ground_truth, args.source, audit_path))
        else:
            if not args.results_file:
                parser.error('results_file is required unless --validate-reference is set')
            result = evaluate_results(args.method_name, args.results_file, args.ground_truth, args.source,
                                      audit_file=audit_path, map_results_file=args.map_results)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
        print(json.dumps(result.get('metrics', result), ensure_ascii=False))
        print(f'Wrote {args.output}')
    else:
        print(payload, end='')


if __name__ == '__main__':
    main()
