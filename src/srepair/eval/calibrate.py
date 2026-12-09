"""Select baseline thresholds with B's exact seen-val objective and tie rule.

All candidate scores and input identities are retained. These are in-sample
development comparisons AFTER threshold selection, not held-out generalization.
Only seen-val targets can be loaded; final test is not a supported option.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from srepair.model import experiment as b_experiment
from .evaluate import discover_objects, load_protocol
from .predictions import file_sha256, read_prediction


DEFAULT_CANDIDATES = [.1, .2, .3, .4, .5, .6, .7]
TIE_RULE = "maximize category-macro IoU; exact ties prefer closest to 0.5, then lower threshold (B Python float key)"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def choose_threshold(table):
    """Keep the exact ordering key from B's select_output_threshold()."""
    return max(table, key=lambda r: (r['seen_val_category_macro_iou'],
                                    -abs(r['threshold'] - .5), -r['threshold']))['threshold']


def score_threshold(objects, probabilities, threshold):
    """Use B's target metrics AND aggregation, including its empty-mask rules."""
    records = []
    for oid in sorted(objects):
        item = objects[oid]
        for index, target in enumerate(item['targets']):
            records.append({'object_id': oid, 'category': item['category'], 'seen': True,
                            'target_index': index,
                            **b_experiment.binary_metrics(probabilities[oid][index] >= threshold, target)})
    return b_experiment.summarize(records), records


def calibrate(objects, predictions, output, *, protocols=('text', 'click'),
              candidates=DEFAULT_CANDIDATES, reference_configs=(), allow_intermediate=False):
    objects, output = Path(objects), Path(output)
    if output.exists():
        raise FileExistsError(output)
    candidates = sorted(set(float(t) for t in candidates))
    if not candidates or any(not np.isfinite(t) or not 0 < t < 1 for t in candidates):
        raise ValueError('Candidate thresholds must be finite and in (0,1)')
    if not protocols or any(p not in ('text', 'click') for p in protocols) or len(set(protocols)) != len(protocols):
        raise ValueError('Only distinct text/click seen-val protocols are supported')
    if not predictions or any(not name or '/' in name or '..' in name for name in predictions):
        raise ValueError('At least one safely named prediction method is required')
    references = {}
    for path in map(Path, reference_configs):
        cfg = json.loads(path.read_text())
        if sorted(set(cfg['output_thresholds'])) != candidates:
            raise ValueError('Candidate set differs from the referenced B configuration')
        references[str(path.resolve())] = file_sha256(path)
    selected = discover_objects(objects, 'val')
    output.mkdir(parents=True, exist_ok=False)
    plan = {'created_utc': datetime.now(timezone.utc).isoformat(),
            'purpose': 'seen-val threshold selection and in-sample development comparison only',
            'split': 'val', 'seen_only': True, 'test_evaluated': False,
            'candidates': candidates, 'tie_rule': TIE_RULE, 'threshold_rule': '>=',
            'objective': 'mean targets within object, mean objects within category, equal mean categories',
            'reference_configs_sha256': references,
            'b_objective_source_sha256': file_sha256(Path(b_experiment.__file__)),
            'calibration_source_sha256': file_sha256(Path(__file__)),
            'objects_root': str(objects.resolve()), 'object_ids': [m['object_id'] for _, m in selected],
            'prediction_roots': {k: str(Path(v).resolve()) for k, v in predictions.items()},
            'protocols': list(protocols), 'allow_intermediate_prompts': allow_intermediate,
            'fixed_0_5_is_supplementary': True,
            'limitations': ['The same seen-val objects select and report thresholds; scores are optimistic development estimates.',
                            'Later object bootstrap conditions on selected thresholds and does not undo selection bias.',
                            'Point-SAM text adaptation remains the already selected mask adapter; no new adapter search here.'],
            'empty_mask_convention': 'IoU empty/empty=1; B precision empty/empty=1 and recall empty/empty=1. Nonempty-target empty prediction precision=0.'}
    write_json(output / 'plan.json', plan)
    choices, input_hashes = {}, {}
    for protocol in protocols:
        data, probability_sets = {}, {name: {} for name in predictions}
        identity = {}
        for folder, meta in selected:
            _, targets, _, _, hashes = load_protocol(folder, meta, protocol, allow_intermediate)
            oid = meta['object_id']
            data[oid] = {'category': meta['category'], 'targets': targets}
            identity[oid] = {'inputs': hashes, 'predictions': {}}
            for name, path in predictions.items():
                directory = Path(path) / protocol
                probability_sets[name][oid] = read_prediction(directory, folder, protocol)
                identity[oid]['predictions'][name] = {
                    'npy': file_sha256(directory / f'{oid}.npy'),
                    'sidecar': file_sha256(directory / f'{oid}.json')}
        per_protocol = output / protocol
        per_protocol.mkdir()
        summaries, all_records, choices[protocol] = {}, {}, {}
        for name, probabilities in probability_sets.items():
            table, rows_by_threshold, summary_by_threshold = [], {}, {}
            for threshold in candidates:
                summary, records = score_threshold(data, probabilities, threshold)
                table.append({'threshold': threshold,
                              'seen_val_category_macro_iou': summary['category_macro']['iou']})
                rows_by_threshold[str(threshold)] = records
                summary_by_threshold[str(threshold)] = summary
            chosen = choose_threshold(table)
            fixed_summary = score_threshold(data, probabilities, .5)[0]
            choices[protocol][name] = {
                'threshold': chosen,
                'selected_category_macro': summary_by_threshold[str(chosen)]['category_macro'],
                'fixed_0_5_category_macro': fixed_summary['category_macro'],
                'candidates': table,
                'objects': len(data), 'targets': sum(len(x['targets']) for x in data.values()),
                'empty_gt_targets': sum(int(not y.any()) for x in data.values() for y in x['targets']),
                'selection_and_scoring_use_same_val': True}
            summaries[name], all_records[name] = summary_by_threshold, rows_by_threshold
        input_hashes[protocol] = identity
        write_json(per_protocol / 'candidate_summaries.json', summaries)
        write_json(per_protocol / 'candidate_records.json', all_records)
        write_json(per_protocol / 'selection.json', choices[protocol])
    write_json(output / 'input_hashes.json', input_hashes)
    write_json(output / 'selection.json', choices)
    write_json(output / 'status.json', {'complete': True, 'test_evaluated': False})
    return choices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objects', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', choices=('text', 'click', 'both'), default='both')
    parser.add_argument('--prediction', action='append', required=True, metavar='METHOD=ROOT')
    parser.add_argument('--candidates', nargs='+', type=float, default=DEFAULT_CANDIDATES)
    parser.add_argument('--reference-config', action='append', default=[], type=Path)
    parser.add_argument('--allow-intermediate-prompts', action='store_true')
    args = parser.parse_args(argv)
    predictions = {}
    for item in args.prediction:
        name, path = item.split('=', 1)
        if name in predictions:
            raise ValueError('Duplicate prediction method')
        predictions[name] = Path(path)
    choices = calibrate(args.objects, predictions, args.output,
                        protocols=('text', 'click') if args.protocol == 'both' else (args.protocol,),
                        candidates=args.candidates, reference_configs=args.reference_config,
                        allow_intermediate=args.allow_intermediate_prompts)
    print(json.dumps({protocol: {name: {'threshold': row['threshold'],
                      'iou': row['selected_category_macro']['iou']}
                      for name, row in methods.items()} for protocol, methods in choices.items()}))


if __name__ == '__main__':
    main()
