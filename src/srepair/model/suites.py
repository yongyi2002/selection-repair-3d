"""Generate and optionally run matched E1/E2/E3/cross configurations.

Writing plans does not register seeds or freeze final choices. All runs evaluate
only seen val. E6/E7 use the same trainer with backbone/train_ids overrides.
"""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

from .configuration import E1_TRANSFORMS, ExperimentConfig
from .experiment import run, write_json


def configurations(base, experiment, seeds=None, pca=None, binary_thresholds=None):
    seeds = ([0] if experiment == 'cross' else [0, 1, 2]) if seeds is None else seeds
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be nonempty and unique')
    if base.parameter_matched or base.dino != 'none':
        raise ValueError('Suite base must use dino=none and parameter_matched=false')
    if base.backbone != 'small' and experiment == 'E2':
        raise ValueError('E2 parameter matching is defined for the small backbone')
    arms = []
    if experiment == 'E1':
        arms = [(representation, dict(source='real', representation=representation,
                                     transforms=list(E1_TRANSFORMS)))
                for representation in ('raw', 'binary', 'augment', 'rank')]
        if binary_thresholds is not None:
            if not binary_thresholds or len(set(binary_thresholds)) != len(binary_thresholds):
                raise ValueError('Binary threshold candidates must be nonempty and unique')
            arms = [(name, values) for name, values in arms if name != 'binary']
            arms += [(f'binary_t{threshold:g}', dict(source='real', representation='binary',
                      binary_threshold=threshold, transforms=list(E1_TRANSFORMS)))
                     for threshold in binary_thresholds]
    elif experiment == 'E2':
        arms = [('a_no_dino', dict(dino='none')),
                ('b_dino', dict(dino='pca64')),
                ('c_parameter_matched', dict(dino='none', parameter_matched=True)),
                ('d_shuffled', dict(dino='shuffled'))]
        arms = [(name, dict(source='real', transforms=['identity'], **values)) for name, values in arms]
    elif experiment == 'E3':
        arms = [(source, dict(source=source, transforms=['identity']))
                for source in ('sim', 'real', 'mixed', 'legacy')]
    elif experiment == 'cross':
        arms = [(f'{source}_{representation}_{dino}', dict(source=source,
                 representation=representation, dino=dino, transforms=['identity']))
                for source, representation, dino in product(
                    ('sim', 'real'), ('raw', 'rank'), ('none', 'pca64'))]
    else:
        raise ValueError('Unknown experiment')
    result = {}
    for protocol, seed, (name, values) in product(('text', 'click'), seeds, arms):
        key = f'{protocol}/{name}/seed{seed}'
        updates = dict(protocol=protocol, seed=seed, output=str(Path(base.output) / experiment / key))
        updates.update(values)
        # PCA is always exact-subset train-only; null requests fitting from the
        # configured subset, never reuses a p100 PCA for a p025 run.
        updates['pca'] = str(pca) if pca and updates.get('dino', base.dino) != 'none' else None
        result[key] = replace(base, **updates)
    return result


def collect(plan):
    """Summarize validation outcomes; never rank unseen/test outcomes."""
    rows = []
    for name, cfg in plan.items():
        path = Path(cfg.output)
        result_path = path / 'results.json'
        if not result_path.exists():
            rows.append({'run': name, 'status': 'missing', 'output': str(path)})
            continue
        result = json.loads(result_path.read_text())
        audit = json.loads((path / 'audit.json').read_text())
        if json.loads((path / 'config.json').read_text()) != cfg.resolved().to_dict():
            raise ValueError(f'Completed run differs from the requested plan: {name}')
        if audit.get('test_arrays_read') is not False:
            raise ValueError('Suite selection accepts train/seen-val runs only')
        rows.append({'run': name, 'status': 'complete', 'output': str(path),
                     'seed': cfg.seed, 'protocol': cfg.protocol,
                     'seen_val': result['evaluation']['identity']['all']['category_macro'],
                     'output_threshold': result['output_threshold'],
                     'parameters': audit['parameters'], 'updates': audit['updates'],
                     'sample_schedule_sha256': audit['sample_schedule_sha256']})
    return rows


def select_binary_configs(rows):
    """Choose an input threshold per protocol using the mean of all planned seeds."""
    groups = {}
    for row in rows:
        protocol, arm, _ = row['run'].split('/')
        if arm.startswith('binary_t'):
            groups.setdefault(protocol, {}).setdefault(float(arm[len('binary_t'):]), []).append(row)
    choices = {}
    for protocol, candidates in groups.items():
        if any(row['status'] != 'complete' for values in candidates.values() for row in values):
            choices[protocol] = {'status': 'pending; all candidates and seeds must finish'}
            continue
        table = [{'binary_threshold': threshold,
                  'seen_val_iou_mean_across_seeds': sum(r['seen_val']['iou'] for r in values) / len(values),
                  'seeds': sorted(r['seed'] for r in values)} for threshold, values in sorted(candidates.items())]
        best = max(table, key=lambda r: (r['seen_val_iou_mean_across_seeds'],
                                        -abs(r['binary_threshold'] - 0.5), -r['binary_threshold']))
        choices[protocol] = {'status': 'selected on seen val only',
                             'binary_threshold': best['binary_threshold'], 'candidates': table}
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', required=True, type=Path)
    parser.add_argument('--experiment', required=True, choices=['E1', 'E2', 'E3', 'cross'])
    parser.add_argument('--plan-dir', required=True, type=Path)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--pca', type=Path, help='Verified exact-training-subset PCA shared by DINO arms')
    parser.add_argument('--binary-thresholds', nargs='+', type=float,
                        help='E1 input threshold candidates; trained with identical budgets and selected on seen val')
    parser.add_argument('--run', action='store_true', help='Train the generated configurations sequentially')
    parser.add_argument('--collect-only', action='store_true')
    args = parser.parse_args()
    if args.run and args.collect_only:
        parser.error('--run and --collect-only are mutually exclusive')
    base = ExperimentConfig(**json.loads(args.base_config.read_text())).resolved()
    if args.binary_thresholds and args.experiment != 'E1':
        parser.error('--binary-thresholds is only supported for E1')
    plan = configurations(base, args.experiment, args.seeds,
                          args.pca.resolve() if args.pca else None, args.binary_thresholds)
    if not args.collect_only:
        args.plan_dir.mkdir(parents=True, exist_ok=False)
        for name, cfg in plan.items():
            target = args.plan_dir / (name.replace('/', '__') + '.json')
            write_json(target, cfg.to_dict())
        write_json(args.plan_dir / 'plan.json', {
            'experiment': args.experiment, 'selection_split': 'seen val',
            'seed_registration': 'not registered; use docs/seed_registry.md at team freeze',
            'runs': {name: cfg.to_dict() for name, cfg in plan.items()}})
    if args.run:
        for name, cfg in plan.items():
            print(f'RUN {name}', flush=True)
            run(cfg)
    if args.run or args.collect_only:
        records = collect(plan)
        write_json(args.plan_dir / 'summary.json', {'runs': records,
                   'binary_input_threshold_selection': select_binary_configs(records)})
    print(json.dumps({'configurations': len(plan), 'experiment': args.experiment,
                      'plan_dir': str(args.plan_dir)}))


if __name__ == '__main__':
    main()
