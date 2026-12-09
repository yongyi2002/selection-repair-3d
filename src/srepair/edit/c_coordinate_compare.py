"""Compare fixed-checkpoint re-export coordinates with C's retained seen-val replay.

This is an array/provenance audit, not a model, solver, GT scorer, or bootstrap.
It never aligns or reorders points. Only case rows and the drag axis may be keyed.
The incoming arrays are *coordinates re-exported from fixed checkpoints*, not
historical outputs saved during training; this audit cannot recover the latter.

The hash-bound intake must use schema ``srepair_c_coordinate_intake_v1`` and
contain complete/status/scope, accepted_plan_id/plan_file_sha256, checks, objects,
checkpoints, and bindings. Bindings name constraints, selected_checkpoints,
export_receipt, aws_files_sha256, and c_results (A/B), each as {path, sha256}.
Objects map object_id to {points: {path, sha256}}. Each checkpoint contains key,
network, editing_seed, checkpoint_sha256, and files. Each file contains object_id,
aws_relative_path/aws_sha256 and c_relative_path/c_sha256. --aws-root is the
export root; --c-replay-root contains replay_A and replay_B.

Example invocation (only after independent intake has completed)::

    python -m srepair.edit.c_coordinate_compare --aws-root EXPORT \
      --c-replay-root OLD_REPLAY --intake INTAKE.json \
      --intake-sha256 EXTERNALLY_RECORDED_SHA --plan SELECTION_PLAN.json \
      --output NEW_OUTPUT_DIRECTORY

The CLI has no population/tolerance override and refuses an existing output
directory. The pure helper functions are separately exercised with synthetic
arrays; a complete CLI run is restricted to the original 55 seen-val objects.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ACCEPTED_PLAN_ID = '230ab9e9f7d15aa391b26a026533faeb830254a802c19785a59bef3ce02d7caf'
NORMALIZED_L2_TOLERANCE = 1e-5
EXPECTED_OBJECTS = 55
EXPECTED_TARGETS = 459
POINTS = 2048
REPAIR_SEEDS = (0, 1, 2)
DRAG_INDICES = tuple(range(16))
EXPECTED_CASES_PER_CHECKPOINT = EXPECTED_TARGETS * len(REPAIR_SEEDS) * len(DRAG_INDICES)
LABEL = 'coordinates re-exported from fixed checkpoints'
EXPORT_LABEL = ('COORDINATES RE-EXPORTED FROM FIXED CHECKPOINTS on seen val. These are not the outputs '
                'saved at training time: b_train.evaluate saved metrics only.')
REQUIRED_CHECKS = (
    'point_order_verified', 'constraints_verified', 'checkpoint_bindings_verified',
    'original_c_coordinate_hashes_verified', 'aws_export_hashes_verified',
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def parse_constraints(payload: Any) -> dict[str, Any]:
    """Unwrap the actual 6f49c94 export contract, preserving its source hash."""
    require(isinstance(payload, dict) and set(payload) == {'label', 'objects'},
            'Wrong exporter constraints wrapper')
    require(payload['label'] == EXPORT_LABEL, 'Wrong exporter constraints provenance label')
    require(isinstance(payload['objects'], dict), 'Exporter constraints objects must be a mapping')
    return payload['objects']


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def bound_file(binding: dict[str, str], label: str) -> Path:
    path = Path(binding['path']).resolve(strict=True)
    require(sha256(path) == binding['sha256'], f'{label}: SHA-256 mismatch')
    return path


def within(root: Path, relative: str) -> Path:
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe relative file path')
    path = (root / rel).resolve(strict=True)
    require(path.is_relative_to(root.resolve()), 'File escapes the registered root')
    return path


def integer_vector(value: np.ndarray, label: str, size: int) -> tuple[int, ...]:
    require(value.ndim == 1 and value.shape == (size,), f'{label}: wrong shape')
    require(np.issubdtype(value.dtype, np.integer) and value.dtype.kind != 'b',
            f'{label}: integer metadata required')
    return tuple(int(x) for x in value)


def validate_bundle(arrays: dict[str, np.ndarray], *, aws: bool, editing_seed: int,
                    targets: tuple[int, ...], points: int = POINTS,
                    repair_seeds: tuple[int, ...] = REPAIR_SEEDS,
                    drags: tuple[int, ...] = DRAG_INDICES) -> dict[str, Any]:
    """Validate strict coverage and return case indices, without changing points."""
    expected_keys = {'raw_positions', 'clamped_positions', 'target_ids', 'repair_seeds'}
    if aws:
        expected_keys |= {'editing_seed', 'drag_indices'}
    require(set(arrays) == expected_keys, 'Coordinate archive keys differ from the contract')
    rows = len(targets) * len(repair_seeds)
    shape = (rows, len(drags), points, 3)
    for name in ('raw_positions', 'clamped_positions'):
        value = arrays[name]
        require(value.dtype == np.dtype(np.float64), f'{name}: float64 required')
        require(value.shape == shape, f'{name}: wrong shape {value.shape}, expected {shape}')
        require(bool(np.isfinite(value).all()), f'{name}: nonfinite coordinates')
    target_ids = integer_vector(arrays['target_ids'], 'target_ids', rows)
    seeds = integer_vector(arrays['repair_seeds'], 'repair_seeds', rows)
    row_keys = tuple(zip(target_ids, seeds))
    require(len(set(row_keys)) == rows, 'Duplicate target/repair case metadata')
    expected_rows = {(t, r) for t in targets for r in repair_seeds}
    require(set(row_keys) == expected_rows, 'Missing or unexpected target/repair cases')
    if aws:
        seed = arrays['editing_seed']
        require(seed.shape == () and np.issubdtype(seed.dtype, np.integer),
                'editing_seed: integer scalar required')
        require(int(seed) == editing_seed, 'Wrong editing_seed in AWS archive')
        drag_keys = integer_vector(arrays['drag_indices'], 'drag_indices', len(drags))
        require(len(set(drag_keys)) == len(drags) and set(drag_keys) == set(drags),
                'Missing or duplicate drag metadata')
    else:
        # These two metadata fields were not saved by C. This is an explicit
        # inference from the registered directory and original export contract.
        drag_keys = drags
    return {'row_keys': row_keys, 'rows': {key: i for i, key in enumerate(row_keys)},
            'drag_keys': drag_keys, 'drags': {key: i for i, key in enumerate(drag_keys)}}


def load_bundle(path: Path, **kwargs: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    return arrays, validate_bundle(arrays, **kwargs)


class Accumulator:
    """Point-count-weighted vector RMS; never average per-case RMS values."""

    def __init__(self) -> None:
        self.cases = 0
        self.points = 0
        self.sum_squares = {u: 0.0 for u in ('absolute', 'drag_normalized', 'height_normalized')}
        self.max_l2 = {u: 0.0 for u in self.sum_squares}
        self.max_component = {u: 0.0 for u in self.sum_squares}
        self.numeric_equal = True
        self.bitwise_equal = True
        self.exceeded_cases = 0
        self.worst: dict[str, Any] | None = None

    def add(self, case: dict[str, Any], identity: dict[str, Any]) -> None:
        self.cases += 1
        self.points += case['point_count']
        for unit in self.sum_squares:
            data = case[unit]
            self.sum_squares[unit] += data['sum_squared_l2']
            self.max_l2[unit] = max(self.max_l2[unit], data['max_l2'])
            self.max_component[unit] = max(self.max_component[unit], data['max_component_abs'])
        self.numeric_equal &= case['numeric_equal']
        self.bitwise_equal &= case['bitwise_equal']
        self.exceeded_cases += not case['within_tolerance']
        if self.worst is None or case['drag_normalized']['max_l2'] > self.worst['normalized_l2']:
            self.worst = {**identity, **case['worst_point'],
                          'normalized_l2': case['drag_normalized']['max_l2']}

    def finish(self) -> dict[str, Any]:
        require(self.points > 0, 'Cannot finish an empty coordinate accumulator')
        units = {unit: {'max_l2': self.max_l2[unit],
                        # RMS cannot exceed the maximum; cap only the roundoff
                        # artefact of a long sum at an inclusive boundary.
                        'rms_l2': min(self.max_l2[unit], math.sqrt(self.sum_squares[unit] / self.points)),
                        'max_component_abs': self.max_component[unit],
                        'sum_squared_l2': self.sum_squares[unit]}
                 for unit in self.sum_squares}
        return {'cases': self.cases, 'point_count': self.points, **units,
                'numeric_equal': self.numeric_equal, 'bitwise_equal': self.bitwise_equal,
                'exceeded_cases': self.exceeded_cases,
                'within_tolerance': self.exceeded_cases == 0
                    and units['drag_normalized']['rms_l2'] <= NORMALIZED_L2_TOLERANCE,
                'worst_point': self.worst}


def compare_case(aws: np.ndarray, c: np.ndarray, *, drag_length: float,
                 object_height: float) -> dict[str, Any]:
    require(aws.shape == c.shape and aws.ndim == 2 and aws.shape[1] == 3,
            'Case coordinates must have equal (points, 3) shapes')
    require(aws.dtype == c.dtype == np.dtype(np.float64), 'Case coordinates must be float64')
    require(len(aws) > 0 and bool(np.isfinite(aws).all()) and bool(np.isfinite(c).all()),
            'Case coordinates must be finite and nonempty')
    require(math.isfinite(drag_length) and drag_length > 0, 'Invalid drag length')
    require(math.isfinite(object_height) and object_height > 0, 'Invalid object height')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        difference = aws - c
        # hypot is stable when an input is finite but its naive square overflows.
        l2 = np.hypot.reduce(difference, axis=1)
        worst = int(np.argmax(l2))
        component = float(np.abs(difference).max())
        metrics = {}
        for unit, scale in (('absolute', 1.0), ('drag_normalized', drag_length),
                            ('height_normalized', object_height)):
            values = l2 / scale
            sum_sq = float(np.dot(values, values))
            require(math.isfinite(sum_sq), 'Nonfinite coordinate difference accumulation')
            metrics[unit] = {'max_l2': float(values.max()),
                             'rms_l2': min(float(values.max()), math.sqrt(sum_sq / len(values))),
                             'max_component_abs': component / scale,
                             'sum_squared_l2': sum_sq}
    return {'point_count': len(aws), **metrics,
            'numeric_equal': bool(np.array_equal(aws, c)),
            'bitwise_equal': bool(np.array_equal(aws.view(np.uint64), c.view(np.uint64))),
            'within_tolerance': metrics['drag_normalized']['max_l2'] <= NORMALIZED_L2_TOLERANCE
                and metrics['drag_normalized']['rms_l2'] <= NORMALIZED_L2_TOLERANCE,
            'worst_point': {'point_index': worst, 'aws_position': aws[worst].tolist(),
                            'c_position': c[worst].tolist(), 'difference': difference[worst].tolist(),
                            'absolute_l2': float(l2[worst])}}


def controls_check(positions: np.ndarray, rest: np.ndarray, controls: np.ndarray,
                   drag: np.ndarray) -> dict[str, Any]:
    expected = rest[controls] + drag
    observed = positions[controls]
    difference = observed - expected
    require(bool(np.isfinite(difference).all()), 'Nonfinite control check')
    return {'numeric_equal': bool(np.array_equal(observed, expected)),
            'bitwise_equal': bool(np.array_equal(observed.view(np.uint64), expected.view(np.uint64))),
            'max_l2': float(np.hypot.reduce(difference, axis=1).max()),
            'max_component_abs': float(np.abs(difference).max())}


def validate_intake(intake: dict[str, Any], plan: dict[str, Any], plan_file_sha: str,
                    *, expected_objects: int = EXPECTED_OBJECTS,
                    expected_targets: int = EXPECTED_TARGETS) -> dict[str, Any]:
    """Validate external identity receipt before any coordinate archive is opened."""
    require(intake.get('schema') == 'srepair_c_coordinate_intake_v1'
            and intake.get('schema_version') == 1, 'Wrong intake schema')
    require(intake.get('complete') is True and intake.get('status') == 'complete',
            'Intake is incomplete')
    require(intake.get('scope') == 'original-seen-val-only', 'Wrong intake scope')
    require(plan.get('scope') == 'seen-val-only', 'Wrong original plan scope')
    core = {key: value for key, value in plan.items() if key != 'plan_sha256'}
    require(canonical_digest(core) == plan.get('plan_sha256') == ACCEPTED_PLAN_ID,
            'Changed or unaccepted original plan')
    require(intake.get('accepted_plan_id') == ACCEPTED_PLAN_ID
            and intake.get('plan_file_sha256') == plan_file_sha, 'Plan/intake identity mismatch')
    for check in REQUIRED_CHECKS:
        require(intake.get('checks', {}).get(check) is True, f'Intake check missing: {check}')
    if 'expected_population' in intake:
        require(intake['expected_population'] == {
            'objects': expected_objects, 'valid_targets': expected_targets,
            'repair_seeds': list(REPAIR_SEEDS), 'drag_indices': list(DRAG_INDICES), 'points': POINTS},
            'Intake expected population differs')
    objects = {obj['object_id']: obj for obj in plan['objects']}
    require(len(objects) == len(plan['objects']) == expected_objects, 'Wrong plan object coverage')
    require(sum(len(obj['valid_targets']) for obj in objects.values()) == expected_targets,
            'Wrong common-valid target coverage')
    require(set(intake['objects']) == set(objects), 'Wrong intake object coverage')
    require(tuple(plan['repair_seeds']) == REPAIR_SEEDS
            and tuple(plan['drag_indices']) == DRAG_INDICES, 'Changed case axis in original plan')
    for oid, obj in objects.items():
        require(len(set(obj['valid_targets'])) == len(obj['valid_targets']), 'Duplicate plan targets')
        original = str(Path(plan['objects_root']) / oid / 'points.npy')
        expected_sha = plan['file_bindings'][original]
        require(intake['objects'][oid]['points']['sha256'] == expected_sha,
                f'{oid}: canonical points/point-order hash mismatch')
    checkpoints = intake['checkpoints']
    expected_keys = {f'{network}_seed{seed}' for network in ('A', 'B') for seed in REPAIR_SEEDS}
    require(len(checkpoints) == len(expected_keys)
            and {cp['key'] for cp in checkpoints} == expected_keys, 'Wrong checkpoint coverage')
    for cp in checkpoints:
        require(cp['key'] == f"{cp['network']}_seed{cp['editing_seed']}", 'Checkpoint key mismatch')
        rows = cp['files']
        require(len(rows) == len(objects) and {x['object_id'] for x in rows} == set(objects),
                f"{cp['key']}: wrong file coverage")
        for row in rows:
            if 'target_ids' in row:
                require(row['target_ids'] == objects[row['object_id']]['valid_targets'],
                        'Intake per-file target identities differ')
    return objects


def preflight(intake: dict[str, Any], plan: dict[str, Any], plan_file_sha: str,
              aws_root: Path, c_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    objects = validate_intake(intake, plan, plan_file_sha)
    bindings = intake['bindings']
    constraints = parse_constraints(read_json(bound_file(bindings['constraints'], 'constraints')))
    selected = read_json(bound_file(bindings['selected_checkpoints'], 'checkpoint index'))
    aws_files = read_json(bound_file(bindings['aws_files_sha256'], 'AWS file hash index'))
    bound_file(bindings['export_receipt'], 'AWS export receipt')
    c_results = {network: read_json(bound_file(bindings['c_results'][network], f'C {network} result'))
                 for network in ('A', 'B')}
    selected_index = {(x['network'], x['editing_seed']): x for x in selected['selected_checkpoints']}
    require(set(selected_index) == {(n, s) for n in ('A', 'B') for s in REPAIR_SEEDS}
            and len(selected['selected_checkpoints']) == 6, 'Wrong checkpoint index coverage')
    require(set(constraints) == set(objects), 'Wrong constraints object coverage')
    expected_aws_files = set()
    for oid, obj in objects.items():
        cons = constraints[oid]
        require(cons['points_npy_sha256'] == intake['objects'][oid]['points']['sha256'],
                f'{oid}: points hash differs from constraints')
        require(cons['category'] == obj['category'] and cons['points'] == POINTS,
                f'{oid}: category or point count differs')
        require(set(cons['valid_targets']) == set(obj['valid_targets'])
                and len(cons['valid_targets']) == len(obj['valid_targets'])
                and set(cons['targets']) == {str(t) for t in obj['valid_targets']},
                f'{oid}: wrong constraint target coverage')
        require(math.isfinite(cons['object_height']) and cons['object_height'] > 0,
                f'{oid}: invalid height')
        # Hash canonical points now; loading is deferred until its coordinate pair.
        bound_file(intake['objects'][oid]['points'], f'{oid} canonical points')
        for target in cons['targets'].values():
            indices = np.asarray(target['control_indices'])
            require(indices.ndim == 1 and len(indices) > 0
                    and np.issubdtype(indices.dtype, np.integer)
                    and len(set(indices.tolist())) == len(indices)
                    and bool(((indices >= 0) & (indices < POINTS)).all()), 'Invalid control indices')
            drags = np.asarray(target['drags'], np.float64)
            require(drags.shape == (16, 3) and bool(np.isfinite(drags).all())
                    and bool((np.hypot.reduce(drags, axis=1) > 0).all()), 'Invalid drag constraints')
    for cp in intake['checkpoints']:
        registered = selected_index[(cp['network'], cp['editing_seed'])]
        require(cp['checkpoint_sha256'] == registered['sha256'], 'Wrong checkpoint SHA binding')
        result = c_results[cp['network']]
        require(result['complete'] is True, 'C coordinate source is not complete')
        for row in cp['files']:
            oid = row['object_id']
            aws_rel = f"coordinates/{cp['key']}/{oid}.npz"
            c_rel = f"replay_{cp['network']}/{aws_rel}"
            require(row['aws_relative_path'] == aws_rel and row['c_relative_path'] == c_rel,
                    'Coordinate filename does not match checkpoint/object key')
            require(aws_files.get(aws_rel) == row['aws_sha256'], 'AWS source-index SHA differs')
            require(result['coordinate_output_files_sha256'].get(aws_rel) == row['c_sha256'],
                    'C original-result coordinate SHA differs')
            # The full per-file hashes are checked immediately before loading.
            within(aws_root, aws_rel)
            within(c_root, c_rel)
            expected_aws_files.add(aws_rel)
    actual_files = {str(p.relative_to(aws_root)) for p in (aws_root / 'coordinates').rglob('*.npz')}
    require(actual_files == expected_aws_files, 'Unexpected or missing AWS coordinate archives')
    return objects, constraints


CSV_FIELDS = ('checkpoint', 'network', 'editing_seed', 'object_id', 'target_id',
              'repair_seed', 'drag_index', 'stage', 'point_count', 'drag_length',
              'object_height', 'max_l2', 'rms_l2', 'max_component_abs',
              'drag_normalized_max_l2', 'drag_normalized_rms_l2',
              'drag_normalized_max_component_abs', 'height_normalized_max_l2',
              'height_normalized_rms_l2', 'height_normalized_max_component_abs',
              'numeric_equal', 'bitwise_equal', 'within_tolerance', 'worst_point_index',
              'aws_control_exact', 'c_control_exact', 'aws_control_max_l2', 'c_control_max_l2')


def csv_row(identity: dict[str, Any], stage: str, data: dict[str, Any], *, drag: float,
            height: float, aws_controls: dict[str, Any], c_controls: dict[str, Any]) -> dict[str, Any]:
    row = {**identity, 'stage': stage, 'point_count': data['point_count'],
           'drag_length': drag, 'object_height': height,
           'numeric_equal': data['numeric_equal'], 'bitwise_equal': data['bitwise_equal'],
           'within_tolerance': data['within_tolerance'],
           'worst_point_index': data['worst_point']['point_index'],
           'aws_control_exact': aws_controls['numeric_equal'], 'c_control_exact': c_controls['numeric_equal'],
           'aws_control_max_l2': aws_controls['max_l2'], 'c_control_max_l2': c_controls['max_l2']}
    for unit, prefix in (('absolute', ''), ('drag_normalized', 'drag_normalized_'),
                         ('height_normalized', 'height_normalized_')):
        for metric in ('max_l2', 'rms_l2', 'max_component_abs'):
            row[prefix + metric] = data[unit][metric]
    return row


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    processed = []
    last_case: dict[str, Any] | None = None
    registration = {
        'schema': 'srepair_c_coordinate_comparison_registration_v1', 'complete': False,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_file_sha256': sha256(Path(__file__)), 'reference_label': LABEL,
        'intake': str(Path(args.intake).resolve()), 'expected_intake_sha256': args.intake_sha256,
        'plan': str(Path(args.plan).resolve()), 'accepted_plan_id': ACCEPTED_PLAN_ID,
        'expected_population': {'objects': EXPECTED_OBJECTS, 'valid_targets': EXPECTED_TARGETS,
                                'checkpoints': 6, 'points_per_case': POINTS,
                                'cases_per_checkpoint': EXPECTED_CASES_PER_CHECKPOINT,
                                'point_comparisons_per_checkpoint_per_stage': EXPECTED_CASES_PER_CHECKPOINT * POINTS},
        'tolerance': {'normalized_pointwise_l2_max': NORMALIZED_L2_TOLERANCE,
                      'normalized_pooled_vector_rms': NORMALIZED_L2_TOLERANCE,
                      'normalizer': 'registered drag length', 'boundary_inclusive': True,
                      'chosen_before_coordinate_arrays_are_opened': True},
        'pairing': 'checkpoint/object/target/repair_seed/drag_index; canonical point index unchanged',
        'c_inferred_metadata': {'editing_seed': 'registered checkpoint directory', 'drag_indices': list(DRAG_INDICES)},
        'alignment_point_reordering_or_filtering': False,
        'model_solver_GT_scoring_or_bootstrap_run': False,
        'historical_training_outputs_available': False,
        'strict_original_coordinate_replay_admission': False,
    }
    atomic_json(output / 'REGISTRATION.json', registration)
    try:
        require(sha256(args.intake) == args.intake_sha256, 'External intake SHA-256 mismatch')
        intake, plan = read_json(args.intake), read_json(args.plan)
        aws_root, c_root = Path(args.aws_root).resolve(), Path(args.c_replay_root).resolve()
        objects, constraints = preflight(intake, plan, sha256(args.plan), aws_root, c_root)
        # Save exact intake and plan bindings before opening the first coordinate array.
        atomic_json(output / 'BOUND_INPUTS.json', {'intake_sha256': args.intake_sha256,
                    'plan_file_sha256': sha256(args.plan), 'intake': intake,
                    'aws_root': str(aws_root), 'c_replay_root': str(c_root)})
        checkpoints = {}
        control_failures = 0
        with (output / 'per_case.csv').open('w', newline='') as handle, \
                (output / 'over_tolerance.csv').open('w', newline='') as exceeded_handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            exceeded_writer = csv.DictWriter(exceeded_handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            exceeded_writer.writeheader()
            for cp in sorted(intake['checkpoints'], key=lambda x: x['key']):
                totals = {stage: Accumulator() for stage in ('raw', 'clamped')}
                object_results = {}
                for file in sorted(cp['files'], key=lambda x: x['object_id']):
                    oid = file['object_id']
                    last_case = {'checkpoint': cp['key'], 'object_id': oid}
                    aws_path = within(aws_root, file['aws_relative_path'])
                    c_path = within(c_root, file['c_relative_path'])
                    require(sha256(aws_path) == file['aws_sha256'], f'{aws_path}: SHA-256 mismatch')
                    require(sha256(c_path) == file['c_sha256'], f'{c_path}: SHA-256 mismatch')
                    targets = tuple(objects[oid]['valid_targets'])
                    aws, aws_index = load_bundle(aws_path, aws=True, editing_seed=cp['editing_seed'], targets=targets)
                    c, c_index = load_bundle(c_path, aws=False, editing_seed=cp['editing_seed'], targets=targets)
                    points_path = bound_file(intake['objects'][oid]['points'], f'{oid} canonical points')
                    rest = np.asarray(np.load(points_path, allow_pickle=False), np.float64)
                    require(rest.shape == (POINTS, 3) and bool(np.isfinite(rest).all()), 'Invalid canonical points')
                    height = float(constraints[oid]['object_height'])
                    local = {stage: Accumulator() for stage in ('raw', 'clamped')}
                    control_stats = {'aws_max_l2': 0.0, 'c_max_l2': 0.0, 'failed_cases': 0}
                    for target, repair in sorted(aws_index['rows']):
                        ai, ci = aws_index['rows'][(target, repair)], c_index['rows'][(target, repair)]
                        cons = constraints[oid]['targets'][str(target)]
                        controls = np.asarray(cons['control_indices'], np.int64)
                        for drag_index in DRAG_INDICES:
                            ad, cd = aws_index['drags'][drag_index], c_index['drags'][drag_index]
                            vector = np.asarray(cons['drags'][drag_index], np.float64)
                            length = float(np.hypot.reduce(vector))
                            last_case = {'checkpoint': cp['key'], 'network': cp['network'],
                                         'editing_seed': cp['editing_seed'], 'object_id': oid,
                                         'target_id': target, 'repair_seed': repair, 'drag_index': drag_index}
                            ac = controls_check(aws['clamped_positions'][ai, ad], rest, controls, vector)
                            cc = controls_check(c['clamped_positions'][ci, cd], rest, controls, vector)
                            control_stats['aws_max_l2'] = max(control_stats['aws_max_l2'], ac['max_l2'])
                            control_stats['c_max_l2'] = max(control_stats['c_max_l2'], cc['max_l2'])
                            failed_control = not (ac['numeric_equal'] and cc['numeric_equal'])
                            control_stats['failed_cases'] += failed_control
                            control_failures += failed_control
                            for stage in ('raw', 'clamped'):
                                data = compare_case(aws[f'{stage}_positions'][ai, ad],
                                                    c[f'{stage}_positions'][ci, cd],
                                                    drag_length=length, object_height=height)
                                local[stage].add(data, last_case)
                                totals[stage].add(data, last_case)
                                row = csv_row(last_case, stage, data, drag=length, height=height,
                                              aws_controls=ac, c_controls=cc)
                                writer.writerow(row)
                                if not data['within_tolerance'] or failed_control:
                                    exceeded_writer.writerow(row)
                    object_results[oid] = {
                        **{stage: local[stage].finish() for stage in ('raw', 'clamped')},
                        'rows_order_equal': aws_index['row_keys'] == c_index['row_keys'],
                        'drag_order_equal': aws_index['drag_keys'] == c_index['drag_keys'],
                        'order_equal': aws_index['row_keys'] == c_index['row_keys']
                            and aws_index['drag_keys'] == c_index['drag_keys'],
                        'file_sha_equal': file['aws_sha256'] == file['c_sha256'],
                        'post_clamp_constraints': control_stats}
                    processed.append({'checkpoint': cp['key'], 'object_id': oid})
                    handle.flush()
                    exceeded_handle.flush()
                    del aws, c, rest
                for accumulator in totals.values():
                    require(accumulator.cases == EXPECTED_CASES_PER_CHECKPOINT
                            and accumulator.points == EXPECTED_CASES_PER_CHECKPOINT * POINTS,
                            'Incomplete checkpoint case/point coverage')
                checkpoints[cp['key']] = {
                    'checkpoint_sha256': cp['checkpoint_sha256'], 'objects': object_results,
                    **{stage: totals[stage].finish() for stage in ('raw', 'clamped')}}
                atomic_json(output / f"{cp['key']}_summary.json", checkpoints[cp['key']])
        require(len(processed) == 6 * EXPECTED_OBJECTS and len(checkpoints) == 6,
                'Incomplete final coverage')
        within_tolerance = all(cp[stage]['within_tolerance'] for cp in checkpoints.values()
                               for stage in ('raw', 'clamped'))
        result = {
            'schema': 'srepair_c_coordinate_comparison_v1', 'complete': True,
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'reference_label': LABEL, 'intake_sha256': args.intake_sha256,
            'registration_sha256': sha256(output / 'REGISTRATION.json'),
            'accepted_plan_id': ACCEPTED_PLAN_ID,
            'coordinate_within_tolerance': within_tolerance,
            'post_clamp_controls_exact': control_failures == 0,
            'post_clamp_constraint_failures': control_failures,
            'numerical_agreement': within_tolerance and control_failures == 0,
            'numerical_agreement_scope': 'C retained replay versus the fixed-checkpoint coordinate re-export only',
            'export_metrics_exact_match': intake.get('export_metrics_exact_match',
                intake.get('checks', {}).get('export_metrics_exact_match')),
            'intake_export_metric_evidence': intake.get('metrics'),
            'historical_training_outputs_available': False,
            'strict_original_coordinate_replay_admission': False,
            'historical_admission_note': 'This audit does not recover or compare historical training-time coordinate outputs.',
            'processed_file_pairs': len(processed), 'checkpoints': checkpoints,
            'output_files_sha256': {name: sha256(output / name) for name in ('per_case.csv', 'over_tolerance.csv')},
        }
        # No final complete result is written until every registered case is finite
        # and accounted for. Numeric disagreement is complete, but it is not a pass.
        atomic_json(output / 'SUMMARY.json', result)
        return result
    except Exception as error:
        atomic_json(output / 'FAILURE.json', {'schema': 'srepair_c_coordinate_comparison_failure_v1',
                    'complete': False, 'reference_label': LABEL,
                    'intake_sha256': args.intake_sha256, 'processed_file_pairs': processed,
                    'last_case': last_case, 'error_type': type(error).__name__, 'error': str(error),
                    'registration_sha256': sha256(output / 'REGISTRATION.json')})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aws-root', 'c-replay-root', 'intake', 'intake-sha256', 'plan', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({key: result[key] for key in ('complete', 'numerical_agreement', 'coordinate_within_tolerance',
                                                  'post_clamp_controls_exact', 'processed_file_pairs')}))


if __name__ == '__main__':
    main()
