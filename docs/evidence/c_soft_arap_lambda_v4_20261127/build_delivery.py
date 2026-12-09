"""Extract the completed lambda-selection delivery. Display only; standard library.

Run only after FREEZE.json and both independent audit receipts are complete.
This helper reads saved JSON and immutable Git blobs. It never imports NumPy,
solver/model packages, original objects, GT arrays, or probability arrays.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

SOURCE_COMMIT = 'e7f2bbe6ef2991765a9066c547e6e921e60968a2'
EXPECTED_CATEGORIES = ('Bookcase', 'Chair', 'Lamp', 'Mug', 'Sofa', 'Table')
EXPECTED_GRID = {(h, a) for h in (1, 10, 100) for a in (1, 10, 100)}
SOURCE_FILES = ('c_comparators.py', 'c_metrics.py', 'c_select_lambda.py', '_frozen_drag_solver.py')
EXPECTED_AUDIT_SCHEMAS = {
    'srepair_c_lambda_independent_source_integrity_v1',
    'c_independent_complete_lambda_arithmetic_audit_v1',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def contains(value, expected):
    if isinstance(value, dict):
        return any(contains(v, expected) for v in value.values())
    if isinstance(value, list):
        return any(contains(v, expected) for v in value)
    return value == expected


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def snapshot_sources(repo, commit, plan, destination):
    source_hashes = {}
    for name in SOURCE_FILES:
        matches = [(p, h) for p, h in plan['source_bindings'].items() if Path(p).name == name]
        require(len(matches) == 1, 'Missing or duplicate registered source: ' + name)
        data = subprocess.check_output(['git', '-C', str(repo), 'show',
                                        f'{commit}:src/srepair/edit/{name}'])
        require(sha_bytes(data) == matches[0][1], 'Source commit differs from saved plan: ' + name)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        source_hashes[name] = matches[0][1]
    (destination / 'README.md').write_text(
        '# Immutable registered C source snapshot\n\n'
        f'These files are unchanged Git blobs from `{commit}`. Their bytes match '
        'the completed plan source bindings. This is an audit snapshot, not a '
        'second implementation or a request to rerun selection. Import the '
        'tracked `srepair.edit` package at the registered source revision for '
        'the Network B preprocessing interface.\n')
    return source_hashes


def audit_is_complete(value):
    # Actual review receipts are copied untouched; admission requires an explicit
    # complete marker and a binding to the completed run or its fixed plan.
    # A partial receipt with a preliminary "passed" field is not sufficient.
    return value.get('complete') is True


def build(*, repo, run_root, launch_path, audit_paths, output, source_commit=SOURCE_COMMIT,
          reference_release_url=None):
    repo, run_root = Path(repo).resolve(), Path(run_root).resolve()
    final_output = Path(output)
    final_output = (final_output if final_output.is_absolute() else repo / final_output).resolve()
    require(not final_output.exists(), 'Do not overwrite an existing curated delivery')
    output = final_output.with_name(final_output.name + '.building')
    require(not output.exists(), 'Inspect or remove the previous unfinished .building delivery first')
    freeze_path, plan_path = run_root / 'FREEZE.json', run_root / 'PLAN.json'
    require(freeze_path.is_file() and plan_path.is_file(), 'Completed FREEZE.json and PLAN.json required')
    freeze, plan, launch = read(freeze_path), read(plan_path), read(launch_path)
    require(freeze.get('schema') == 'srepair_c_soft_arap_lambda_freeze_v1'
            and freeze.get('complete') is True, 'Selection is not complete')
    require(plan['schema'] == 'srepair_c_lambda_selection_plan_v1'
            and plan['scope'] == 'seen-val-only', 'Wrong saved plan scope')
    require(freeze['plan_sha256'] == plan['plan_sha256'] and freeze['plan_file_sha256'] == sha(plan_path),
            'FREEZE does not bind the provided PLAN')
    require(contains(launch, plan['plan_sha256']) or contains(launch, sha(plan_path)),
            'Launch receipt does not bind the completed plan')
    require(len(plan['objects']) == len(freeze['objects']) == 55
            and freeze['valid_targets'] == 459 and freeze['observations'] == 198288,
            'Completed inventory differs from the registered delivery')
    require(freeze['bootstrap_performed'] is False and freeze['new_model_inference'] is False
            and freeze['model_training'] is False and freeze['old_test_or_new_holdout_access'] is False,
            'Unexpected scientific scope in saved receipt')
    grid = freeze['grid']
    require(len(grid) == 9 and {(r['lambda_h'], r['lambda_a']) for r in grid} == EXPECTED_GRID,
            'All nine saved candidates are required')
    require(all(set(r['categories']) == set(EXPECTED_CATEGORIES) for r in grid),
            'All six saved categories are required')
    require(len(audit_paths) == 2 and len({Path(p).resolve() for p in audit_paths}) == 2,
            'Two distinct completed independent audit receipts are required')
    audits = []
    for path in audit_paths:
        value = read(path)
        require(audit_is_complete(value), 'An independent audit is incomplete: ' + str(path))
        require(contains(value, sha(freeze_path)) or contains(value, plan['plan_sha256'])
                or contains(value, sha(plan_path)), 'Audit does not bind the completed run: ' + str(path))
        audits.append((Path(path), value))
    require({value.get('schema') for _, value in audits} == EXPECTED_AUDIT_SCHEMAS,
            'Require the completed source-integrity and arithmetic audit receipts')
    # Reproduce saved metadata only. No candidate is selected or rescored here.
    chosen = freeze['selected']
    chosen_pair = (chosen['lambda_h'], chosen['lambda_a'])
    chosen_rows = [r for r in grid if (r['lambda_h'], r['lambda_a']) == chosen_pair]
    require(len(chosen_rows) == 1 and chosen_rows[0]['balanced_error'] == chosen['score'],
            'Saved chosen metadata differs from its saved row')
    require(chosen['tie_tolerance'] == 1e-4 and chosen_pair in {tuple(p) for p in chosen['tied_pairs']},
            'Saved tie metadata is inconsistent')
    require(set(freeze_obj['object_id'] for freeze_obj in freeze['objects'])
            == set(obj['object_id'] for obj in plan['objects']), 'Object inventory mismatch')
    invalid = []
    for obj in plan['objects']:
        for target in sorted(set(range(obj['target_count'])) - set(obj['valid_targets'])):
            invalid.append({'object_id': obj['object_id'], 'category': obj['category'],
                            'target_index': target,
                            'policy': 'Excluded by frozen common-valid reference list for every candidate/input'})
    require(len(invalid) == freeze['excluded_targets'], 'Saved common invalid-target counts disagree')
    output.mkdir(parents=True)
    evidence = output / 'evidence'
    evidence.mkdir()
    for src, name in [(freeze_path, 'FREEZE.json'), (plan_path, 'PLAN.json'),
                      (Path(launch_path), 'LAUNCH.json')]:
        shutil.copyfile(src, evidence / name)
        require(sha(src) == sha(evidence / name), 'Evidence copy changed bytes')
    audit_destinations = []
    for index, (src, value) in enumerate(audits, 1):
        destination = evidence / f'INDEPENDENT_AUDIT_{index}.json'
        shutil.copyfile(src, destination)
        require(sha(src) == sha(destination), 'Audit copy changed bytes')
        audit_destinations.append(destination.name)
    sources = snapshot_sources(repo, source_commit, plan, output / 'source_snapshot')
    tied = {tuple(p) for p in chosen['tied_pairs']}
    global_rows, category_rows = [], []
    for row in sorted(grid, key=lambda r: (r['lambda_h'], r['lambda_a'])):
        pair = (row['lambda_h'], row['lambda_a'])
        global_rows.append({'lambda_h': pair[0], 'lambda_a': pair[1],
                            'category_macro_balanced_error': row['balanced_error'],
                            'saved_selected_pair': pair == chosen_pair,
                            'saved_tie_candidate': pair in tied,
                            'saved_minimum_grid_score': chosen['minimum_grid_score']})
        for category in EXPECTED_CATEGORIES:
            category_rows.append({'lambda_h': pair[0], 'lambda_a': pair[1], 'category': category,
                                  'balanced_error': row['categories'][category],
                                  'valid_objects': row['valid_objects_by_category'][category]})
    write_csv(output / 'tables/grid_category_macro.csv',
              ['lambda_h', 'lambda_a', 'category_macro_balanced_error', 'saved_selected_pair',
               'saved_tie_candidate', 'saved_minimum_grid_score'], global_rows)
    write_csv(output / 'tables/grid_by_category.csv',
              ['lambda_h', 'lambda_a', 'category', 'balanced_error', 'valid_objects'], category_rows)
    write_csv(output / 'tables/common_invalid_targets.csv',
              ['object_id', 'category', 'target_index', 'policy'], invalid)
    grid_text = '\n'.join(
        f"| {r['lambda_h']} | {r['lambda_a']} | {r['category_macro_balanced_error']:.8f} | "
        f"{'yes' if r['saved_selected_pair'] else ''} | {'yes' if r['saved_tie_candidate'] else ''} |"
        for r in global_rows)
    reference_link = ''
    if reference_release_url:
        require(reference_release_url.startswith('https://github.com/yongyi2002/selection-repair/releases/tag/'),
                'Unexpected reference-release URL')
        reference_link = f' The [A seen-val reference package]({reference_release_url}) remains separate.'
    runtime = freeze['runtime']
    readme = f'''# Frozen global soft-ARAP weights — revision 4
+
+**Selected pair: `lambda_h={chosen_pair[0]}`, `lambda_a={chosen_pair[1]}`.**
+This is the one global pair saved by the completed registered selection run.
+Its saved category-macro balanced error is **{chosen['score']:.8f}**; the saved
+numerical minimum over the grid is **{chosen['minimum_grid_score']:.8f}**.
+The `1e-4` tie rule allows a lexicographically earlier pair within that tolerance
+to differ from the numerical minimum. The saved tied list is
+`{json.dumps(chosen['tied_pairs'])}`. These fields are extracted unchanged;
+this report does not rerun the choice.
+
+## Scope and result table
+
+Only the original **55 seen-val objects**, six seen categories, three frozen
+B02 repair-input seeds and all 16 registered drags are used. The common-valid
+reference list contains **459 targets**; **{freeze['excluded_targets']}** targets
+are excluded identically for every candidate and repair input. The completed
+inventory has **198,288 candidate/seed/target/drag observations** (459 × 16 ×
+3 × 9).{reference_link}
+
+The primary metric is half the sum of target-region and background Euclidean
+RMS error to the GT-conditioned reference, normalized by drag length. Aggregation
+is drags within target, targets within object, repair-input seeds within object,
+objects within category, then equal category means. The three upstream seeds are
+fixed input conditions, not independent subjects. No editing network is trained
+or evaluated here, and no bootstrap/confidence interval is produced.
+
+| lambda_h | lambda_a | Saved category-macro error | Saved selected pair | Saved tie candidate |
+|---|---|---:|---|---|
+{grid_text}
+
+Exact saved values are in [all nine global rows](tables/grid_category_macro.csv)
+and [all 54 category rows](tables/grid_by_category.csv). The
+[common invalid-target list](tables/common_invalid_targets.csv) comes from the
+frozen PLAN validity lists, not model performance. Reference invalidity is shared
+by all methods. Display rounding above does not change either raw CSV or the
+original receipts.
+
+## Fixed interface for Network B
+
+Use this pair unchanged for the primary comparator and every Network B baseline
+input variant. Do not select a pair per target, category, repair seed or training
+source. Probabilities are used directly, without thresholding; control point
+indices and drag remain exactly the registered ones. The editor's DINO input
+continues to use the single frozen full-train PCA/scale. Upstream cross-fitting
+remains the separately registered per-fold seed-0 repair procedure.
+
+```python
+import hashlib
+import json
+from pathlib import Path
+import numpy as np
+from srepair.edit.c_comparators import prepare_graph, prepare_soft_arap
+
+def baseline_for_network_b(points, repaired_probabilities, control_indices,
+                           drag, freeze_path):
+    data = Path(freeze_path).read_bytes()
+    if hashlib.sha256(data).hexdigest() != "{sha(freeze_path)}":
+        raise ValueError("Use the unchanged published C FREEZE.json")
+    frozen = json.loads(data)
+    if (frozen.get("schema") != "srepair_c_soft_arap_lambda_freeze_v1"
+            or frozen.get("complete") is not True):
+        raise ValueError("A completed C lambda freeze is required")
+    selected = frozen["selected"]
+    graph = prepare_graph(np.asarray(points, dtype=np.float64))
+    context = prepare_soft_arap(
+        graph, repaired_probabilities, control_indices,
+        selected["lambda_h"], selected["lambda_a"],
+    )
+    baseline_positions = context.solve(drag).positions
+    return baseline_positions, baseline_positions - graph.p
+```
+
+Use the tracked C implementation at the registered source revision, with the
+package installed or `PYTHONPATH=src`; the copied audit snapshot is not an
+independently runnable package. The function arguments are the caller's
+original-order canonical points, matched soft probabilities, registered
+sampled control indices and drag. It returns absolute positions and displacement.
+The hash check binds this exact completed freeze, including a byte-identical
+copy in this delivery; do not rewrite its JSON or substitute a later weight choice.
+
+The result is **absolute positions**, already hard-clamped at the controls.
+Subtract original float64 points once if a displacement interface is needed.
+The corresponding residual supervision is `reference_positions -
+baseline_positions`, not another subtraction of the original points.
+LU may be reused for the same graph/probabilities/controls/weights, while every
+drag starts from the registered original-pose initialization. The solver keeps
+20 local/global iterations. Its energy coefficient convention is the one in
+the registered comparator source, not a rescaled lambda interpretation.
+
+## Provenance, timing and audit
+
+The executed C source commit is `{source_commit}`. Its four registered source
+blobs are copied unchanged in [source_snapshot](source_snapshot/README.md) and
+match PLAN's source hashes. Comparator-4 source SHA-256 is
+`{sources['c_comparators.py']}`.
+The numerical teacher/graph module remains
+`{sources['_frozen_drag_solver.py']}`. No frozen selection-repair model/PCA is
+modified.
+
+- [Unchanged FREEZE](evidence/FREEZE.json), [unchanged PLAN](evidence/PLAN.json)
+  and [launch record](evidence/LAUNCH.json) retain the original hashes and paths.
+- [Independent audit 1](evidence/{audit_destinations[0]}) and
+  [independent audit 2](evidence/{audit_destinations[1]}) are copied byte-for-byte.
+- The controller recorded {freeze['elapsed_seconds']:.3f} seconds, with
+  {runtime['workers']} CPU workers and {runtime['threads_per_worker']} numerical
+  thread per worker. This is the saved selection-controller timing, not an
+  end-to-end editing/network speed comparison. Per-candidate/seed/target timings
+  and diagnostics remain in the complete per-object result archive.
+
+Only the saved complete JSON, immutable Git source blobs and completed audit
+receipts were read to build this report. No NPY/GT array, original object data,
+solver, model, inference, bootstrap, or new candidate evaluation was run by the
+report helper. The complete per-object JSONs belong in the Release archive,
+not Git; the raw reference package is not duplicated here.
+
+This is a selection-set hyperparameter freeze for the separately confirmed
+post-freeze extension, not held-out evidence of editing improvement. The original
+155 test objects and immutable `freeze-2026-11-28` study remain untouched. A new
+held-out object list/deduplication freeze and the other registered admission
+stages are still prerequisites for editing-network training and later one-time
+new-held-out evaluation. No success claim, neural-training result or speedup is
+established by choosing these geometric weights.
+'''.replace('\n+', '\n')
    (output / 'README.md').write_text(readme)
    receipt = {
        'schema': 'srepair_display_only_lambda_delivery_v1', 'complete': True,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': source_commit,
        'report_helper_sha256': sha(Path(__file__)),
        'input_sha256': {'FREEZE.json': sha(freeze_path), 'PLAN.json': sha(plan_path),
                         'LAUNCH.json': sha(launch_path),
                         **{f'audit_{i}': sha(path) for i, path in enumerate(audit_paths, 1)}},
        'output_source_sha256': sources,
        'output_csv_sha256': {p.name: sha(p) for p in sorted((output / 'tables').glob('*.csv'))},
        'row_counts': {'grid_category_macro': len(global_rows), 'grid_by_category': len(category_rows),
                       'common_invalid_targets': len(invalid)},
        'saved_selected': chosen, 'source_scope': 'completed saved JSON and immutable Git blobs only',
        'new_candidate_choice': False, 'new_statistics': False,
        'original_arrays_read': False, 'new_inference_or_solver_execution': False,
        'new_bootstrap': False,
    }
    write_json(output / 'DISPLAY_ONLY_EXTRACTION.json', receipt)
    # Local links are a presentation check, not scientific validation.
    import re
    for target in re.findall(r'\]\(([^)]+)\)', readme):
        if not target.startswith(('https://', 'http://', '#')):
            require((output / target.split('#')[0]).exists(), 'Broken report link: ' + target)
    # Only the fully checked presentation directory receives the final name.
    # On a display/build error, a .building directory cannot masquerade as final.
    output.rename(final_output)
    print(json.dumps({'complete': True, 'output': str(final_output), 'global_rows': 9,
                      'category_rows': 54, 'display_only': True}), flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--launch', type=Path, required=True)
    parser.add_argument('--audit', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, default=Path('docs/results/c-soft-arap-lambda-v4-20261127'))
    parser.add_argument('--source-commit', default=SOURCE_COMMIT)
    parser.add_argument('--reference-release-url')
    args = parser.parse_args(argv)
    build(repo=args.repo, run_root=args.run_root, launch_path=args.launch,
          audit_paths=args.audit, output=args.output, source_commit=args.source_commit,
          reference_release_url=args.reference_release_url)


if __name__ == '__main__':
    main()
