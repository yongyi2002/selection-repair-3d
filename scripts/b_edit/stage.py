"""Run-host helper for B's editing-network screening (revision 4).

  preflight  verify environment, input bundle and A's reference packages
  configs    write stage-1 configs (seed 0: networks A/B x lr {1e-3, 3e-4}, 20,000
             updates with a 10,000 snapshot, plus a separate 10,000-update A run that
             checks the snapshot equivalence bit for bit)
  select     after stage 1: per-network selection, stop rule against comparator 4,
             equivalence check; writes selection.json and, if continuing, stage-2 configs
  summary    after stage 2: seen-val aggregate over editing seeds 0-2 for both networks

Revision 5 (guard-aware network B; docs/decisions.md, revision 5):
  r5configs  zero-weight regression configs (revision-4 code and revision-5 code, networks
             A and B, 1,000 updates) and the four seed-0 screening configs
  r5regress  compare the regression runs bit for bit; writes regression.json
  r5select   screen and select on seen val; writes r5_selection.json and, if a setting
             passes, the seed 1 and 2 configs
  r5summary  seen-val aggregate of the selected setting over editing seeds 0-2

All paths are given explicitly; outputs are never overwritten.

Usage (repository root, PYTHONPATH=src):
  python scripts/b_edit/stage.py preflight --inputs IN --train-refs TR --val-refs VR
  python scripts/b_edit/stage.py configs   --inputs IN --train-refs TR --val-refs VR --runs RUNS
  python scripts/b_edit/stage.py select    --runs RUNS
  python scripts/b_edit/stage.py summary   --runs RUNS
  python scripts/b_edit/stage.py r5configs --runs RUNS --r5 RUNS5
  python scripts/b_edit/stage.py r5regress --r5 RUNS5 --new-commit COMMIT
  python scripts/b_edit/stage.py r5select  --runs RUNS --r5 RUNS5
  python scripts/b_edit/stage.py r5summary --runs RUNS --r5 RUNS5
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

EXPECTED = {
    'FREEZE.json': 'e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382',
    'frozen_holdout60.json': 'fad4e6ce5232a58fda63024fb15e0bfbef593d6338bac9b9f3b558e0421e8b4c',
    'bulk500.json': '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b',
    'crossfit/oof_index.json': '116b4e73b7846c0f0b4afc47c287fe03fbb7724e425de407a00a98768daef9e4',
}
REFERENCE_FILES_SHA256 = {
    'train': 'a25b0abe55fa3b09063d244788ffc98cc0077b9bc444bd2220b479fdd7e49e02',
    'val': 'fe3d6753d5a8ef5c819205c7d092cd6241ff6b43db13bdbaa68eba6cec4ce553',
}
BUNDLE_INDEX_SHA256 = '56b0e7bf23eba89d6ed91a61d8ae3786a800d7d33136bc4abd259d8fab58f1b3'
VERSIONS = {'torch': '2.5.1', 'numpy': '1.26.4', 'scipy': '1.15.3'}
LRS = {'lr1e-3': 1e-3, 'lr3e-4': 3e-4}
TIE = 1e-4


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fail(message):
    sys.exit(f'FAILED: {message}')


def preflight(a):
    import numpy, scipy, torch
    got = {'torch': torch.__version__.split('+')[0], 'numpy': numpy.__version__, 'scipy': scipy.__version__}
    if got != VERSIONS:
        fail(f'environment {got}, expected {VERSIONS}')
    inputs = Path(a.inputs)
    if sha(inputs / 'INPUTS_SHA256.json') != BUNDLE_INDEX_SHA256:
        fail('INPUTS_SHA256.json is not the registered bundle v1 index')
    listed = json.loads((inputs / 'INPUTS_SHA256.json').read_text())
    on_disk = {str(f.relative_to(inputs)) for f in inputs.rglob('*') if f.is_file()} - {'INPUTS_SHA256.json'}
    if set(listed) != on_disk:
        fail(f'bundle file set differs: {len(set(listed) ^ on_disk)} paths')
    for name, h in listed.items():
        if sha(inputs / name) != h:
            fail(f'hash mismatch {name}')
    for name, h in EXPECTED.items():
        if listed.get(name) != h:
            fail(f'{name} is not the registered version')
    registry = json.loads(Path('docs/seed_registry_b_models.json').read_text())
    for row in registry:
        if row['arm'] == 'B02' and listed.get(f'b02/seed{row["seed"]}/checkpoint.pt') != row['checkpoint_sha256']:
            fail(f'B02 seed {row["seed"]} checkpoint is not the registered one')
    for split, root in (('train', a.train_refs), ('val', a.val_refs)):
        root = Path(root)
        if sha(root / 'FILES_SHA256.json') != REFERENCE_FILES_SHA256[split]:
            fail(f'{split} reference package is not the registered release')
        files = json.loads((root / 'FILES_SHA256.json').read_text())
        for name, h in files.items():
            if sha(root / name) != h:
                fail(f'{split} reference hash mismatch {name}')
    print(json.dumps({'preflight': 'OK', 'bundle_files': len(listed), **got}))


def base_config(a):
    inputs = Path(a.inputs).resolve()
    return dict(manifest=str(inputs / 'bulk500.json'), objects=str(inputs / 'objects'),
                train_references=str(Path(a.train_refs).resolve()), val_references=str(Path(a.val_refs).resolve()),
                crossfit_index=str(inputs / 'crossfit' / 'oof_index.json'), base_run=str(inputs / 'b02' / 'seed0'),
                repair_runs={str(s): str(inputs / 'b02' / f'seed{s}') for s in range(3)},
                data_seed=0, batch_size=4, threads=4, log_every=500,
                heldout_freeze=str(inputs / 'frozen_holdout60.json'), lambda_freeze=str(inputs / 'FREEZE.json'))


def write_config(folder, name, cfg):
    path = Path(folder) / f'{name}.json'
    if path.exists():
        fail(f'{path} exists')
    path.write_text(json.dumps(cfg, indent=1) + '\n')
    return path


def configs(a):
    runs = Path(a.runs).resolve()
    (runs / 'configs').mkdir(parents=True, exist_ok=False)
    base = base_config(a)
    (runs / 'base.json').write_text(json.dumps(base, indent=1) + '\n')
    soft = dict(soft_train=str(runs / 'soft_train'), soft_val=str(runs / 'soft_val'))
    for net in 'AB':
        for tag, lr in LRS.items():
            cfg = dict(base, network=net, lr=lr, seed=0, steps=20000, snapshots=[10000],
                       output=str(runs / 'stage1' / f'{net}_{tag}_seed0'), **(soft if net == 'B' else {}))
            write_config(runs / 'configs', f'stage1_{net}_{tag}_seed0', cfg)
    check = dict(base, network='A', lr=1e-3, seed=0, steps=10000, evaluate=False,
                 output=str(runs / 'stage1' / 'A_lr1e-3_seed0_only10000'))
    write_config(runs / 'configs', 'stage1_check_A_lr1e-3_only10000', check)
    # The soft precompute reads lambda, data seed and paths from a network-B config.
    write_config(runs / 'configs', 'soft', dict(base, network='B', lr=1e-3, output=str(runs / 'unused'), **soft))
    print(f'wrote configs to {runs / "configs"}')


def balanced(results, updates):
    return results['updates'][str(updates)]['val']['aggregate']['mean']['balanced_error']


def select(a):
    import torch
    runs = Path(a.runs).resolve()
    freeze = json.loads((Path(json.loads((runs / 'base.json').read_text())['lambda_freeze'])).read_text())
    comparator4 = freeze['selected']['score']
    check = runs / 'stage1' / 'A_lr1e-3_seed0_only10000'
    k = json.loads((check / 'config.json').read_text())['steps']
    snap = torch.load(runs / 'stage1' / 'A_lr1e-3_seed0' / f'updates_{k}' / 'checkpoint.pt', weights_only=False)['model']
    only = torch.load(check / f'updates_{k}' / 'checkpoint.pt', weights_only=False)['model']
    equivalent = snap.keys() == only.keys() and all(torch.equal(snap[k], only[k]) for k in snap)
    if not equivalent:
        fail(f'{k}-update snapshot differs from the separate 10,000-update run; snapshot shortcut invalid, report to B')
    table, chosen = [], {}
    for net in 'AB':
        rows = []
        for tag, lr in LRS.items():
            res = json.loads((runs / 'stage1' / f'{net}_{tag}_seed0' / 'results.json').read_text())
            for updates in sorted(map(int, res['updates'])):
                rows.append({'network': net, 'lr': lr, 'updates': updates, 'balanced_error': balanced(res, updates)})
        best = min(r['balanced_error'] for r in rows)
        tied = [r for r in rows if r['balanced_error'] <= best + TIE]
        # Registered tie rule: fewer updates, then learning rate 1e-3.
        chosen[net] = sorted(tied, key=lambda r: (r['updates'], r['lr'] != 1e-3))[0]
        table += rows
    passes = {net: chosen[net]['balanced_error'] < comparator4 for net in 'AB'}
    decision = 'continue' if any(passes.values()) else 'stop'
    out = {'comparator4_balanced_error': comparator4, 'freeze_sha256': sha(json.loads((runs / 'base.json').read_text())['lambda_freeze']),
           'stage1': table, 'selected': chosen, 'beats_comparator4': passes, 'decision': decision,
           'primary_network': 'B', 'snapshot_equivalence_bitwise': equivalent,
           'rule': 'lowest seen-val balanced error per network; ties within 1e-4 to fewer updates, then lr 1e-3; '
                   'stop if neither selected setting is below comparator 4'}
    sel = runs / 'selection.json'
    if sel.exists():
        fail(f'{sel} exists')
    sel.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('comparator4_balanced_error', 'selected', 'beats_comparator4', 'decision')}, indent=1))
    if decision == 'continue':
        base = json.loads((runs / 'base.json').read_text())
        soft = dict(soft_train=str(runs / 'soft_train'), soft_val=str(runs / 'soft_val'))
        for net in 'AB':
            c = chosen[net]
            tag = 'lr1e-3' if c['lr'] == 1e-3 else 'lr3e-4'
            for seed in (1, 2):
                cfg = dict(base, network=net, lr=c['lr'], seed=seed, steps=c['updates'], snapshots=[],
                           output=str(runs / 'stage2' / f'{net}_{tag}_{c["updates"]}_seed{seed}'),
                           **(soft if net == 'B' else {}))
                write_config(runs / 'configs', f'stage2_{net}_{tag}_{c["updates"]}_seed{seed}', cfg)
        print('stage-2 configs written: run scripts/b_edit/run_parallel.sh with configs/stage2_*.json')
    else:
        print('STOP: neither network beats comparator 4 on seen val. Do not run stage 2 or open the held-out set.')


def summary(a):
    from srepair.edit.c_metrics import aggregate_records
    runs = Path(a.runs).resolve()
    sel = json.loads((runs / 'selection.json').read_text())
    if sel['decision'] != 'continue':
        fail('stage 1 decided to stop')
    report = {}
    for net in 'AB':
        c = sel['selected'][net]
        tag = 'lr1e-3' if c['lr'] == 1e-3 else 'lr3e-4'
        folders = [runs / 'stage1' / f'{net}_{tag}_seed0' / f'updates_{c["updates"]}']
        folders += [runs / 'stage2' / f'{net}_{tag}_{c["updates"]}_seed{s}' / f'updates_{c["updates"]}' for s in (1, 2)]
        rows = [r for f in folders for r in json.loads((f / 'val_rows.json').read_text())]
        agg = aggregate_records(rows, expected_editing_seeds=(0, 1, 2))
        report[net] = {'setting': c, 'mean': agg['mean'], 'categories': agg['categories'], 'counts': agg['counts']}
    report['comparator4_balanced_error'] = sel['comparator4_balanced_error']
    out = runs / 'seen_val_summary.json'
    if out.exists():
        fail(f'{out} exists')
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({n: report[n]['mean']['balanced_error'] for n in 'AB'} | {'comparator4': report['comparator4_balanced_error']}, indent=1))


# Revision 5 registered values (docs/decisions.md, revision 5), full precision.
R5_ALPHAS = (0.5, 2.0)
R5_BETAS = (0.5, 2.0)
R5_REGRESSION_UPDATES = 1000
R5_LR = 3e-4
R5_GATE = {  # metric: (comparison, threshold)
    'balanced_error': ('<', 0.2017023749151645),            # comparator 4, C's FREEZE.json
    'target_error': ('<=', 0.15354713622200514),            # revision 4 network B, seed 0
    'far_background_displacement': ('<=', 0.1658289740698142),
    'completion_deviation': ('<=', 0.10131755882506958),
    'local_distortion': ('<=', 0.04456476838910231),
}
R5_C4 = {'target_error': 0.09313829241200633, 'completion_deviation': 0.0567080884063453,
         'local_distortion': 0.02742874385665292}       # C's comparator-4 means, d44c496
R5_TIE = 1e-4
R5_REV4_B_SEED0 = Path('stage1') / 'B_lr3e-4_seed0'


def r5_tag(alpha, beta):
    return f'a{alpha:g}_b{beta:g}'


def r5configs(a):
    runs, r5 = Path(a.runs).resolve(), Path(a.r5).resolve()
    base = json.loads((runs / 'base.json').read_text())
    soft = dict(soft_train=str(runs / 'soft_train'), soft_val=str(runs / 'soft_val'))
    (r5 / 'configs').mkdir(parents=True, exist_ok=False)
    (r5 / 'r5_base.json').write_text(json.dumps({'revision4_runs': str(runs), 'base': base}, indent=1) + '\n')
    for net in 'AB':
        common = dict(base, network=net, lr=R5_LR, seed=0, steps=R5_REGRESSION_UPDATES, snapshots=[],
                      **(soft if net == 'B' else {}))
        # Revision-4 code does not know the revision-5 fields; its config omits them.
        write_config(r5 / 'configs', f'regress_old_{net}', dict(common, output=str(r5 / 'regress' / f'old_{net}')))
        write_config(r5 / 'configs', f'regress_new_{net}', dict(common, output=str(r5 / 'regress' / f'new_{net}'),
                                                               alpha=0.0, beta=0.0, save_coordinates=False))
    for alpha in R5_ALPHAS:
        for beta in R5_BETAS:
            cfg = dict(base, network='B', lr=R5_LR, seed=0, steps=20000, snapshots=[], alpha=alpha, beta=beta,
                       save_coordinates=True, output=str(r5 / 'screen' / f'B_{r5_tag(alpha, beta)}_seed0'), **soft)
            write_config(r5 / 'configs', f'screen_B_{r5_tag(alpha, beta)}_seed0', cfg)
    print(f'wrote revision-5 configs to {r5 / "configs"}')


R5_REV4_COMMIT = '1a6454542c22208984288db32b73d6579edff4f5'
R5_VAL_OBJECTS, R5_VAL_TARGETS, R5_VAL_ROWS = 55, 459, 22032
R5_POINTS, R5_DRAGS = 2048, 16
R5_SCREEN_UPDATES = 20000
R5_NEW_ONLY_FIELDS = ('alpha', 'beta', 'save_coordinates')
R5_FORMAL = dict(train_limit=0, val_limit=0, data_seed=0, snapshots=[], lr=R5_LR)


def r5_row_key(r):
    return (r['object_id'], r['target_id'], r['repair_seed'], r['drag_index'])


def r5_population(rev4_runs):
    """The accepted seen-val population, source plan and code hashes of revision 4 network B seed 0."""
    rev4 = Path(rev4_runs) / R5_REV4_B_SEED0
    rows = json.loads((rev4 / 'updates_20000' / 'val_rows.json').read_text())
    keys = {r5_row_key(r) for r in rows}
    targets = {}
    for oid, t, _, _ in keys:
        targets.setdefault(oid, set()).add(t)
    results = json.loads((rev4 / 'results.json').read_text())
    return {'keys': keys, 'targets': {o: sorted(t) for o, t in sorted(targets.items())},
            'plan': results['plan'], 'code': results['audit']['code_sha256'],
            'metrics': sorted(rows[0]['metrics'])}


def r5_coverage_problems(rows, pop, label, editing_seed=0):
    """Every seen-val condition exactly once, with the registered metric names and finite values."""
    keys = [r5_row_key(r) for r in rows]
    problems = []
    if len(rows) != R5_VAL_ROWS or len(set(keys)) != len(keys):
        problems.append(f'{label}: {len(rows)} rows, {len(set(keys))} unique; expected {R5_VAL_ROWS} unique')
    if set(keys) != pop['keys']:
        problems.append(f'{label}: row keys differ from the archived revision-4 seen-val population')
    if len({k[0] for k in keys}) != R5_VAL_OBJECTS or len({k[:2] for k in keys}) != R5_VAL_TARGETS:
        problems.append(f'{label}: {len({k[0] for k in keys})} objects and {len({k[:2] for k in keys})} targets; '
                        f'expected {R5_VAL_OBJECTS} and {R5_VAL_TARGETS}')
    if ({k[2] for k in keys} != {0, 1, 2} or {k[3] for k in keys} != set(range(R5_DRAGS))
            or {r.get('editing_seed') for r in rows} != {editing_seed}):
        problems.append(f'{label}: repair seeds, drags or editing seed differ from 0-2, 0-15 and {editing_seed}')
    import math
    if any(sorted(r['metrics']) != pop['metrics'] or not all(isinstance(v, (int, float)) and math.isfinite(v)
                                                              for v in r['metrics'].values()) for r in rows):
        problems.append(f'{label}: metric names differ from revision 4 or a value is not finite')
    return problems


def r5_tensor_identity(a, b):
    """(decoded numeric equality, byte identity): keys, dtypes, shapes and raw tensor bytes."""
    import torch
    if a.keys() != b.keys():
        return False, False
    numeric = all(a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a)
    exact = all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                and a[k].detach().cpu().contiguous().numpy().tobytes() == b[k].detach().cpu().contiguous().numpy().tobytes()
                for k in a)
    return numeric, exact


def r5_coordinate_problems(folder, rows, label, editing_seed):
    """Raw and clamped float64 coordinates for every saved condition, in evaluation order."""
    import numpy as np
    problems, order = [], {}
    for r in rows:
        order.setdefault(r['object_id'], set()).add((r['target_id'], r['repair_seed']))
    coords = folder / 'coordinates'
    if not coords.is_dir():
        return [f'{label}: coordinates folder missing']
    names = {f.name for f in coords.iterdir()}
    if names != {f'{oid}.npz' for oid in order}:
        problems.append(f'{label}: coordinate files differ from the evaluated objects')
    for oid in sorted(order):
        f = coords / f'{oid}.npz'
        if not f.is_file():
            continue
        pairs = sorted(order[oid])
        with np.load(f, allow_pickle=False) as z:
            if set(z.files) != {'raw_positions', 'clamped_positions', 'target_ids', 'repair_seeds', 'editing_seed',
                                'drag_indices'}:
                problems.append(f'{label}: {oid} coordinate arrays incomplete')
                continue
            shape = (len(pairs), R5_DRAGS, R5_POINTS, 3)
            for key in ('raw_positions', 'clamped_positions'):
                v = z[key]
                if v.dtype != np.float64 or v.shape != shape or not np.isfinite(v).all():
                    problems.append(f'{label}: {oid} {key} is not finite float64 of shape {shape}')
            if (list(zip(z['target_ids'].tolist(), z['repair_seeds'].tolist())) != pairs
                    or int(z['editing_seed']) != editing_seed or z['drag_indices'].tolist() != list(range(R5_DRAGS))):
                problems.append(f'{label}: {oid} coordinate metadata differ from the evaluated conditions')
    return problems


def r5_artifact_problems(folder, expected, updates, pop, label, commit, code, coordinates=False):
    """Formal checks on one completed training run; returns (problems, rows, checkpoint)."""
    import torch
    folder = Path(folder)
    problems, rows, state = [], None, None
    try:
        cfg = json.loads((folder / 'config.json').read_text())
        res = json.loads((folder / 'results.json').read_text())
    except (OSError, ValueError):
        return [f'{label}: config.json or results.json missing or unreadable'], None, None
    for k, v in expected.items():
        if cfg.get(k) != v:
            problems.append(f'{label}: config {k}={cfg.get(k)!r}, expected {v!r}')
    if res.get('smoke') is not False:
        problems.append(f'{label}: smoke run')
    if set(res.get('updates', {})) != {str(updates)}:
        problems.append(f'{label}: scored updates {sorted(res.get("updates", {}))}, expected only {updates}')
    trace = res.get('trace') or []
    steps = [t.get('step') for t in trace]
    if not steps or steps[-1] != updates or steps != sorted(set(steps)):
        problems.append(f'{label}: training trace ends at {steps[-1] if steps else None}, expected {updates}')
    audit = res.get('audit', {})
    if not str(audit.get('commit', '')).startswith(commit):
        problems.append(f'{label}: commit {audit.get("commit")}, expected {commit}')
    if audit.get('working_tree_dirty') is not False:
        problems.append(f'{label}: working tree was dirty or unknown')
    if audit.get('test_or_heldout_read') is not False:
        problems.append(f'{label}: held-out or test read not ruled out')
    if audit.get('code_sha256') != code:
        problems.append(f'{label}: code hashes differ from the registered source')
    if res.get('plan') != pop['plan']:
        problems.append(f'{label}: source plan differs from the revision-4 plan')
    ck = folder / f'updates_{updates}' / 'checkpoint.pt'
    rows_file = folder / f'updates_{updates}' / 'val_rows.json'
    if not ck.is_file() or not rows_file.is_file():
        return problems + [f'{label}: {updates}-update checkpoint or val_rows.json missing'], None, None
    entry = res.get('updates', {}).get(str(updates), {})
    if entry.get('checkpoint_sha256') != sha(ck) or entry.get('val_rows_sha256') != sha(rows_file):
        problems.append(f'{label}: results.json hashes differ from the checkpoint or val_rows.json files')
    state = torch.load(ck, map_location='cpu', weights_only=True)
    if state.get('updates') != updates or state.get('config') != cfg:
        problems.append(f'{label}: checkpoint records {state.get("updates")} updates or a config differing from config.json')
    if state.get('plan_sha256') != pop['plan']['plan_sha256']:
        problems.append(f'{label}: checkpoint source plan differs from revision 4')
    rows = json.loads(rows_file.read_text())
    problems += r5_coverage_problems(rows, pop, label, editing_seed=cfg.get('seed'))
    if coordinates:
        problems += r5_coordinate_problems(folder / f'updates_{updates}', rows, label, cfg.get('seed'))
    return problems, rows, state


def r5_current_source(repo):
    """Commit, clean flag and B code hashes of the checkout running this command."""
    sys.path.insert(0, str(repo / 'src'))
    from srepair.edit.b_train import code_hashes
    import subprocess
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=repo).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True, cwd=repo).strip())
    except (OSError, subprocess.SubprocessError):
        head, dirty = 'unknown', True
    return head, dirty, code_hashes()


def r5_regression_report(r5, new_commit, source=None):
    """Formal zero-weight regression. source=(commit, dirty, code) of the revision-5 checkout; None reads it."""
    r5 = Path(r5)
    if len(new_commit) < 7:
        return {'passed': False, 'problems': ['--new-commit must give at least 7 hex characters']}
    head, dirty, new_code = source or r5_current_source(Path(__file__).resolve().parents[2])
    problems = []
    if not head.startswith(new_commit) or dirty:
        problems.append(f'checkout running r5regress is {head} (dirty={dirty}), not the clean announced commit {new_commit}')
    pop = r5_population(json.loads((r5 / 'r5_base.json').read_text())['revision4_runs'])
    report = {}
    for net in 'AB':
        old, new = r5 / 'regress' / f'old_{net}', r5 / 'regress' / f'new_{net}'
        expected = dict(R5_FORMAL, network=net, seed=0, steps=R5_REGRESSION_UPDATES)
        po, rows_o, so = r5_artifact_problems(old, expected, R5_REGRESSION_UPDATES, pop, f'{net}/old',
                                              R5_REV4_COMMIT, pop['code'])
        pn, rows_n, sn = r5_artifact_problems(new, dict(expected, alpha=0.0, beta=0.0), R5_REGRESSION_UPDATES, pop,
                                              f'{net}/new', new_commit, new_code)
        problems += po + pn
        try:
            oc, nc = (json.loads((f / 'config.json').read_text()) for f in (old, new))
            ro, rn = (json.loads((f / 'results.json').read_text()) for f in (old, new))
        except (OSError, ValueError):
            continue
        if any(k in oc for k in R5_NEW_ONLY_FIELDS):
            problems.append(f'{net}/old: config has revision-5 fields; it was not run with revision-4 code')
        rest = lambda c: {k: v for k, v in c.items() if k not in (*R5_NEW_ONLY_FIELDS, 'output')}
        if rest(oc) != rest(nc):
            problems.append(f'{net}: configs differ beyond output and the revision-5 fields')
        entry = {'old_commit': ro.get('audit', {}).get('commit'), 'new_commit': rn.get('audit', {}).get('commit')}
        if so is not None and sn is not None:
            numeric, exact = r5_tensor_identity(so['model'], sn['model'])
            entry.update(state_dict_numeric_equal=numeric, state_dict_byte_identical=exact)
            if not exact:
                problems.append(f'{net}: checkpoint state dictionaries are not byte identical (keys, dtypes, shapes, bytes)')
        trace = [(t['step'], t['loss']) for t in ro.get('trace', [])] == [(t['step'], t['loss']) for t in rn.get('trace', [])]
        entry['trace_numeric_equal'] = trace
        if not trace:
            problems.append(f'{net}: training traces (step, loss) differ')
        if rows_o is not None and rows_n is not None:
            k = R5_REGRESSION_UPDATES
            same_bytes = sha(old / f'updates_{k}' / 'val_rows.json') == sha(new / f'updates_{k}' / 'val_rows.json')
            entry.update(val_rows_numeric_equal=rows_o == rows_n, val_rows_file_byte_identical=same_bytes,
                         val_rows=len(rows_n), val_objects=len({r['object_id'] for r in rows_n}),
                         val_targets=len({(r['object_id'], r['target_id']) for r in rows_n}))
            if not same_bytes:
                problems.append(f'{net}: val_rows.json files are not byte identical')
        report[net] = entry
    report.update(problems=problems, passed=not problems, new_commit_full=head, new_code_sha256=new_code,
                  checked='completed updates, checkpoint metadata, trace end, native file hashes, commits, code '
                          'hashes, source plan, configs, full coverage, tensor dtype/shape/bytes, val_rows bytes')
    return report


def r5regress(a):
    if not a.new_commit:
        fail('r5regress needs --new-commit (the announced revision-5 commit)')
    r5 = Path(a.r5).resolve()
    out = r5 / 'regression.json'
    if out.exists():
        fail(f'{out} exists')
    report = r5_regression_report(r5, a.new_commit)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))
    if not report['passed']:
        fail('zero-weight regression did not pass; do not run the screening configs, report to B')


def r5_validated_run(folder, generated, pop, label, reg):
    """Full formal validation of one revision-5 run, then re-aggregation of its rows; returns (problems, means)."""
    from srepair.edit.c_metrics import aggregate_records
    expected = dict(generated, **R5_FORMAL, network='B', steps=R5_SCREEN_UPDATES, save_coordinates=True)
    problems, rows, _ = r5_artifact_problems(folder, expected, R5_SCREEN_UPDATES, pop, label,
                                             reg['new_commit_full'], reg['new_code_sha256'], coordinates=True)
    if problems or rows is None:
        return problems, None
    try:
        agg = aggregate_records(rows, expected_repair_seeds=(0, 1, 2), expected_editing_seeds=(generated['seed'],),
                                expected_targets=pop['targets'])
    except ValueError as e:
        return [f'{label}: rows do not aggregate over the accepted population: {e}'], None
    res = json.loads((Path(folder) / 'results.json').read_text())
    if agg['mean'] != res['updates'][str(R5_SCREEN_UPDATES)]['val']['aggregate']['mean']:
        problems.append(f'{label}: saved means differ from the re-aggregated rows')
    return problems, agg['mean']


def r5select(a):
    runs, r5 = Path(a.runs).resolve(), Path(a.r5).resolve()
    reg = json.loads((r5 / 'regression.json').read_text())
    if not reg.get('passed'):
        fail('zero-weight regression did not pass')
    freeze = json.loads(Path(json.loads((runs / 'base.json').read_text())['lambda_freeze']).read_text())
    if freeze['selected']['score'] != R5_GATE['balanced_error'][1]:
        fail('comparator-4 score differs from the registered gate')
    rev4 = json.loads((runs / R5_REV4_B_SEED0 / 'results.json').read_text())['updates']['20000']['val']['aggregate']['mean']
    for m, (_, v) in R5_GATE.items():
        if m != 'balanced_error' and rev4[m] != v:
            fail(f'registered gate for {m} differs from the archived revision-4 value')
    pop = r5_population(runs)
    sel = r5 / 'r5_selection.json'
    if sel.exists():
        fail(f'{sel} exists')
    table, problems = [], []
    for alpha in R5_ALPHAS:
        for beta in R5_BETAS:
            name = f'B_{r5_tag(alpha, beta)}_seed0'
            gen_file = r5 / 'configs' / f'screen_{name}.json'
            if not gen_file.is_file():
                problems.append(f'{name}: generated screening config missing')
                continue
            generated = json.loads(gen_file.read_text())
            if (generated.get('alpha'), generated.get('beta'), generated.get('seed')) != (alpha, beta, 0):
                problems.append(f'{name}: generated config does not register alpha={alpha}, beta={beta}, seed 0')
            p, mean = r5_validated_run(r5 / 'screen' / name, generated, pop, name, reg)
            problems += p
            if mean is None:
                continue
            gate = {m: (mean[m] < v if op == '<' else mean[m] <= v) for m, (op, v) in R5_GATE.items()}
            score = sum(mean[m] - c for m, c in R5_C4.items())
            table.append({'alpha': alpha, 'beta': beta, 'eligible': all(gate.values()), 'gate': gate, 'score': score,
                          'means': {m: mean[m] for m in (*R5_GATE, 'completion', 'background_error', 'control_error',
                                                         'raw_control_error')}})
    base = {'revision': 5, 'gate': {m: list(v) for m, v in R5_GATE.items()}, 'comparator4_guards': R5_C4,
            'regression_sha256': sha(r5 / 'regression.json'),
            'rule': 'eligible: balanced error below comparator 4 and all four guards at or below revision 4 network B '
                    'seed 0; score: sum of target error, completion deviation and local distortion minus comparator 4; '
                    'ties within 1e-4 to smaller alpha, then smaller beta; stop if none eligible; any incomplete '
                    'candidate makes the screening batch incomplete'}
    if problems:
        sel.write_text(json.dumps(dict(base, decision='incomplete', problems=problems, screen=table, selected=None),
                                  indent=1) + '\n')
        print(json.dumps(problems, indent=1))
        fail('screening batch incomplete; no selection is made and no confirmation config is written. Report to B.')
    eligible = [r for r in table if r['eligible']]
    chosen = None
    if eligible:
        best = min(r['score'] for r in eligible)
        tied = [r for r in eligible if r['score'] <= best + R5_TIE]
        chosen = sorted(tied, key=lambda r: (r['alpha'], r['beta']))[0]
    decision = 'continue' if chosen else 'stop'
    out = dict(base, screen=table, decision=decision, problems=[], means_source='re-aggregated from val_rows.json',
               selected=None if chosen is None else {'alpha': chosen['alpha'], 'beta': chosen['beta']})
    sel.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('selected', 'decision')} |
                     {'screen': [{k: r[k] for k in ('alpha', 'beta', 'eligible', 'score')} for r in table]}, indent=1))
    if chosen is None:
        print('STOP: no revision-5 setting passes the screen. Do not run seeds 1 and 2; revision 5 ends here.')
        return
    r5base = json.loads((r5 / 'r5_base.json').read_text())['base']
    soft = dict(soft_train=str(runs / 'soft_train'), soft_val=str(runs / 'soft_val'))
    tag = r5_tag(chosen['alpha'], chosen['beta'])
    for seed in (1, 2):
        cfg = dict(r5base, network='B', lr=R5_LR, seed=seed, steps=R5_SCREEN_UPDATES, snapshots=[], alpha=chosen['alpha'],
                   beta=chosen['beta'], save_coordinates=True, output=str(r5 / 'confirm' / f'B_{tag}_seed{seed}'), **soft)
        write_config(r5 / 'configs', f'confirm_B_{tag}_seed{seed}', cfg)
    print('confirmation configs written: run scripts/b_edit/run_parallel.sh with configs/confirm_*.json')


def r5summary(a):
    from srepair.edit.c_metrics import aggregate_records
    runs, r5 = Path(a.runs).resolve(), Path(a.r5).resolve()
    sel = json.loads((r5 / 'r5_selection.json').read_text())
    if sel['decision'] != 'continue':
        fail('revision-5 screen did not continue')
    reg = json.loads((r5 / 'regression.json').read_text())
    pop = r5_population(runs)
    tag = r5_tag(sel['selected']['alpha'], sel['selected']['beta'])
    runs_ = [(r5 / 'screen' / f'B_{tag}_seed0', r5 / 'configs' / f'screen_B_{tag}_seed0.json')]
    runs_ += [(r5 / 'confirm' / f'B_{tag}_seed{s}', r5 / 'configs' / f'confirm_B_{tag}_seed{s}.json') for s in (1, 2)]
    problems, rows = [], []
    for folder, generated in runs_:
        g = json.loads(generated.read_text())
        p, _ = r5_validated_run(folder, g, pop, folder.name, reg)
        problems += p
        if not p:
            rows += json.loads((folder / f'updates_{R5_SCREEN_UPDATES}' / 'val_rows.json').read_text())
    out = r5 / 'r5_seen_val_summary.json'
    if out.exists():
        fail(f'{out} exists')
    if problems:
        out.write_text(json.dumps({'complete': False, 'problems': problems}, indent=1) + '\n')
        fail('confirmation batch incomplete; see r5_seen_val_summary.json')
    agg = aggregate_records(rows, expected_repair_seeds=(0, 1, 2), expected_editing_seeds=(0, 1, 2),
                            expected_targets=pop['targets'])
    report = {'complete': True, 'setting': sel['selected'], 'mean': agg['mean'], 'categories': agg['categories'],
              'counts': agg['counts'],
              'note': "means only; the registered confirmation (paired bootstrap against comparator 4) is C's"}
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({'setting': sel['selected'], 'balanced_error': agg['mean']['balanced_error']}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['preflight', 'configs', 'select', 'summary',
                                       'r5configs', 'r5regress', 'r5select', 'r5summary'])
    p.add_argument('--inputs')
    p.add_argument('--train-refs')
    p.add_argument('--val-refs')
    p.add_argument('--runs')
    p.add_argument('--r5', help='revision-5 runs directory')
    p.add_argument('--new-commit', help='r5regress: the announced revision-5 commit (at least 7 hex characters)')
    a = p.parse_args()
    {'preflight': preflight, 'configs': configs, 'select': select, 'summary': summary, 'r5configs': r5configs,
     'r5regress': r5regress, 'r5select': r5select, 'r5summary': r5summary}[a.command](a)


if __name__ == '__main__':
    main()
