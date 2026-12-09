#!/usr/bin/env python3
"""Read-only Git/model-source audit for the fixed 18 E6 + 18 B runs.

Uses only Python's standard library and read-only Git commands. Does not import
model code, load checkpoints, run inference, access the network, or alter Git.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess


MODEL = 'src/srepair/model'
COMMITS = {
    'b_reference': '79dfa29c3fe0a70264bc7b2e05655af07e53d8be',
    'b_latest_correction': '33981dc23966c8699da837ffc5f9f03278e7fb1e',
    'original_c_implementation': '1dd6aba3f54706c608a24605620b1c34a9d8373f',
    'published_c_results': 'b2f7469bee2eee445718aaabee142d9ace6f4a62',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def git(repo, *args, allowed=(0,)):
    proc = subprocess.run(['git', '--no-optional-locks', '-C', str(repo), *args],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    require(proc.returncode in allowed, 'Read-only Git command failed: ' + ' '.join(args)
            + ': ' + proc.stderr.decode(errors='replace').strip())
    return proc


def commit_files(repo, commit):
    """File-content SHA-256, separately recording Git modes/blob identifiers."""
    entries = {}
    for record in git(repo, 'ls-tree', '-rz', '--full-tree', commit, '--', MODEL).stdout.split(b'\0'):
        if not record:
            continue
        metadata, name = record.split(b'\t', 1)
        mode, kind, oid = metadata.decode().split()
        name = name.decode()
        require(name.startswith(MODEL + '/') and kind == 'blob' and mode in ('100644', '100755'),
                'Unexpected model-tree entry: ' + name)
        entries[name] = {'sha256': sha_bytes(git(repo, 'show', commit + ':' + name).stdout),
                         'git_mode': mode, 'git_blob': oid}
    return entries


def same_mapping(expected, actual, label):
    missing = sorted(set(expected) - set(actual)); extra = sorted(set(actual) - set(expected))
    changed = sorted(k for k in set(expected) & set(actual) if expected[k] != actual[k])
    require(not (missing or extra or changed),
            f'{label}: missing={missing}; added={extra}; modified={changed}')


def audit_worktree(repo, expected):
    directory = repo / MODEL
    actual, caches = {}, {}
    module_names = {Path(p).stem for p in expected if p.endswith('.py')}
    for path in directory.rglob('*'):
        require(not path.is_symlink(), 'Symlink in model directory: ' + str(path))
        if path.is_file():
            name = path.relative_to(repo).as_posix()
            match = re.fullmatch(r'(.+)\.cpython-\d{2,3}(?:\.opt-\d+)?\.pyc', path.name)
            if path.parent == directory/'__pycache__' and match and match[1] in module_names:
                caches[name] = sha(path)
                continue
            actual[name] = sha(path)
            if name in expected:
                require(bool(path.stat().st_mode & 0o111) == (expected[name]['git_mode'] == '100755'),
                        'Model working-tree executable mode changed: ' + name)
    same_mapping({p: v['sha256'] for p, v in expected.items()}, actual, 'Model working-tree bytes')
    indexed = {}
    for record in git(repo, 'ls-files', '--stage', '-z', '--', MODEL).stdout.split(b'\0'):
        if record:
            metadata, name = record.split(b'\t', 1)
            mode, oid, stage = metadata.decode().split()
            require(stage == '0', 'Unmerged model index entry')
            indexed[name.decode()] = (mode, oid)
    same_mapping({p: (v['git_mode'], v['git_blob']) for p, v in expected.items()}, indexed, 'Model Git index')
    return {'files': len(actual), 'all_bytes_match': True, 'index_matches': True,
            'added_files': [], 'deleted_files': [], 'modified_files': [],
            'scope': 'All tracked model source/documentation files, plus any non-cache additions',
            'runtime_bytecode_cache': caches, 'runtime_bytecode_cache_count': len(caches),
            'physical_file_count': len(actual) + len(caches), 'other_untracked_files_exempted': False}


def audit_runs(comparison, expected_python):
    require(comparison.get('status') == 'complete_development_comparison'
            and comparison.get('e6_completed_full_runs') == comparison.get('b_reference_runs') == 18
            and comparison.get('test_evaluated') is False, 'Complete development comparison required')
    expected_ids = {(p, b, a, s) for p in ('text', 'click') for b in ('small', 'pointnet2')
                    for a in ('b_dino', 'a_no_dino', 'sim') for s in range(3)}
    rows = comparison.get('runs', [])
    ids = [(r['protocol'], r['backbone'], r['arm'], r['seed']) for r in rows]
    require(len(ids) == 36 and set(ids) == expected_ids, 'Missing or duplicate 36-run coverage')
    require(len({Path(r['folder']).resolve() for r in rows}) == 36, 'Run folders must be distinct')
    evidence = []
    for row in sorted(rows, key=lambda r: (r['backbone'], r['protocol'], r['arm'], r['seed'])):
        run_id = '{protocol}__{arm}__{backbone}__seed{seed}'.format(**row)
        path = Path(row['folder']) / 'audit.json'
        data = path.read_bytes(); digest = sha_bytes(data); audit = json.loads(data)
        require(digest == row['file_sha256']['audit.json'], 'Audit changed since comparison: ' + run_id)
        config_path = path.parent / 'config.json'
        config_data = config_path.read_bytes(); config = json.loads(config_data)
        require(sha_bytes(config_data) == row['file_sha256']['config.json'], 'Config changed since comparison: ' + run_id)
        expected_config = {k: row[k] for k in ('protocol', 'backbone', 'seed')}
        expected_config.update(source='sim' if row['arm'] == 'sim' else 'real',
                               dino='pca64' if row['arm'] == 'b_dino' else 'none', steps=4000)
        require(all(config.get(k) == v for k, v in expected_config.items()), 'Run label/config mismatch: ' + run_id)
        require(audit.get('updates') == row.get('updates') == 4000
                and audit.get('test_arrays_read') is False, 'Wrong update or data scope: ' + run_id)
        same_mapping(expected_python, audit.get('model_code_sha256', {}), 'Run source ' + run_id)
        evidence.append({'run_id': run_id, 'backbone': row['backbone'], 'audit_path': str(path.resolve()),
                         'audit_sha256': digest, 'config_sha256': sha_bytes(config_data), 'recorded_git_commit': audit.get('commit'),
                         'matched_python_files': len(expected_python), 'all_recorded_hashes_match': True})
    return evidence


def audit(publication, comparison_path):
    publication, comparison_path = Path(publication).resolve(), Path(comparison_path).resolve()
    head = git(publication, 'rev-parse', 'HEAD').stdout.decode().strip()
    ancestry = {}
    for role, commit in COMMITS.items():
        resolved = git(publication, 'rev-parse', '--verify', commit + '^{commit}').stdout.decode().strip()
        require(resolved == commit, 'Exact commit did not resolve: ' + role)
        reachable = git(publication, 'merge-base', '--is-ancestor', commit, head, allowed=(0, 1)).returncode == 0
        require(reachable, 'Required original commit is not reachable from integration HEAD: ' + role)
        ancestry[role] = {'commit': commit, 'reachable_from_integration_head': True}
    baseline = commit_files(publication, COMMITS['b_reference'])
    python = {Path(p).name: v['sha256'] for p, v in baseline.items() if p.endswith('.py')}
    require(len(baseline) == 21 and len(python) == 19
            and all(Path(p).parent.as_posix() == MODEL for p in baseline), 'Unexpected B model directory shape')
    non_python = sorted(p for p in baseline if not p.endswith('.py'))
    require(non_python == [MODEL+'/README.md', MODEL+'/example_config.json'], 'Unexpected non-Python model files')
    for label, commit in [('Integration HEAD', head), ('B correction 33981dc', COMMITS['b_latest_correction'])]:
        same_mapping(baseline, commit_files(publication, commit), label + ' complete model tree')
    worktree = audit_worktree(publication, baseline)
    data = comparison_path.read_bytes(); runs = audit_runs(json.loads(data), python)
    require(head == git(publication, 'rev-parse', 'HEAD').stdout.decode().strip(), 'Integration HEAD changed during audit')
    return {'status': 'complete_source_audit', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'publication_repository': str(publication), 'integration_head': head, 'commit_ancestry': ancestry,
            'comparison': {'path': str(comparison_path), 'sha256': sha_bytes(data)},
            'audit_script_sha256': sha(__file__), 'model_directory': MODEL,
            'counts': {'tracked_files': 21, 'audited_python_files_per_run': 19, 'non_python_files': 2,
                       'pointnet2_runs': 18, 'b_small_runs': 18, 'total_runs': 36, 'recorded_hash_comparisons': 684},
            'count_explanation': 'Run audits record model-directory top-level *.py only (19). '
                                 'The complete tracked directory has those 19 files plus README.md and example_config.json (21).',
            'pointnet2_sha256': python['pointnet2.py'], 'reference_files': baseline,
            'integration_tree_matches_reference': True, 'latest_b_tree_matches_reference': True,
            'working_tree': worktree, 'runs': runs,
            'limits': ['Per-run values are saved audit declarations, checked against immutable Git file bytes; '
                       'this check alone does not attest the historical process that executed them.',
                       'The two non-Python files are checked in Git/index/current working tree, not retrospectively in run audit dictionaries.',
                       'No model code was imported, checkpoints loaded, inference/training performed, test arrays opened or network accessed.'],
            'git_write_operations': False, 'model_files_modified': False}


def markdown(result):
    lines = ['# C/E6 model-source audit', '', '**PASS: all 36 run source records match B’s fixed model code.**', '',
             '- 18 PointNet++ runs and 18 B small-network references, each with 4,000 updates.',
             '- 19 Python files per run × 36 runs = 684 exact SHA-256 comparisons.',
             '- The whole model directory contains 21 tracked files: the same 19 Python files, plus `README.md` and `example_config.json`.',
             '- B correction 33981dc, integration HEAD and the current Git index match the reference; all 21 working-tree source/documentation files have identical bytes and executable modes, with no source additions or deletions.',
             '- Runtime Python bytecode caches are separate from those 21 files: ' + str(result['working_tree']['runtime_bytecode_cache_count']) + ' were observed and are explicitly listed/hashed in JSON. They were not loaded or deleted; other untracked additions are rejected.', '',
             'Reference commit: `' + COMMITS['b_reference'] + '`.', '',
             'Integration HEAD at audit time: `' + result['integration_head'] + '`.', '',
             '`pointnet2.py` SHA-256: `' + result['pointnet2_sha256'] + '`.', '',
             '## Original history preserved', '', '| Role | Exact commit | Ancestor of integration HEAD |', '|---|---|---|']
    lines += ['| ' + role + ' | `' + item['commit'] + '` | Yes |' for role, item in result['commit_ancestry'].items()]
    lines += ['', 'These checks preserve the original implementation commit identity, rather than relying only on equivalent file contents.', '',
              '## Scope', ''] + ['- ' + x for x in result['limits']]
    lines += ['', 'The JSON includes every run ID and audit-file hash, all 21 reference file hashes, exact commit identities and the comparison/script hashes.', '',
              '## Reproduction', '', 'Run from the original working repository; use a new output directory:', '', '```bash',
              'python3 scripts/audit_c_e6_model_source.py \\',
              '  --publication /path/to/selection-repair-publication-20261125 \\',
              '  --comparison outputs/c_e6_review_20261125/comparison.json \\',
              '  --output outputs/c_source_audit_recheck', '```', '',
              'The comparison contains absolute paths to existing run artifacts. They must be available when repeating this audit. No Git write command or network access is used.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('publication', 'comparison', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args(argv)
    require(not args.output.exists(), 'Refusing to overwrite an existing audit directory')
    result = audit(args.publication, args.comparison)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'source_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (args.output / 'README.md').write_text(markdown(result))
    print(json.dumps({'status': result['status'], 'runs': 36, 'python_files': 19, 'tracked_files': 21,
                      'output': str(args.output.resolve())}))


if __name__ == '__main__':
    main()
