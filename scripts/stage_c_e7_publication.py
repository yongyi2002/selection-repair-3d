#!/usr/bin/env python3
"""Prepare audited supplementary AWS E7 release assets locally; never publish.

Original runtime archive and formal ZIPs remain byte-for-byte unchanged after
strict path/text scans. Cloud and execution receipts use public field allowlists.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_c_e7_results import SECRET, json_bytes, load, require, sha

REPO = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = 'ee1638756dc7bae136bf6bd6da8747ca31848389'
EXTRA_SECRET = re.compile(r'(?i)(authorization\s*:\s*(?:bearer|basic)\s+|'
                          r'"(?:access_token|refresh_token|id_token|password|secret_key|token)"\s*:|'
                          r'[?&](?:access_token|refresh_token|token)=)')
PRIVATE_NAMES = {'.aws', '.env', 'credentials', 'credential', 'id_rsa', 'id_ed25519',
                 'lease.json', 'lease.log', 'private_lease.json', 'control.json',
                 'user_data', 'user-data', 'userdata', 'cloud_state.json', 'controller_state.json'}
TEXT_SUFFIXES = {'.json', '.jsonl', '.log', '.txt', '.md', '.csv', '.sh'}


def scan_bytes(name, data):
    path = Path(name)
    require(not path.is_absolute() and '..' not in path.parts and '\\' not in name,
            'Unsafe archive member path')
    require(not any(part.lower() in PRIVATE_NAMES or part.lower().endswith(('.pem', '.key'))
                    for part in path.parts), 'Private archive member refused: ' + name)
    if path.suffix in TEXT_SUFFIXES:
        text = data.decode('utf-8', errors='strict')
        require(SECRET.search(text) is None and EXTRA_SECRET.search(text) is None,
                'Potential credential/signed URL found in ' + name + '; raw publication refused')


def scan_archive(path, kind):
    entries, text_count = {}, 0
    if kind == 'tar':
        with tarfile.open(path, 'r:gz') as arc:
            members = arc.getmembers()
            require(len({m.name for m in members}) == len(members), 'Duplicate TAR member')
            for member in members:
                require(member.isfile() or member.isdir(), 'Archive link/device refused')
                scan_bytes(member.name, b'')
                if member.isdir():
                    require(member.name == 'outputs' or member.name.startswith('outputs/c_e7_aws'), 'Unexpected raw directory')
                    continue
                require(member.name in {'runtime/terminal.json', 'runtime/runner.log', 'runtime/hardware.json', 'runtime/progress.json'}
                        or member.name.startswith('outputs/c_e7_aws/'), 'Unexpected raw file root')
                require(Path(member.name).suffix in TEXT_SUFFIXES | {'.npy', '.npz', '.pt'}, 'Unexpected raw file type')
                data = arc.extractfile(member).read()
                scan_bytes(member.name, data)
                text_count += Path(member.name).suffix in TEXT_SUFFIXES
                entries[member.name] = {'bytes': len(data)}
    else:
        with zipfile.ZipFile(path) as arc:
            require(arc.testzip() is None and len(arc.namelist()) == len(set(arc.namelist())), 'Invalid ZIP')
            for member in arc.infolist():
                require(not member.is_dir(), 'Unexpected explicit ZIP directory')
                data = arc.read(member)
                scan_bytes(member.filename, data)
                text_count += Path(member.filename).suffix in TEXT_SUFFIXES
                entries[member.filename] = {'bytes': len(data)}
    return {'sha256': sha(path), 'bytes': path.stat().st_size, 'regular_files_scanned': len(entries),
            'text_files_scanned': text_count, 'unsafe_members': 0, 'credential_or_presigned_url_matches': 0,
            'content_rewritten': False, 'member_names': sorted(entries)}


def public_execution(path):
    value = load(path)
    fields = ('schema', 'created_utc', 'scope', 'original_archive_sha256', 'summary_sha256',
              'frozen_snapshot_commit', 'frozen_source_sha256', 'frozen_source_files_rehashed_after_audit',
              'original_run_artifacts_rehashed_after_audit', 'auditor_modified', 'failed_attempts',
              'registered_full_runs', 'actual_checkpoint_replays', 'actual_probability_arrays_compared',
              'byte_equal_arrays', 'allclose_arrays_atol_1e_6_rtol_1e_5', 'maximum_absolute_probability_error',
              'frozen_threshold_mask_changes', 'fixed_0_5_mask_changes', 'maximum_absolute_target_metric_delta',
              'test_arrays_read', 'training_repeated', 'threshold_refitted_during_replay', 'pca_refitted',
              'final_cloud_receipt_sha256', 'interpretation')
    result = {k: value[k] for k in fields}
    result['outputs_sha256'] = {k: value['outputs_sha256'][k] for k in
                               ('summary.json', 'paired.csv', 'curve.csv', 'REPORT.md', 'records.json', 'preflight.json', 'per_run.csv')}
    result.update(public_allowlist_applied=True, original_execution_receipt_sha256=sha(path))
    require(result['registered_full_runs'] == result['actual_checkpoint_replays'] == 9
            and result['actual_probability_arrays_compared'] == 495
            and result['test_arrays_read'] is False and result['training_repeated'] is False
            and result['frozen_threshold_mask_changes'] == result['maximum_absolute_target_metric_delta'] == 0,
            'Independent execution receipt incomplete')
    return result


def public_cloud(path):
    value = load(path)
    require(value.get('project') == 'SelectionRepairC-E7'
            and value['ec2']['state'] == value['recovery_instance_state'] == 'stopped'
            and value['live']['job']['phase'] == 'finished'
            and value['live']['job']['exit_code'] == 0 and value['live']['job']['results_uploaded'] is True,
            'Need final stopped/finished E7 receipt')
    result = {k: value[k] for k in ('project', 'job_id', 'instance_id', 'budget_usd', 'deadline',
                                   'checked_utc', 'recovery_checked_utc', 'recovery_instance_state')}
    result['ec2'] = {k: value['ec2'][k] for k in ('state', 'launch_utc', 'instance_type', 'image_id')}
    result['job'] = {k: value['live']['job'][k] for k in ('phase', 'exit_code', 'results_uploaded', 'utc_epoch')}
    result['plan'] = {k: value['plan'][k] for k in ('region', 'compute', 'instance_type', 'ami',
        'root_volume_gb', 'hourly_compute_usd', 'gp3_gb_month_usd', 'storage_reserve_hours',
        'other_cost_allowance_usd', 'estimated_run_and_24h_storage_usd', 'training_budget_seconds',
        'shutdown_timer_minutes_from_bootstrap')}
    result['software'] = {k: value['plan']['software'][k] for k in ('torch', 'numpy', 'scipy', 'python', 'threads')}
    result['download'] = {k: value['download'][k] for k in ('bytes', 'sha256')}
    result.update(public_allowlist_applied=True, original_receipt_sha256=sha(path),
        cost_scope='Preflight admission estimate, not an AWS invoice; stopped EBS/storage may continue to accrue costs.',
        omitted='Account identifiers, bucket names, networks, other instances, tags, volumes, credentials, leases and signed URLs.',
        state_scope='Observed stopped at the recorded checks; this file does not claim termination or deletion.')
    return result


REPRODUCE = '''# Supplementary AWS E7: release assets and reproduction

These **nine 4,000-update** click / real raw / DINO PCA64 / PointNet++ runs are
supplementary development controls. p025, p050 and p100 each use seeds 0/1/2,
their own training-only PCA and scale, and the same newly created AWS
c6i.xlarge CPU instance. The dedicated E7 p100 runs do not replace historical
E6. This batch **does not replace the team's later 8,000-update main/E7
candidate**, and is not added to the 93-candidate test-preparation inventory.

## Assets

- `models.zip`: only the nine complete formal runs, native validation
  predictions, config/audit/results and their PCA artifacts. No benchmark.
- `evidence.zip`: independent seen-validation rescoring/replay, runtime logs,
  plan/status and the prior sanitized launch receipt.
- `results.tar.gz`: byte-identical original AWS archive with `runtime/` and
  `outputs/c_e7_aws/`. **It retains the separate 100-step timing benchmark**,
  including benchmark artifacts, for archival fidelity. That benchmark is
  excluded from all nine-run result tables and from `models.zip`.
- `E7_PLAN.json`: original immutable external study plan. `SOURCE.json` binds
  the frozen audit implementation and all source/model hashes.
- `EXECUTION_RECEIPT.json` and `FINAL_CLOUD_RECEIPT_PUBLIC.json`: public
  allowlisted audit/stop evidence. Account/network/other-instance details,
  credentials and signed URLs are omitted. Their original hashes are retained.
- `ARCHIVE_SCAN.json`, `MANIFEST.json`, `SHA256SUMS`: scans and integrity data.

No original training/validation dataset, raw point clouds, feature arrays,
ground-truth arrays, private lease/controller files or screenshot is bundled.
Native model probability arrays and checkpoint/PCA artifacts are intentionally
included in the model and raw archives. All archive JSON/log/text members and
member paths passed the credential, signed-URL and private-file checks.

## Verify and reconstruct the frozen auditor

Download the release assets into one directory, then run `sha256sum -c
SHA256SUMS` (or `shasum -a 256 -c SHA256SUMS` on macOS). Use the original source
commit below, not the latest integration branch, because the latter may contain
the newer B experiment implementation.

```sh
git clone https://github.com/yongyi2002/selection-repair.git e7-source-repo
mkdir e7-frozen-source e7-raw
git -C e7-source-repo archive ee1638756dc7bae136bf6bd6da8747ca31848389 src scripts tests configs envs README.md .gitignore .mailmap | tar -xf - -C e7-frozen-source
tar -xzf results.tar.gz -C e7-raw
```

`SOURCE.json` is the original source-preparation record; its `audit_results_claimed:
false` refers to preparation time. The later execution receipt establishes that
the actual audit/replay subsequently completed. Its 19 model Python files match
the frozen 79dfa29 implementation. The source commit is
`ee1638756dc7bae136bf6bd6da8747ca31848389`; source provenance is separate from the
final documentation/integration commit.

## Rerun independent audit and inference, without retraining

You must supply the matching project train/seen-validation data separately. The
manifest SHA is `70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b`.
Keep object point ordering, all training input hashes, and per-subset PCA files
unchanged. No test arrays are needed or read. The original data paths inside
the archived configs remain historical provenance; supported CLI overrides
provide the local object and manifest paths.

Training used Python 3.12, torch 2.5.1+cpu, NumPy 1.26.4, SciPy 1.14.1 and four
CPU threads. A compatible isolated environment can be prepared as follows:

```sh
python3.12 -m venv e7-replay-env
e7-replay-env/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
e7-replay-env/bin/pip install numpy==1.26.4 scipy==1.14.1
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 e7-replay-env/bin/python e7-frozen-source/scripts/audit_c_e7_results.py --results-root "$PWD/e7-raw" --plan "$PWD/E7_PLAN.json" --objects /ABSOLUTE/PATH/TO/simulator_v21/objects --manifest /ABSOLUTE/PATH/TO/simulator_v21/bulk500.json --output "$PWD/e7-independent-audit"
```

The output directory must not exist. The script independently verifies frozen
configuration/input/PCA bindings, rescores saved seen-validation probabilities,
and invokes the unchanged B prediction CLI for all nine checkpoints. It does
not train or refit thresholds/PCA. The raw archive layout is necessary for the
auditor; `models.zip` alone deliberately omits runtime metadata and the benchmark.

The recorded independent local replay used Python 3.12.14, torch 2.15.0 and
NumPy 2.3.5, unlike the training host. All 495 arrays were compared: none were
byte-identical, all met the recorded allclose tolerance, the maximum probability
error was 3.4868717193603516e-6, and frozen-threshold masks and target metrics
were unchanged. Cross-host floating-point differences are retained as evidence.

## Interpretation and cost boundary

Results use 55 seen-validation objects and validation-selected thresholds.
Bootstrap intervals condition on the three fixed seeds; they do not include
seed/model-selection uncertainty. The observed p025/p050/p100 IoU means are
approximately 0.51956/0.52159/0.54403; these are supplementary validation results,
not held-out test results or a claim that every data-size contrast is significant.

The final public receipt records the instance stopped. The hourly CPU price and
estimated job/storage allowance are **preflight estimates, not an AWS invoice**.
Stopping compute does not imply EBS/S3 deletion or zero future storage charges.
This staging directory performs no publication, new training or cloud actions.
'''


def stage(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    require(not output.exists(), 'Refuse to overwrite publication staging')
    delivery = repo / 'outputs/c_e7_delivery_20261126'
    execution = repo / 'outputs/c_e7_execution_20261126'
    review = repo / 'outputs/c_e7_review_20261126'
    frozen = repo / 'outputs/c_e7_frozen_audit_20261126'
    plan = repo / 'outputs/c_e7_planning_20261126/e7_plan.json'
    summary, source, delivered = load(review / 'summary.json'), load(frozen / 'SOURCE.json'), load(delivery / 'MANIFEST.json')
    require(summary['study_complete'] is True and summary['completed_full_runs'] == 9
            and summary['all_nine_checkpoints_replayed'] is True and summary['benchmark_excluded'] is True
            and summary['provenance']['replayed_probability_arrays'] == 495, 'Incomplete audit')
    require(source['full_source_commit'] == SOURCE_COMMIT and source['model_hashes_match_frozen_plan'] is True
            and source['frozen_plan_sha256'] == sha(plan) == summary['provenance']['frozen_plan_sha256'],
            'Frozen source/plan mismatch')
    for rel, expected in source['source_file_sha256'].items():
        require(sha(frozen / rel) == expected, 'Frozen audit source changed')
    receipt = public_execution(review / 'EXECUTION_RECEIPT.json')
    cloud = public_cloud(execution / 'final_cloud_receipt.json')
    require(receipt['summary_sha256'] == sha(review / 'summary.json') == delivered['source_summary_sha256']
            and receipt['frozen_source_sha256'] == sha(frozen / 'SOURCE.json')
            and receipt['final_cloud_receipt_sha256'] == cloud['original_receipt_sha256'], 'Receipt binding mismatch')
    for rel, expected in receipt['outputs_sha256'].items():
        require(sha(review / rel) == expected, 'Audited result changed')
    sources = {'models.zip': delivery / 'models.zip', 'evidence.zip': delivery / 'evidence.zip',
               'results.tar.gz': execution / 'results.tar.gz', 'E7_PLAN.json': plan, 'SOURCE.json': frozen / 'SOURCE.json'}
    for row in delivered['archives']:
        require(sha(sources[row['file']]) == row['sha256'], 'Formal ZIP changed')
    require(sha(sources['results.tar.gz']) == receipt['original_archive_sha256'] == cloud['download']['sha256'], 'Raw archive binding differs')
    scans = {name: scan_archive(sources[name], 'tar' if name.endswith('.gz') else 'zip')
             for name in ('models.zip', 'evidence.zip', 'results.tar.gz')}
    require(not any('/benchmark/' in n for n in scans['models.zip']['member_names']), 'Formal models ZIP contains benchmark')
    require(any('/benchmark/' in n for n in scans['results.tar.gz']['member_names']), 'Raw benchmark provenance missing')
    generated = {'EXECUTION_RECEIPT.json': json_bytes(receipt), 'FINAL_CLOUD_RECEIPT_PUBLIC.json': json_bytes(cloud),
                 'ARCHIVE_SCAN.json': json_bytes({'schema': 'c_e7_publication_scan_v1', 'scans': scans,
                    'scanner_sha256': sha(__file__), 'no_findings': True, 'no_content_redaction_required': True}),
                 'REPRODUCE.md': REPRODUCE.encode()}
    for name, path in sources.items():
        if path.suffix in TEXT_SUFFIXES:
            scan_bytes(name, path.read_bytes())
    for name, data in generated.items():
        scan_bytes(name, data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.c-e7-publication-', dir=output.parent) as tmp:
        temp = Path(tmp)
        for name, path in sources.items():
            shutil.copy2(path, temp / name)
            require(sha(temp / name) == sha(path), 'Copy changed')
        for name, data in generated.items():
            (temp / name).write_bytes(data)
        manifest = {'schema': 'c_e7_publication_staging_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                    'status': 'staged_locally_not_published', 'supplementary_4000_only': True,
                    'replaces_B8000': False, 'included_in_93_candidate_registry': False,
                    'formal_runs': 9, 'formal_native_prediction_arrays': 495, 'raw_includes_excluded_benchmark': True,
                    'source_commit': SOURCE_COMMIT, 'no_real_test_evaluated': True,
                    'files': {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(temp.iterdir())}}
        (temp / 'MANIFEST.json').write_bytes(json_bytes(manifest))
        (temp / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(temp.iterdir())))
        temp.rename(output)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=REPO)
    p.add_argument('--output', type=Path, default=REPO / 'outputs/c_e7_publication_20261126')
    a = p.parse_args(); result = stage(a.repo, a.output)
    print(json_bytes({'status': result['status'], 'files': result['files']}).decode())


if __name__ == '__main__':
    main()
