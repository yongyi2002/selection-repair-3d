"""Full-size metadata integration fixture, with no model/solver/real data.

The synthetic fixture uses 55 objects, 459 targets and six 22,032-row metric
files. Coordinate payloads are opaque bytes here; array semantics are verified
by the companion coordinate-comparator tests. Only fixture identity constants
and Git blob reads are patched; CLI population checks remain unchanged.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import srepair.edit.c_reexport_intake as intake


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def bytes_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class FullMetadataIntegrationTest(unittest.TestCase):
    def test_complete_full_population_and_saved_metric_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); aws = root / 'aws'; croot = root / 'c'
            runs = croot / 'extracted/edit_runs'; objects = root / 'objects'; refs = root / 'refs'
            plan = {'objects_root': str(objects), 'reference_root': str(refs), 'objects': [],
                    'file_bindings': {}, 'repair_seeds': [0, 1, 2], 'drag_indices': list(range(16)), 'run_paths': {}}
            def bind(p):
                plan['file_bindings'][str(p)] = intake.sha(p)
            def jf(p, v):
                dump(p, v); bind(p)
            drags = np.tile([[.1, 0., 0.]], (16, 1))
            canonical = {}
            for n in range(55):
                oid = f'object{n:02d}'; ts = list(range(9 if n < 19 else 8))
                points = np.stack((np.linspace(0, 1, 2048), np.linspace(-1, 1, 2048), np.zeros(2048)), axis=1)
                p = objects / oid / 'points.npy'; p.parent.mkdir(parents=True); np.save(p, points); bind(p)
                ap = refs / 'objects' / oid / 'audit.json'; jf(ap, {'targets': [{'target_index': t, 'valid': True} for t in ts]})
                target_constraints = {}
                for t in ts:
                    ref = ap.parent / f'target_{t:04d}.npz'
                    np.savez(ref, control_indices=np.array([0, 1]), drags=drags); bind(ref)
                    target_constraints[str(t)] = {'control_indices': [0, 1], 'drags': drags.tolist()}
                plan['objects'].append({'object_id': oid, 'category': 'Chair', 'valid_targets': ts, 'reference_audit_path': str(ap)})
                canonical[oid] = {'category': 'Chair', 'points_npy_sha256': intake.sha(p), 'points': 2048,
                                  'object_height': 2., 'valid_targets': ts, 'targets': target_constraints}
            manifest = root / 'manifest.json'; jf(manifest, {'synthetic': True})
            manifest_sha = intake.sha(manifest); plan.update(manifest=str(manifest), manifest_sha256=manifest_sha)
            pca = root / 'repair/seed0/pca.npz'; bytes_file(pca, b'synthetic PCA'); bind(pca)
            pca_sha = intake.sha(pca); plan['run_paths'] = {'0': str(pca.parent)}
            digest = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            plan['plan_sha256'] = digest; plan_path = root / 'plan.json'; dump(plan_path, plan)
            label = 'fixed-checkpoint re-export: not the outputs saved during training'
            dump(aws / 'constraints.json', {'label': label, 'objects': canonical})
            dump(runs / 'selection.json', {'synthetic': True})
            dump(runs / 'soft_val_meta.json', {'synthetic': True})
            code_names = ['b_data.py', 'b_networks.py', 'b_train.py', 'b_soft.py', 'c_metrics.py', 'c_comparators.py', 'model/pointnet2.py']
            blobs = {}
            code_hash = {}
            for name in code_names:
                rel = 'src/srepair/' + (name if name.startswith('model/') else 'edit/' + name)
                blobs[intake.TRAIN_COMMIT + ':' + rel] = name.encode()
                code_hash[name] = hashlib.sha256(name.encode()).hexdigest()
            git_commit = '6f49c94' + '0' * 33
            blobs[git_commit + ':scripts/b_edit/export_coordinates.py'] = b'synthetic export script'
            host = {'platform': 'synthetic', 'machine': 'synthetic', 'python': '3.10.12', 'torch_threads': 4}
            cp_items, result_models, orig_index, export_checkpoints, summaries = [], {}, {}, {}, []
            for seed in range(3):
                r = [{'object_id': oid, 'category': 'Chair', 'target_id': t, 'repair_seed': repair,
                      'editing_seed': seed, 'drag_index': d, 'metrics': {name: .25 for name in intake.METRICS}}
                     for oid, o in canonical.items() for t in o['valid_targets'] for repair in (0, 1, 2) for d in range(16)]
                self.assertEqual(len(r), 22032)
                for net in 'AB':
                    key = f'{net}_seed{seed}'
                    rd = runs / ('stage1' if seed == 0 else 'stage2') / (f'{net}_lr3e-4_seed0' if seed == 0 else f'{net}_lr3e-4_20000_seed{seed}')
                    cp = rd / 'updates_20000/checkpoint.pt'; bytes_file(cp, key.encode())
                    config = {'network': net, 'seed': seed, 'lr': .0003, 'steps': 20000, 'repair_runs': {'0': '/aws/repair/seed0'}}
                    dump(rd / 'config.json', config); dump(cp.parent / 'val_rows.json', r)
                    dump(rd / 'results.json', {'audit': {'host': host, 'code_sha256': code_hash, 'commit': intake.TRAIN_COMMIT, 'test_or_heldout_read': False}})
                    cp_sha = intake.sha(cp)
                    cp_items.append({'network': net, 'editing_seed': seed, 'relative_path': str(cp.relative_to(runs)), 'sha256': cp_sha})
                    result_models[key] = {'checkpoint_sha256': cp_sha, 'source_commit': intake.TRAIN_COMMIT, 'network': net, 'seed': seed}
                    dump(aws / 'metrics' / f'{key}.json', r)
                    metric_stats = {name: {'max_abs_difference': 0., 'rms_difference': 0., 'count': 22032, 'not_bitwise': 0, 'bitwise_identical': True} for name in intake.METRICS}
                    mini = {'updates': 20000, 'checkpoint_sha256': cp_sha, 'config_sha256': intake.sha(rd / 'config.json'),
                            'val_rows_sha256': intake.sha(cp.parent / 'val_rows.json'), 'rows': 22032, 'covers_all_archived_rows': True,
                            'all_metrics_bitwise_identical': True}
                    export_checkpoints[key] = dict(mini)
                    summaries.append(dict(mini, key=key, network=net, editing_seed=seed, archived_rows=22032, unmatched_rows=0, metrics=metric_stats))
                    for p in (cp, rd / 'config.json', cp.parent / 'val_rows.json', rd / 'results.json'):
                        orig_index[str(p.relative_to(runs))] = intake.sha(p)
            for name in ('selection.json', 'soft_val_meta.json'):
                orig_index[name] = intake.sha(runs / name)
            dump(croot / 'download/FILES_SHA256.json', orig_index)
            package_path = croot / 'package_audit/package_audit.json'
            dump(package_path, {'source_commit': intake.TRAIN_COMMIT, 'all_leaf_hashes_match': True,
                                'all_audited_source_files_match_git_and_worktree': True,
                                'files_manifest_sha256': intake.sha(croot / 'download/FILES_SHA256.json')})
            dump(croot / 'package_audit/selected_checkpoints.json', {'source_commit': intake.TRAIN_COMMIT, 'selected_checkpoints': cp_items})
            pack = []
            for net in 'AB':
                hashes = {}
                for seed in range(3):
                    for oid in canonical:
                        rel = f'coordinates/{net}_seed{seed}/{oid}.npz'; pack.append(rel)
                        bytes_file(aws / rel, f'opaque-{net}-{seed}-{oid}'.encode())
                        bytes_file(croot / f'replay_{net}' / rel, f'old-C-{net}-{seed}-{oid}'.encode())
                        hashes[rel] = intake.sha(croot / f'replay_{net}' / rel)
                dump(croot / f'replay_{net}/RESULT.json', {'complete': True, 'summaries': {k: v for k, v in result_models.items() if k.startswith(net)},
                                                         'coordinate_output_files_sha256': hashes})
                dump(croot / f'replay_{net}/REGISTRATION.json', {'bound_input_plan_sha256': intake.sha(plan_path),
                       'independent_package_audit_sha256': intake.sha(package_path),
                       'objects': sorted(canonical), 'valid_targets': {oid: o['valid_targets'] for oid, o in canonical.items()},
                       'checkpoints': {k: v for k, v in result_models.items() if k.startswith(net)}})
            bytes_file(aws / 'packing/part_00.txt', ('\n'.join(pack) + '\n').encode())
            receipt = {'label': label, 'smoke': False, 'remap': [], 'val_limit': 0, 'commit': git_commit,
                       'script_sha256': hashlib.sha256(b'synthetic export script').hexdigest(), 'training_commit': [intake.TRAIN_COMMIT],
                       'inputs': {'manifest_sha256': manifest_sha, 'pca_sha256': pca_sha, 'val_reference_files_sha256': intake.VAL_REFERENCE_SHA,
                                  'heldout_or_test_read': False, 'repair_val_identity_dirs': {'0': '/aws/repair/seed0'}},
                       'soft_val_check': {'files_checked': 1377, 'files_mismatched': 0, 'equals_archived_soft_val_meta': True,
                           'lambda_h': 100., 'lambda_a': 1., 'freeze_sha256': intake.FREEZE_SHA, 'data_seed': 0,
                           'soft_meta_sha256': intake.sha(runs / 'soft_val_meta.json')},
                       'selection_sha256': intake.sha(runs / 'selection.json'), 'versions': {'torch': '2.5.1+cpu', 'numpy': '1.26.4'},
                       'host': dict(host, pip_freeze=['scipy==1.15.3']), 'training_host': {k: host for k in intake.KEYS},
                       'checkpoints': export_checkpoints, 'code_sha256': code_hash,
                       'code_equals_training_audit': {k: True for k in intake.KEYS}, 'same_host_signature_as_training': True}
            dump(aws / 'export_receipt.json', receipt); dump(aws / 'metric_comparison.json', {'checkpoints': summaries})
            def reindex():
                dump(aws / 'FILES_SHA256.json', {p.relative_to(aws).as_posix(): intake.sha(p) for p in aws.rglob('*') if p.is_file() and p.name != 'FILES_SHA256.json'})
            reindex()
            with patch.object(intake, 'PLAN_ID', digest), patch.object(intake, 'MANIFEST_SHA', manifest_sha), patch.object(intake, 'PCA_SHA', pca_sha), \
                    patch.object(intake, 'git_blob', side_effect=lambda repo, spec: blobs[spec]), \
                    patch.object(intake.subprocess, 'check_output', return_value=git_commit):
                result = intake.audit(aws, croot, plan_path)
                self.assertTrue(result['complete'])
                self.assertTrue(result['checks']['export_metrics_exact_match'])
                self.assertEqual(sum(len(x['files']) for x in result['checkpoints']), 330)
                self.assertFalse(result['provenance']['historical_training_outputs_available'])
                # Keep all cases and identities, honestly declare a saved-scalar
                # difference, and show numeric diagnostic intake remains usable.
                mpath = aws / 'metrics/A_seed0.json'; metric_rows = intake.load(mpath)
                metric_rows[0]['metrics']['balanced_error'] += .125; dump(mpath, metric_rows)
                summaries[0]['metrics']['balanced_error'].update(max_abs_difference=.125, rms_difference=.125 / np.sqrt(22032), not_bitwise=1, bitwise_identical=False)
                summaries[0]['all_metrics_bitwise_identical'] = False
                receipt['checkpoints']['A_seed0']['all_metrics_bitwise_identical'] = False
                dump(aws / 'export_receipt.json', receipt); dump(aws / 'metric_comparison.json', {'checkpoints': summaries}); reindex()
                changed = intake.audit(aws, croot, plan_path)
                self.assertTrue(changed['complete'])
                self.assertFalse(changed['metrics']['archive_exact'])
                self.assertEqual(changed['metrics']['checkpoints']['A_seed0']['metrics']['balanced_error']['max_abs_difference'], .125)
                # Hash-correct but dishonest declared exactness is never accepted.
                receipt['checkpoints']['A_seed0']['all_metrics_bitwise_identical'] = True
                dump(aws / 'export_receipt.json', receipt); reindex()
                with self.assertRaisesRegex(intake.IntakeError, 'Declared exactness'):
                    intake.audit(aws, croot, plan_path)


if __name__ == '__main__':
    unittest.main()
