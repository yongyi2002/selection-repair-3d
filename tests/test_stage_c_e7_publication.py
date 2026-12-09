import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/stage_c_e7_publication.py'
SPEC = importlib.util.spec_from_file_location('stage_c_e7_publication', SCRIPT)
stage = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(stage)


class PublicationScanTests(unittest.TestCase):
    def test_secrets_and_private_paths_are_refused(self):
        for name, content in [('runtime/runner.log', b'url?X-Amz-Signature=secret'),
                              ('runtime/state.json', b'{"access_token": "secret"}'),
                              ('runtime/credentials', b'anything'), ('../escape', b'')]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                stage.scan_bytes(name, content)
        stage.scan_bytes('runtime/hardware.json', b'{"cpu": "x86_64"}')

    def test_raw_symlink_and_unexpected_data_roots_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, linked in enumerate((False, True)):
                path = Path(tmp) / (str(index) + '.tar.gz')
                with tarfile.open(path, 'w:gz') as arc:
                    member = tarfile.TarInfo('runtime/runner.log' if linked else 'data/objects/points.npy')
                    if linked: member.type = tarfile.SYMTYPE; member.linkname = '/tmp/private'
                    else: member.size = 1
                    arc.addfile(member, None if linked else io.BytesIO(b'a'))
                with self.subTest(linked=linked), self.assertRaises(ValueError):
                    stage.scan_archive(path, 'tar')

    def test_public_cloud_allowlist_excludes_account_and_other_resources(self):
        value = dict(project='SelectionRepairC-E7', job_id='a', instance_id='i-123', budget_usd=1,
                     deadline=123, checked_utc='now', recovery_checked_utc='later', recovery_instance_state='stopped',
                     account='private-account', bucket='private-bucket',
                     ec2=dict(state='stopped', launch_utc='then', instance_type='c6i.xlarge', image_id='ami-1', tags=['private']),
                     live={'job': dict(phase='finished', exit_code=0, results_uploaded=True, utc_epoch=1)},
                     download=dict(bytes=1, sha256='abc', s3_etag='private'))
        keys = ('region compute instance_type ami root_volume_gb hourly_compute_usd gp3_gb_month_usd '
                'storage_reserve_hours other_cost_allowance_usd estimated_run_and_24h_storage_usd '
                'training_budget_seconds shutdown_timer_minutes_from_bootstrap').split()
        value['plan'] = {k: 1 for k in keys}
        value['plan'].update(existing_relevant_instances=['private-instance'], credential_expiry_utc='private',
                             software={k: 1 for k in ('torch', 'numpy', 'scipy', 'python', 'threads')})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'receipt.json'; path.write_text(json.dumps(value))
            public = stage.public_cloud(path); encoded = json.dumps(public)
            self.assertNotIn('private-account', encoded); self.assertNotIn('private-instance', encoded)
            self.assertNotIn('private-bucket', encoded); self.assertNotIn('credential_expiry_utc', encoded)
            self.assertEqual(public['ec2']['state'], 'stopped')
            value['recovery_instance_state'] = 'running'; path.write_text(json.dumps(value))
            with self.assertRaises(ValueError): stage.public_cloud(path)


if __name__ == '__main__': unittest.main()
