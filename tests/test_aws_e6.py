"""Offline safety/packaging checks; never contact AWS or create resources."""
import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import sys
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

from srepair.eval import aws_e6


def bundle(path, extra_test=False, missing_val=False, symlink=False):
    rows = [{"object_id": name, "split": split, "seen": True}
            for name, split in (("train1", "train"), ("val1", "val"), ("sealed", "test"))]
    entries = {"src/srepair/eval/e6_development.py": b"# fixture",
               "data/bulk500.json": json.dumps({"objects": rows}).encode(),
               "data/objects/train1/meta.json": b"{}"}
    if not missing_val:
        entries["data/objects/val1/meta.json"] = b"{}"
    if extra_test:
        entries["data/objects/sealed/points.npy"] = b"not opened"
    entries['PAYLOAD_MANIFEST.json']=json.dumps({'files':{k:hashlib.sha256(v).hexdigest() for k,v in entries.items()}}).encode()
    with tarfile.open(path, "w:gz") as t:
        for name, data in entries.items():
            member = tarfile.TarInfo(name); member.size = len(data)
            t.addfile(member, io.BytesIO(data))
        if symlink:
            member = tarfile.TarInfo("data/escape"); member.type = tarfile.SYMTYPE
            member.linkname = "/etc/passwd"; t.addfile(member)


class AwsE6Tests(unittest.TestCase):
    @staticmethod
    def selection(completed=12):
        ids = aws_e6.registered_run_ids()
        return {'version': 1, 'source_job_id': 'a'*32, 'source_plan_sha256': 'b'*64,
                'completed_run_ids': ids[:completed], 'run_ids': ids[completed:],
                'completion_audits': {name: {'status': 'complete', 'updates': 4000,
                    'audit_sha256': 'c'*64, 'results_sha256': 'd'*64, 'checkpoint_sha256': 'e'*64}
                    for name in ids[:completed]}}

    def test_selection_is_exact_ordered_complement_of_audited_complete_runs(self):
        selection = self.selection()
        self.assertEqual(aws_e6.validate_run_selection(selection), selection)
        invalid = [dict(selection, run_ids=selection['run_ids'][:-1]),
                   dict(selection, run_ids=selection['run_ids'] + selection['run_ids'][:1]),
                   dict(selection, run_ids=list(reversed(selection['run_ids']))),
                   dict(selection, run_ids=['../escape']),
                   dict(selection, completion_audits={})]
        for changed in invalid:
            with self.assertRaises(ValueError):
                aws_e6.validate_run_selection(changed)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'selection.json'; path.write_text(json.dumps(selection))
            loaded = aws_e6.load_run_selection(path)
            self.assertEqual(loaded['selection_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        bad = self.selection()
        next(iter(bad['completion_audits'].values()))['updates'] = 100
        with self.assertRaises(ValueError):
            aws_e6.validate_run_selection(bad)

    @staticmethod
    def fake_complete_block(command):
        folder = Path(command[command.index('--output')+1])
        protocol = command[command.index('--protocols')+1]
        arm = command[command.index('--arms')+1]
        seed = int(command[command.index('--seeds')+1])
        run_id = f'{protocol}__{arm}__pointnet2__seed{seed}'
        out = folder/'development'/run_id; out.mkdir(parents=True)
        (folder/'status.json').write_text(json.dumps({'status': 'complete', 'completed': ['development__'+run_id]}))
        (out/'results.json').write_text(json.dumps({'status': 'complete'}))
        (out/'audit.json').write_text(json.dumps({'updates': 4000, 'test_arrays_read': False}))
        cfg = {'protocol': protocol, 'seed': seed, 'steps': 4000, 'backbone': 'pointnet2',
               'source': 'sim' if arm == 'sim' else 'real', 'dino': 'pca64' if arm == 'b_dino' else 'none'}
        (out/'config.json').write_text(json.dumps(cfg))
        reference = folder.parents[3]/'data/b_main_handoff'/('E3' if arm == 'sim' else 'E2')/protocol/arm/f'seed{seed}'
        reference.mkdir(parents=True, exist_ok=True)
        (reference/'config.json').write_text(json.dumps({**cfg, 'backbone': 'small'}))
        (out/'checkpoint.pt').write_bytes(b'fixture; never loaded')

    def test_resume_blocks_share_one_budget_and_keep_4000_steps(self):
        from srepair.eval import aws_lease_agent as agent
        ids = aws_e6.registered_run_ids()[-2:]
        config = {'text_confirmation': 'fixture', 'run_selection': {'run_ids': ids,
                  'selection_sha256': 'a'*64, 'source_job_id': 'b'*32, 'source_plan_sha256': 'c'*64}}
        clock = [1000.]
        calls = []
        def fake_run(command, lease, cwd, timeout):
            calls.append((command, timeout))
            self.fake_complete_block(command)
            clock[0] += 100
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent.time, 'time', side_effect=lambda: clock[0]), \
             patch.object(agent, 'run', side_effect=fake_run):
            root = Path(tmp)
            self.assertTrue(agent.run_selection(config, root, Mock(), 2000))
            status = json.loads((root/'outputs/c_e6_aws/status.json').read_text())
        self.assertEqual([x[1] for x in calls], [1000, 900])
        self.assertEqual(status['completed_run_ids'], ids)
        self.assertEqual(status['unfinished_runs'], [])
        self.assertEqual(status['completed_count'], 2)
        for command, timeout in calls:
            self.assertEqual(command[command.index('--steps')+1], '4000')
            self.assertEqual(command[command.index('--benchmark-steps')+1], '100')
            self.assertEqual(command[command.index('--max-seconds')+1], str(timeout))
        self.assertNotEqual(calls[0][0][calls[0][0].index('--output')+1], calls[1][0][calls[1][0].index('--output')+1])

    def test_resume_zero_exit_or_benchmark_only_never_marks_development_done(self):
        from srepair.eval import aws_lease_agent as agent
        ids = aws_e6.registered_run_ids()[-2:]
        config = {'text_confirmation': 'fixture', 'run_selection': {'run_ids': ids,
                  'selection_sha256': 'a'*64, 'source_job_id': 'b'*32, 'source_plan_sha256': 'c'*64}}
        def benchmark_only(command, *args, **kwargs):
            folder = Path(command[command.index('--output')+1]); folder.mkdir(parents=True)
            (folder/'status.json').write_text(json.dumps({'status': 'budget_blocked', 'completed': ['benchmark__'+ids[0]]}))
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent.time, 'time', return_value=1000), \
             patch.object(agent, 'run', side_effect=benchmark_only) as run:
            root = Path(tmp)
            self.assertFalse(agent.run_selection(config, root, Mock(), 2000))
            status = json.loads((root/'outputs/c_e6_aws/status.json').read_text())
        self.assertEqual(run.call_count, 1)
        self.assertEqual(status['completed_count'], 0)
        self.assertEqual(status['unfinished_runs'], ids)

    def test_resume_refuses_completed_artifact_with_wrong_arm_or_source_config(self):
        from srepair.eval import aws_lease_agent as agent
        run_id = aws_e6.registered_run_ids()[-1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = root/'outputs/c_e6_aws/blocks'/('00_'+run_id)
            command = agent.training_command({'text_confirmation': 'fixture'}, folder, 1000, run_id)
            self.fake_complete_block(command)
            self.assertTrue(agent.development_complete(folder, run_id, root))
            path = folder/'development'/run_id/'config.json'
            cfg = json.loads(path.read_text())
            for change in ({'source': 'real'}, {'dino': 'pca64'}, {'lr': .02}):
                path.write_text(json.dumps({**cfg, **change}))
                self.assertFalse(agent.development_complete(folder, run_id, root))

    def test_resume_stops_when_shared_budget_reaches_reserve(self):
        from srepair.eval import aws_lease_agent as agent
        ids = aws_e6.registered_run_ids()[-2:]
        config = {'text_confirmation': 'fixture', 'run_selection': {'run_ids': ids,
                  'selection_sha256': 'a'*64, 'source_job_id': 'b'*32, 'source_plan_sha256': 'c'*64}}
        clock = [1000.]
        def one(command, *args, **kwargs):
            self.fake_complete_block(command); clock[0] = 1900
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent.time, 'time', side_effect=lambda: clock[0]), \
             patch.object(agent, 'run', side_effect=one) as run:
            root = Path(tmp)
            self.assertFalse(agent.run_selection(config, root, Mock(), 2000))
            status = json.loads((root/'outputs/c_e6_aws/status.json').read_text())
        self.assertEqual(run.call_count, 1)
        self.assertEqual(status['completed_run_ids'], ids[:1])
        self.assertEqual(status['unfinished_runs'], ids[1:])

    def test_quota_uses_one_known_code_request_and_checks_identity(self):
        for compute, code, name in (
                ('cpu', 'L-1216C47A', 'Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances'),
                ('cuda', 'L-DB2E81BA', 'Running On-Demand G and VT instances')):
            with self.subTest(compute=compute):
                client = Mock()
                expected = {'QuotaCode': code, 'QuotaName': name, 'Value': 4}
                client.get_service_quota.return_value = {'Quota': expected}
                self.assertEqual(aws_e6._on_demand_quota(client, compute), expected)
                client.get_service_quota.assert_called_once_with(ServiceCode='ec2', QuotaCode=code)
                client.get_paginator.assert_not_called()
                for changed in ({'QuotaCode': 'wrong'}, {'QuotaName': 'wrong'}):
                    client.get_service_quota.return_value = {'Quota': {**expected, **changed}}
                    with self.assertRaisesRegex(RuntimeError, 'code/name mismatch'):
                        aws_e6._on_demand_quota(client, compute)

    def test_default_cli_only_inspects(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(aws_e6, "inspect", return_value=(Mock(), {"blockers": []})) as read, patch.object(aws_e6, "launch") as launch, contextlib.redirect_stdout(io.StringIO()):
            aws_e6.main(["--plan", str(Path(tmp)/"plan.json")])
            read.assert_called_once_with("us-east-2", compute="cuda", renewable_control=False)
            launch.assert_not_called()

    def test_budget_and_preflight_fail_before_any_mutation(self):
        session = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)/"state.json"
            for plan, budget in [({"blockers": ["quota zero"]}, 5),
                                 ({"blockers": [], "estimated_run_and_24h_storage_usd": 4}, None),
                                 ({"blockers": [], "estimated_run_and_24h_storage_usd": 4}, 3)]:
                with self.assertRaises((ValueError, RuntimeError)):
                    aws_e6.launch(session, plan, Path(tmp)/"missing.tar.gz", state, budget)
                self.assertFalse(state.exists())
            path = Path(tmp)/"valid.tar.gz"; bundle(path)
            credentials = Mock(_expiry_time=None)
            credentials.get_frozen_credentials.return_value.token = "temporary-not-a-real-token"
            session.get_credentials.return_value = credentials
            with self.assertRaisesRegex(RuntimeError, "expiry is unknown"):
                aws_e6.launch(session, {"blockers": [], "estimated_run_and_24h_storage_usd": 4}, path, state, 5)
            self.assertFalse(state.exists())
            credentials._expiry_time = datetime.now(timezone.utc) + timedelta(minutes=159)
            self.assertIsNotNone(aws_e6._credential_lifetime(session)[2])
            credentials._expiry_time = datetime.now(timezone.utc) + timedelta(hours=4)
            self.assertIsNone(aws_e6._credential_lifetime(session)[2])
        session.client.assert_not_called()

    def test_existing_state_prevents_duplicate_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)/"state.json"; state.write_text("{}")
            with self.assertRaises(FileExistsError):
                aws_e6.launch(Mock(), {}, None, state, 100)

    def test_bundle_requires_all_only_train_val_and_no_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bundle.tar.gz"
            bundle(path)
            self.assertEqual(aws_e6.validate_bundle(path)["object_count"], 2)
            for options in ({"extra_test": True}, {"missing_val": True}, {"symlink": True}):
                bundle(path, **options)
                with self.assertRaises(ValueError):
                    aws_e6.validate_bundle(path)

    def test_ingress_rejects_cidr_and_other_security_group(self):
        group = {"GroupId": "sg-owned", "IpPermissions": [{"UserIdGroupPairs": [{"GroupId": "sg-owned"}]}]}
        self.assertFalse(aws_e6._has_external_ingress(group))
        group["IpPermissions"] = [{"IpRanges": [{"CidrIp": "0.0.0.0/0"}]}]
        self.assertTrue(aws_e6._has_external_ingress(group))
        group["IpPermissions"] = [{"UserIdGroupPairs": [{"GroupId": "sg-other"}]}]
        self.assertTrue(aws_e6._has_external_ingress(group))

    def test_bootstrap_bounded_cuda_and_stop_not_delete(self):
        script = aws_e6.user_data("https://example.invalid/input?a=1&b=2", "https://example.invalid/output", "https://example.invalid/status", "a"*64)
        self.assertIn("shutdown -P +150", script)
        self.assertIn("timeout --signal=TERM --kill-after=30 7500", script)
        self.assertIn("--device cuda --benchmark-steps 100", script)
        self.assertIn("--protocols click text --seeds 0 1 2", script)
        self.assertIn("--steps 4000 --text-v2-confirmation", script)
        self.assertIn("torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124", script)
        self.assertIn("numpy==1.26.4 scipy==1.14.1", script)
        self.assertIn("Pinned B runtime version mismatch", script)
        self.assertNotIn("source /opt/pytorch/bin/activate", script)
        self.assertNotIn("--target runtime/deps", script)
        self.assertIn("refusing CPU fallback", script)
        self.assertIn("sha256sum -c", script)
        self.assertNotIn("terminate-instances", script)
        self.assertNotIn("aws configure", script)
        self.assertNotIn("set -x", script)

    def test_explicit_cpu_installs_pinned_runtime_and_does_not_request_cuda(self):
        script = aws_e6.user_data("https://example.invalid/i", "https://example.invalid/o",
                                 "https://example.invalid/s", "a"*64, compute="cpu")
        self.assertIn("torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu", script)
        self.assertIn("numpy==1.26.4 scipy==1.14.1", script)
        self.assertIn("--device cpu --benchmark-steps 100", script)
        self.assertIn("--protocols click text", script)
        self.assertNotIn("--index-url https://download.pytorch.org/whl/cu124", script)
        self.assertIn("OMP_NUM_THREADS=4", script)
        self.assertIn("kill \"$PROGRESS_PID\"", script)
        import subprocess
        self.assertEqual(subprocess.run(["bash", "-n"], input=script, text=True,
                                       capture_output=True).returncode, 0)

    def test_both_devices_preserve_18_run_arguments_and_global_budget(self):
        import shlex
        import subprocess
        for device in ("cuda", "cpu"):
            script = aws_e6.user_data("https://example.invalid/i", "https://example.invalid/o",
                                     "https://example.invalid/s", "a"*64, compute=device)
            command = next(line for line in script.splitlines() if line.startswith("timeout "))
            argv = shlex.split(command)
            for flag, value in (("--device", device), ("--steps", "4000"),
                                ("--benchmark-steps", "100"), ("--max-seconds", "7200"),
                                ("--text-v2-confirmation", aws_e6.TEXT_V2_CONFIRMATION)):
                self.assertEqual(argv[argv.index(flag)+1], value)
            self.assertEqual(argv[argv.index("--protocols")+1:argv.index("--seeds")], ["click", "text"])
            self.assertEqual(argv[argv.index("--seeds")+1:argv.index("--backbones")], ["0", "1", "2"])
            self.assertIn("/opt/selection-repair-c/venv/bin/python", argv)
            self.assertEqual(subprocess.run(["bash", "-n"], input=script, text=True,
                                           capture_output=True).returncode, 0)

    def test_cloudshell_hash_does_not_require_python_311(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"input"; path.write_bytes(b"input snapshot")
            with patch.object(hashlib, "file_digest", side_effect=AssertionError("Python 3.9 has no file_digest")):
                self.assertEqual(aws_e6._sha(path), hashlib.sha256(b"input snapshot").hexdigest())

    def test_renewal_bounds_urls_by_sts_and_does_not_export_capabilities(self):
        now = 10000.
        session, s3 = Mock(), Mock()
        credential = Mock(_expiry_time=datetime.fromtimestamp(now + 500, timezone.utc))
        credential.get_frozen_credentials.return_value.token = 'fixture'
        session.get_credentials.return_value = credential
        s3.generate_presigned_url.side_effect = lambda op, Params, ExpiresIn: 'https://example.invalid/secret'
        state = {'job_id': 'job', 'bucket': 'bucket', 'deadline': now + 9000,
                 'control_key': 'control/lease.json', 'result_key': 'output/results.tar.gz',
                 'status_key': 'output/status.json', 'progress_key': 'output/progress.json'}
        with patch.object(aws_e6, '_credential_lifetime', return_value=(credential._expiry_time, 500, None)), \
             patch.object(aws_e6.time, 'time', return_value=now):
            control = aws_e6.publish_control(session, s3, state, 7, initial=True)
        self.assertEqual(control['usable_until'], now + 440)
        self.assertEqual(control['sequence'], 7)
        self.assertEqual(control['deadline'], state['deadline'])
        self.assertEqual(len(control['urls']), 5)
        self.assertTrue(all(c.kwargs['ExpiresIn'] == 440 for c in s3.generate_presigned_url.call_args_list))
        self.assertNotIn('urls', state)
        self.assertNotEqual(s3.generate_presigned_url.call_args_list[-1].kwargs['Params']['Key'],
                            s3.generate_presigned_url.call_args_list[-2].kwargs['Params']['Key'])

    def test_renewable_userdata_fits_and_embeds_worker_before_package_install(self):
        import subprocess
        state = {'job_id': 'fixture', 'bucket': 'bucket', 'deadline': 100000,
                 'control_key': 'control/lease.json', 'result_key': 'output/results.tar.gz',
                 'status_key': 'output/status.json', 'progress_key': 'output/progress.json',
                 'plan': {'region': 'us-east-2'}}
        selection = self.selection(completed=0)
        state['run_selection'] = {**selection, 'selection_sha256': 'f'*64}
        control = {'urls': {'self_get': 'https://bucket.s3.us-east-2.amazonaws.com/control/lease.json?'+('x'*3000)}}
        script = aws_e6.renewable_user_data(control, state, {'sha256': 'a'*64, 'source_root': ''})
        self.assertLessEqual(len(script.encode()), 16384)
        self.assertIn('zlib.decompress', script)
        self.assertNotIn('apt-get', script)  # Agent starts the polling thread first.
        self.assertEqual(subprocess.run(['bash', '-n'], input=script, text=True, capture_output=True).returncode, 0)

    def test_agent_rejects_cross_job_deadline_extension_and_foreign_urls(self):
        from srepair.eval import aws_lease_agent as agent
        config = {'job_id': 'job', 'bucket': 'bucket', 'region': 'us-east-2', 'deadline': 2000,
                  'input_key': 'input/bundle.tar.gz', 'control_key': 'control/lease.json',
                  'result_key': 'output/results.tar.gz', 'status_key': 'output/status.json',
                  'progress_key': 'output/progress.json'}
        names = {'input_get': 'input_key', 'results_put': 'result_key', 'status_put': 'progress_key',
                 'terminal_put': 'status_key', 'self_get': 'control_key'}
        value = {'job_id': 'job', 'deadline': 2000, 'sequence': 4, 'issued_at': 1000, 'usable_until': 1500,
                 'urls': {k: 'https://bucket.s3.us-east-2.amazonaws.com/'+config[v]+'?signature=fixture' for k,v in names.items()}}
        self.assertEqual(agent.validate_control(value, config, 3, 1000), value)
        for changed in ({'job_id': 'other'}, {'deadline': 2001}, {'sequence': 2}, {'usable_until': 999},
                        {'urls': {**value['urls'], 'self_get': 'https://evil.invalid/object?signature=fixture'}}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                agent.validate_control({**value, **changed}, config, 3, 1000)
        lease = agent.Lease(config); lease.current = value
        with patch.object(agent.time, 'time', return_value=1409):
            lease.guard()
        with patch.object(agent.time, 'time', return_value=1410), self.assertRaises(TimeoutError):
            lease.guard()

    def test_controller_retries_ec2_errors_and_only_stops_its_tagged_instance(self):
        ec2, s3, session = Mock(), Mock(), Mock()
        session.client.side_effect = lambda name, **kwargs: ec2 if name == 'ec2' else s3
        s3.get_object.side_effect = RuntimeError('no status')
        state = {'renewable_control': True, 'instance_id': 'i-owned', 'job_id': 'job', 'bucket': 'bucket',
                 'deadline': 1000, 'lease_sequence': 0, 'lease_usable_until': 900,
                 'status_key': 'output/status.json', 'plan': {'region': 'us-east-2'}}
        def instance(status):
            return {'Reservations': [{'Instances': [{'InstanceId': 'i-owned', 'State': {'Name': status},
                'Tags': [{'Key': 'Project', 'Value': aws_e6.PROJECT}, {'Key': 'JobId', 'Value': 'job'}]}]}]}
        ec2.describe_instances.side_effect = [RuntimeError('temporary EC2 error'), instance('running'), instance('running'), instance('stopped')]
        ec2.stop_instances.side_effect = [RuntimeError('temporary stop failure'), {}]
        with tempfile.TemporaryDirectory() as tmp, patch.object(aws_e6.time, 'time', return_value=1001), \
             patch.object(aws_e6.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()), \
             patch.dict(sys.modules, {'botocore': Mock(), 'botocore.config': Mock(Config=Mock())}):
            path = Path(tmp)/'state.json'; path.write_text(json.dumps(state))
            result = aws_e6.control_job(session, path)
        self.assertEqual(result['controller_phase'], 'instance_stopped')
        self.assertEqual(ec2.stop_instances.call_count, 2)
        self.assertTrue(all(c.kwargs == {'InstanceIds': ['i-owned']} for c in ec2.stop_instances.call_args_list))
        ec2.describe_instances.side_effect = None
        wrong = instance('running'); wrong['Reservations'][0]['Instances'][0]['Tags'] = []
        ec2.describe_instances.return_value = wrong
        with self.assertRaises(aws_e6.OwnershipError):
            aws_e6.owned_instance(ec2, state)

    def test_upload_retry_uses_new_lease_without_logging_signed_urls(self):
        from srepair.eval import aws_lease_agent as agent
        lease = agent.Lease({'deadline': 2000})
        lease.current = {'usable_until': 1500, 'urls': {'results_put': 'https://example.invalid/old-secret'}}
        seen = []
        def request(req, timeout):
            seen.append(req.full_url)
            if len(seen) == 1:
                lease.current = {'usable_until': 1600, 'urls': {'results_put': 'https://example.invalid/new-secret'}}
                raise OSError('old-secret')
            return MagicMock()
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent.time, 'time', return_value=1000), \
             patch.object(agent.urllib.request, 'urlopen', side_effect=request), \
             patch.object(lease.stop, 'wait'), contextlib.redirect_stdout(io.StringIO()) as output:
            path = Path(tmp)/'result'; path.write_bytes(b'fixture')
            self.assertTrue(lease.put('results_put', path, 'application/gzip'))
        self.assertEqual(seen, ['https://example.invalid/old-secret', 'https://example.invalid/new-secret'])
        self.assertNotIn('secret', output.getvalue())

    def test_lease_expiry_terminates_only_the_training_process_group(self):
        from srepair.eval import aws_lease_agent as agent
        lease = Mock(); lease.config = {'deadline': 999999999999}
        lease.guard.side_effect = [None, TimeoutError('expired')]
        child = Mock(pid=12345); child.poll.return_value = None
        with patch.object(agent.subprocess, 'Popen', return_value=child) as spawn, \
             patch.object(agent.os, 'killpg') as kill:
            with self.assertRaises(TimeoutError):
                agent.run(['fixture-command'], lease)
        spawn.assert_called_once_with(['fixture-command'], cwd=None, start_new_session=True)
        kill.assert_called_once_with(12345, agent.signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
