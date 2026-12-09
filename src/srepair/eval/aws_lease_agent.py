"""EC2-side standard-library lease agent, embedded in user data by aws_e6.

Never run this module on a workstation: main() is only for a new dedicated EC2
job instance and shuts that instance down when the bounded job exits.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.parse
import urllib.request

ROOT = Path('/opt/selection-repair-c')
RUNTIME = ROOT / 'runtime'
PYTHON = ROOT / 'venv/bin/python'


def atomic_json(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value))
    os.replace(temporary, path)


def validate_control(value, config, previous, now):
    if value.get('job_id') != config['job_id'] or value.get('deadline') != config['deadline']:
        raise ValueError('Wrong job or changed deadline')
    if type(value.get('sequence')) is not int or value['sequence'] < previous:
        raise ValueError('Rollback sequence')
    if not now - 900 <= value['issued_at'] <= now + 30:
        raise ValueError('Invalid issuance time')
    if not now + 10 < value['usable_until'] <= min(config['deadline'], value['issued_at'] + 600):
        raise ValueError('Expired or excessive lease')
    keys = {'input_get': config['input_key'], 'results_put': config['result_key'],
            'status_put': config['progress_key'], 'terminal_put': config['status_key'],
            'self_get': config['control_key']}
    if set(value.get('urls', {})) != set(keys):
        raise ValueError('Unexpected URL capabilities')
    for name, key in keys.items():
        url = urllib.parse.urlsplit(value['urls'][name])
        expected = {f"{config['bucket']}.s3.{config['region']}.amazonaws.com": '/' + key,
                    f"s3.{config['region']}.amazonaws.com": '/' + config['bucket'] + '/' + key}
        if (url.scheme != 'https' or url.username or url.password or url.port not in (None, 443)
                or url.hostname not in expected or urllib.parse.unquote(url.path) != expected[url.hostname]
                or not url.query or url.fragment):
            raise ValueError('Unexpected URL origin or object key')
    return value


class Lease:
    def __init__(self, config):
        self.config, self.current = config, None
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def snapshot(self):
        with self.lock:
            return self.current

    def poll(self):
        url, sequence = self.config['initial_url'], -1
        while not self.stop.is_set() and time.time() < self.config['deadline']:
            try:
                with urllib.request.urlopen(url, timeout=15) as response:
                    value = json.loads(response.read(131073))
                validate_control(value, self.config, sequence, time.time())
                with self.lock:
                    self.current = value
                atomic_json(RUNTIME / 'private_lease.json', value)
                url, sequence = value['urls']['self_get'], value['sequence']
            except Exception as exc:
                # Exception text may contain a signed URL; retain its type only.
                print(json.dumps({'lease_poll_error_type': type(exc).__name__}), flush=True)
            self.stop.wait(20)

    def guard(self):
        value = self.snapshot()
        if (value is None or time.time() >= min(self.config['deadline'] - 120,
                                               value['usable_until'] - 90)):
            raise TimeoutError('Lease or immutable job deadline requires export now')

    def put(self, key, path, content_type, attempts=3):
        for _ in range(attempts):
            value = self.snapshot()
            if value is None or time.time() >= min(value['usable_until'], self.config['deadline']) - 5:
                return False
            try:
                with Path(path).open('rb') as stream:
                    request = urllib.request.Request(value['urls'][key], data=stream, method='PUT',
                        headers={'Content-Type': content_type, 'Content-Length': str(Path(path).stat().st_size)})
                    timeout = max(1, min(25, value['usable_until'] - time.time() - 5,
                                         self.config['deadline'] - time.time() - 5))
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        response.read(1024)
                return True
            except Exception as exc:
                print(json.dumps({'upload_error_type': type(exc).__name__, 'kind': key}), flush=True)
                self.stop.wait(2)
        return False


def run(command, lease, *, cwd=None, timeout=None):
    lease.guard()
    deadline = time.time() + timeout if timeout else lease.config['deadline']
    child = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    try:
        while child.poll() is None:
            lease.guard()
            if time.time() >= deadline:
                raise TimeoutError('Subprocess time budget exhausted')
            time.sleep(.5)
        if child.returncode:
            raise RuntimeError('Subprocess exit code ' + str(child.returncode))
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def download(lease):
    path = RUNTIME / 'input.tar.gz'
    for _ in range(3):
        lease.guard()
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(lease.snapshot()['urls']['input_get'], timeout=25) as response, \
                    path.with_suffix('.part').open('wb') as stream:
                while True:
                    lease.guard()
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    stream.write(block); digest.update(block)
            if digest.hexdigest() != lease.config['bundle_sha256']:
                raise ValueError('Bundle checksum mismatch')
            os.replace(path.with_suffix('.part'), path)
            return path
        except TimeoutError:
            raise
        except Exception as exc:
            print(json.dumps({'download_error_type': type(exc).__name__}), flush=True)
    raise RuntimeError('Input download failed after refreshed-URL retries')


def unpack(path, config, lease):
    with tarfile.open(path) as archive:
        for member in archive:
            lease.guard()
            if Path(member.name).is_absolute() or '..' in Path(member.name).parts or not (member.isfile() or member.isdir()):
                raise ValueError('Unsafe archive entry')
            archive.extract(member, ROOT / 'payload', filter='data')
    root = ROOT / 'payload' / config['source_root']
    manifest = json.loads((root / 'PAYLOAD_MANIFEST.json').read_text())['files']
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name != 'PAYLOAD_MANIFEST.json'}
    if actual != set(manifest):
        raise ValueError('Payload membership mismatch')
    for name, expected in manifest.items():
        lease.guard()
        with (root / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError('Payload checksum mismatch')
    return root


def training_command(config, output, seconds, run_id=None):
    if run_id is None:
        subset = ['--protocols', 'click', 'text', '--seeds', '0', '1', '2']
    else:
        protocol, arm, backbone, seed = run_id.split('__')
        subset = ['--protocols', protocol, '--seeds', seed[4:], '--arms', arm]
    return [str(PYTHON), '-u', '-m', 'srepair.eval.e6_development', '--objects', 'data/objects',
            '--manifest', 'data/bulk500.json', '--output', str(output),
            '--b-handoff', 'data/b_main_handoff', '--pca', 'data/pca/full_train.npz',
            *subset, '--backbones', 'pointnet2', '--steps', '4000',
            '--text-v2-confirmation', config['text_confirmation'], '--device', 'cpu',
            '--benchmark-steps', '100', '--max-seconds', str(seconds), '--run']


def development_complete(folder, run_id, root):
    """Never equate a benchmark or exit code zero with a completed full run."""
    try:
        status = json.loads((folder / 'status.json').read_text())
        out = folder / 'development' / run_id
        results = json.loads((out / 'results.json').read_text())
        audit = json.loads((out / 'audit.json').read_text())
        cfg = json.loads((out / 'config.json').read_text())
        protocol, arm, _, seed = run_id.split('__')
        experiment = 'E3' if arm == 'sim' else 'E2'
        reference = json.loads((root / 'data/b_main_handoff' / experiment / protocol / arm / seed / 'config.json').read_text())
        changed = {'backbone', 'device', 'output', 'manifest', 'objects', 'pca'}
        inherited = {k: v for k, v in cfg.items() if k not in changed}
        original = {k: v for k, v in reference.items() if k not in changed}
        return (status.get('status') == 'complete' and 'development__' + run_id in status.get('completed', [])
                and results.get('status') == 'complete' and audit.get('updates') == 4000
                and audit.get('test_arrays_read') is False and cfg.get('steps') == 4000
                and cfg.get('protocol') == protocol and cfg.get('seed') == int(seed[4:])
                and cfg.get('backbone') == 'pointnet2'
                and cfg.get('source') == ('sim' if arm == 'sim' else 'real')
                and cfg.get('dino') == ('pca64' if arm == 'b_dino' else 'none')
                and inherited == original
                and (out / 'checkpoint.pt').is_file() and (out / 'checkpoint.pt').stat().st_size > 0)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_selection(config, root, lease, training_deadline):
    """One existing-runner CLI per remaining ID; all blocks share one budget."""
    selection = config['run_selection']
    ids = selection['run_ids']
    allowed = [f'{p}__{a}__pointnet2__seed{s}' for s in (0, 1, 2)
               for p in ('text', 'click') for a in ('b_dino', 'a_no_dino', 'sim')]
    if not ids or len(ids) != len(set(ids)) or ids != [x for x in allowed if x in ids]:
        raise ValueError('Invalid fixed continuation selection')
    output = root / 'outputs/c_e6_aws'
    output.mkdir(parents=True, exist_ok=False)
    status = {'status': 'running', 'mode': 'selection_resume', 'selection_sha256': selection['selection_sha256'],
              'source_job_id': selection['source_job_id'], 'source_plan_sha256': selection['source_plan_sha256'],
              'planned_run_ids': ids, 'completed_run_ids': [], 'completed': [], 'completed_count': 0,
              'unfinished_runs': list(ids), 'training_deadline': training_deadline,
              'test_evaluated': False, 'blocks': []}

    def save():
        status['completed_count'] = len(status['completed_run_ids'])
        status['unfinished_runs'] = [x for x in ids if x not in status['completed_run_ids']]
        atomic_json(output / 'status.json', status)

    save()
    for index, run_id in enumerate(ids):
        seconds = int(training_deadline - time.time())
        if seconds <= 120:
            status['status'] = 'budget_blocked'; save(); return False
        folder = output / 'blocks' / f'{index:02d}_{run_id}'
        status.update(current=run_id, current_block_status_file=str(folder / 'status.json'))
        block = {'run_id': run_id, 'output': str(folder), 'status': 'running', 'budget_seconds': seconds}
        status['blocks'].append(block); save()
        error = None
        try:
            run(training_command(config, folder, seconds, run_id), lease, cwd=root, timeout=seconds)
        except Exception as exc:
            error = exc
        complete = development_complete(folder, run_id, root)
        block['status'] = 'complete' if complete else 'incomplete'
        if complete:
            status['completed_run_ids'].append(run_id)
            status['completed'].append('development__' + run_id)
        if error is not None or not complete:
            status['status'] = 'failed' if error else 'budget_blocked'
            if error:
                status['error_type'] = type(error).__name__
            save()
            return False
        save()
    status['status'] = 'complete'; save(); return True


def main(config):
    os.umask(0o077)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    lease = Lease(config)
    phase, error_type, exit_code = 'starting', None, 1
    status_stop = threading.Event()
    status_thread = None
    root = ROOT / 'payload' / config['source_root']
    # Covers cloud/controller loss and an unresponsive final HTTP upload. This
    # is a new dedicated job instance, never a borrowed/shared host.
    watchdog = threading.Timer(max(0, config['deadline'] - time.time()),
                               lambda: subprocess.run(['shutdown', '-P', 'now'], check=False))
    watchdog.daemon = True; watchdog.start()

    def status_loop():
        while not status_stop.is_set():
            status = {'job_id': config['job_id'], 'phase': phase, 'utc_epoch': time.time()}
            source = root / 'outputs/c_e6_aws/status.json'
            if source.is_file():
                try:
                    status['training'] = json.loads(source.read_text())
                    current = status['training'].get('current_block_status_file')
                    if current and Path(current).is_file():
                        status['current_block'] = json.loads(Path(current).read_text())
                except (ValueError, OSError):
                    pass
            atomic_json(RUNTIME / 'progress.json', status)
            lease.put('status_put', RUNTIME / 'progress.json', 'application/json', attempts=1)
            status_stop.wait(30)

    try:
        lease.thread.start()  # Before apt, pip, bundle download or any long work.
        until = min(time.time() + 45, config['deadline'] - 120)
        while lease.snapshot() is None and time.time() < until:
            time.sleep(.5)
        lease.guard()
        status_thread = threading.Thread(target=status_loop, daemon=True); status_thread.start()
        phase = 'bootstrapping'
        os.environ.update(DEBIAN_FRONTEND='noninteractive', OMP_NUM_THREADS='4',
                          MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        if sys.version_info[:2] != (3, 12) or config['compute'] != 'cpu':
            raise RuntimeError('Renewable bootstrap requires explicit CPU on Ubuntu Python 3.12')
        run(['apt-get', 'update', '-qq'], lease)
        run(['apt-get', 'install', '-y', '-qq', 'python3-venv', 'ca-certificates'], lease)
        run([sys.executable, '-m', 'venv', str(ROOT / 'venv')], lease)
        run([str(PYTHON), '-m', 'pip', 'install', '--disable-pip-version-check', 'torch==2.5.1',
             '--index-url', 'https://download.pytorch.org/whl/cpu'], lease)
        run([str(PYTHON), '-m', 'pip', 'install', '--disable-pip-version-check',
             'numpy==1.26.4', 'scipy==1.14.1'], lease)
        root = unpack(download(lease), config, lease)
        os.environ['PYTHONPATH'] = str(root / 'src')
        check = ("import json,platform,torch,numpy,scipy; "
            "assert torch.__version__.split('+')[0]=='2.5.1' and numpy.__version__=='1.26.4' and scipy.__version__=='1.14.1'; "
            "json.dump(dict(device='cpu',platform=platform.platform(),torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__),open('runtime/hardware.json','w'))")
        run([str(PYTHON), '-c', check], lease, cwd=ROOT)
        phase = 'training'
        training_deadline = min(time.time() + 7200, config['deadline'] - 150)
        seconds = int(training_deadline - time.time())
        if seconds <= 120:
            raise TimeoutError('Setup consumed the fixed job budget')
        if config.get('run_selection'):
            completed = run_selection(config, root, lease, training_deadline)
            exit_code = 0 if completed else 3
            if not completed:
                error_type = 'SelectionIncomplete'
        else:
            run(training_command(config, 'outputs/c_e6_aws', seconds), lease, cwd=root, timeout=seconds)
            exit_code = 0
    except Exception as exc:
        error_type = type(exc).__name__
        print(json.dumps({'job_error_type': error_type}), flush=True)
    finally:
        # Stop/join heartbeat before terminal status; keep lease renewal alive.
        status_stop.set()
        if status_thread:
            status_thread.join(timeout=35)
        terminal = {'job_id': config['job_id'], 'phase': 'finished', 'exit_code': exit_code,
                    'error_type': error_type, 'results_uploaded': False, 'utc_epoch': time.time()}
        atomic_json(RUNTIME / 'terminal.json', terminal)
        try:
            with tarfile.open(RUNTIME / 'results.tar.gz', 'w:gz') as archive:
                for name in ('terminal.json', 'runner.log', 'hardware.json', 'progress.json'):
                    if (RUNTIME / name).is_file():
                        archive.add(RUNTIME / name, arcname='runtime/' + name)
                if (root / 'outputs').exists():
                    archive.add(root / 'outputs', arcname='outputs')
            terminal['results_uploaded'] = lease.put('results_put', RUNTIME / 'results.tar.gz', 'application/gzip')
            atomic_json(RUNTIME / 'terminal.json', terminal)
            lease.put('terminal_put', RUNTIME / 'terminal.json', 'application/json', attempts=2)
        except Exception as exc:
            print(json.dumps({'export_error_type': type(exc).__name__}), flush=True)
        lease.stop.set()
        subprocess.run(['shutdown', '-P', 'now'], check=False)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main(json.loads(Path(sys.argv[1]).read_text())))
