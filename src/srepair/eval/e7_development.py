"""Frozen E7 click learning curve: nine fresh 4000-update runs on one CPU host.

This is a development/validation study, not a test-set evaluation or a replacement
for the historical E6 p100 runs. The plan and subset PCAs are packaged beforehand.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def registered_ids():
    return [f'click__{subset}__pointnet2__seed{seed}' for seed in range(3)
            for subset in ('p025', 'p050', 'p100')]


def validate_plan(plan, root, *, verify_files=True):
    if (plan.get('schema') != 'c_e7_same_instance_v1'
            or [r['name'] for r in plan.get('runs', [])] != registered_ids()
            or plan.get('test_arrays_included') is not False):
        raise ValueError('Require the frozen nine-run E7 development plan')
    reference = plan['reference_config']
    allowed_changes = {'train_ids', 'pca', 'manifest', 'objects', 'output', 'seed'}
    for item in plan['runs']:
        cfg = item['config']
        if {k:v for k,v in cfg.items() if k not in allowed_changes} != {
                k:v for k,v in reference.items() if k not in allowed_changes}:
            raise ValueError('E7 configuration differs from the historical p100 protocol')
        _, subset, _, seed = item['name'].split('__')
        if (cfg.get('train_ids') != {'file':'data/splits/e7_subsets.json', 'key':subset}
                or cfg.get('seed') != int(seed[4:]) or cfg.get('steps') != 4000
                or cfg.get('device') != 'cpu' or cfg.get('threads') != 4
                or cfg.get('protocol') != 'click' or cfg.get('source') != 'real'
                or cfg.get('dino') != 'pca64' or cfg.get('backbone') != 'pointnet2'
                or cfg.get('parameter_matched') is not False):
            raise ValueError('Wrong subset, training budget, or fixed E7 protocol')
    if verify_files:
        for relative, expected in plan['input_sha256'].items():
            path = Path(relative)
            if path.is_absolute() or '..' in path.parts or sha(root / path) != expected:
                raise ValueError('E7 frozen input mismatch: ' + relative)
        actual = {p.name:sha(p) for p in (root/'src/srepair/model').glob('*.py')}
        if actual != plan['model_code_sha256']:
            raise ValueError('Frozen B model code mismatch')
    return plan


def validate_product(folder, cfg, plan, subset):
    load = lambda name: json.loads((folder/name).read_text())
    audit, result, saved, pca = [load(x) for x in ('audit.json','results.json','config.json','pca.json')]
    expected = plan['subsets'][subset]
    if (saved != cfg or result.get('status') != 'complete'
            or audit.get('updates') != cfg['steps'] or audit.get('test_arrays_read') is not False
            or audit.get('train_ids') != expected['train_ids'] or audit.get('val_ids') != plan['val_ids']
            or audit.get('manifest_sha256') != plan['manifest_sha256']
            or audit.get('model_code_sha256') != plan['model_code_sha256']
            or audit.get('parameters') != 178689 or result.get('parameters') != 178689
            or audit.get('source_counts') != {'real':cfg['steps']*4,'sim':0,'legacy':0}
            or pca.get('pca_sha256') != expected['pca_sha256']
            or sha(folder/'pca.npz') != expected['pca_sha256']
            or not math.isclose(pca.get('feature_scale', 0), expected['feature_scale'], rel_tol=1e-6)
            or not (folder/'checkpoint.pt').is_file()
            or result.get('trace', [{}])[-1].get('step') != cfg['steps']):
        raise ValueError('Incomplete or protocol-mismatched E7 training artifact')
    return result


def execute(plan, root, output, seconds):
    from srepair.model.configuration import ExperimentConfig
    started = time.monotonic()
    deadline = started + seconds
    output.mkdir(parents=True, exist_ok=False)
    (output/'configs').mkdir(); (output/'logs').mkdir()
    status = {'status':'running','planned_run_ids':registered_ids(),'completed':[],
              'completed_count':0,'test_evaluated':False,'same_instance':True,
              'max_seconds':seconds,'purpose':'E7-only new p100 controls; historical E6 unchanged'}
    def save():
        status['unfinished_runs'] = [x for x in registered_ids() if x not in status['completed']]
        status['completed_count'] = len(status['completed'])
        status['elapsed_seconds'] = time.monotonic()-started
        write(output/'status.json',status)
    save()
    benchmark = dict(plan['runs'][2])  # p100 seed0 has the largest training cache.
    benchmark['name'] = 'benchmark_p100_seed0'
    items = [benchmark] + plan['runs']
    estimate = None
    runtime_plan = {**plan, 'runs':[], 'output':str(output), 'max_seconds':seconds}
    try:
        for index,item in enumerate(items):
            remaining = deadline-time.monotonic()
            if index and remaining < 1.2*estimate+60:
                status.update(status='budget_blocked', reason='Measured full-run budget insufficient; steps unchanged')
                break
            if remaining <= 90:
                status.update(status='budget_blocked',reason='Export reserve reached'); break
            cfg = dict(item['config'])
            subset = cfg['train_ids']['key']
            cfg.update(output=str(output/('benchmark' if index==0 else 'development')/item['name']))
            if index == 0:
                cfg.update(steps=100,log_every=50)
            cfg = ExperimentConfig(**cfg).resolved().to_dict()
            config_file = output/'configs'/(item['name']+'.json')
            write(config_file,cfg)
            runtime_plan['runs'].append({'name':item['name'],'stage':'benchmark' if index==0 else 'development',
                'config':cfg,'config_file':str(config_file),'config_sha256':sha(config_file)})
            write(output/'plan.json',runtime_plan)
            status.update(current=item['name'],estimated_full_run_seconds=estimate)
            save()
            command = [sys.executable,'-u','-m','srepair.model.train','--config',str(config_file)]
            wall = time.monotonic()
            with (output/'logs'/(item['name']+'.log')).open('x') as log:
                child = subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
                try:
                    code=child.wait(timeout=remaining-60)
                finally:
                    if child.poll() is None:
                        child.terminate()
                        try: child.wait(timeout=5)
                        except subprocess.TimeoutExpired: child.kill(); child.wait()
            if code:
                raise RuntimeError('Training failed: '+item['name'])
            duration=time.monotonic()-wall
            result=validate_product(Path(cfg['output']),cfg,plan,subset)
            write(output/'logs'/(item['name']+'.runtime.json'),{'wall_seconds':duration,'steps':cfg['steps']})
            if index==0:
                trace=result['trace']; last=trace[-1]
                rate=last['elapsed_seconds']/100
                if len(trace)>1:
                    prev=trace[-2]
                    rate=max(rate,(last['elapsed_seconds']-prev['elapsed_seconds'])/(100-prev['step']))
                estimate=rate*4000+max(0,duration-last['elapsed_seconds'])
                status['benchmark']={'wall_seconds':duration,'estimated_full_run_seconds':estimate,
                                     'estimated_nine_run_seconds':9*estimate,'checkpoint_reused':False}
            else:
                status['completed'].append(item['name'])
                estimate=max(estimate,duration)
            save()
        else:
            status['status']='complete'
    except (TimeoutError,subprocess.TimeoutExpired):
        status.update(status='budget_blocked',reason='Global runtime deadline reached')
    except Exception as exc:
        status.update(status='failed',error_type=type(exc).__name__,reason=str(exc))
        raise
    finally:
        save()
    return status


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('data/e7_plan.json'))
    p.add_argument('--output',type=Path,default=Path('outputs/c_e7_aws'))
    p.add_argument('--max-seconds',type=int,default=6300)
    p.add_argument('--run',action='store_true')
    args=p.parse_args(argv)
    if not 90<args.max_seconds<=6300: p.error('E7 training budget must be 91..6300 seconds')
    root=Path.cwd()
    plan=validate_plan(json.loads(args.plan.read_text()),root)
    if args.run:
        import torch,numpy,scipy
        if torch.__version__!='2.5.1+cpu' or numpy.__version__!='1.26.4' or scipy.__version__!='1.14.1':
            raise RuntimeError('Require the registered p100 CPU dependency versions')
        if execute(plan,root,args.output.resolve(),args.max_seconds)['status']!='complete':
            raise SystemExit(3)
    else:
        print(json.dumps({'status':'validated_not_run','runs':registered_ids(),'test_evaluated':False}))


if __name__=='__main__': main()
