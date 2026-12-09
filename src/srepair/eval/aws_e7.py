"""Read-only-by-default E7 CloudShell controller, reusing audited E6 lease transport.

One dedicated c6i.xlarge / CPU / x86 instance, nine fresh runs, immutable two-hour
deadline. Explicit launch needs a frozen bundle, historical AMI, and <= USD1 new
budget. This is an operational limit, not an AWS billing guarantee; monitor to
stopped and remove retained EBS/S3 after retrieving and verifying the artifacts.
"""
from __future__ import annotations
import argparse
import base64
import json
from pathlib import Path
import re
import tarfile
import zlib

from srepair.eval import aws_e6 as base
from srepair.eval.e7_development import validate_plan

MAX_MINUTES=120
TRAIN_SECONDS=6300
BUDGET_CAP=1.0


def worker_source():
    """Adapt only the existing worker's training entry point and output location.

    The renewal, deadline watchdog, URL checks, process cleanup, package checks,
    CPU install/version pins, and final export remain the audited E6 code.
    """
    source=Path(base.__file__).with_name('aws_lease_agent.py').read_text()
    start=source.index('def training_command(')
    end=source.index('\ndef development_complete(',start)
    replacement='''def training_command(config, output, seconds, run_id=None):
    if run_id is not None or config.get('run_selection'):
        raise ValueError('E7 uses the complete immutable nine-run plan')
    return [str(PYTHON), '-u', '-m', 'srepair.eval.e7_development',
            '--plan', 'data/e7_plan.json', '--output', str(output),
            '--max-seconds', str(min(6300, seconds)), '--run']

'''
    source=source[:start]+replacement+source[end:]
    source=source.replace('outputs/c_e6_aws','outputs/c_e7_aws')
    anchor='training_deadline = min(time.time() + 7200, config[\'deadline\'] - 150)'
    if source.count(anchor)!=1: raise ValueError('Audited worker timing anchor changed')
    source=source.replace(anchor,'training_deadline = min(time.time() + 6300, config[\'deadline\'] - 150)')
    return source.encode()


def renewable_user_data(control,state,artifact):
    if state.get('run_selection'): raise ValueError('No E6 continuation selection in E7')
    code=base64.b64encode(zlib.compress(worker_source(),9)).decode()
    initial={'job_id':state['job_id'],'bucket':state['bucket'],'region':state['plan']['region'],
        'deadline':state['deadline'],'input_key':'input/bundle.tar.gz','control_key':state['control_key'],
        'result_key':state['result_key'],'progress_key':state['progress_key'],'status_key':state['status_key'],
        'initial_url':control['urls']['self_get'],'bundle_sha256':artifact['sha256'],
        'source_root':artifact['source_root'],'compute':'cpu'}
    blob=base64.b64encode(json.dumps(initial).encode()).decode()
    script=f'''#!/bin/bash
set -eu
umask 077
mkdir -p /opt/selection-repair-c/runtime
cd /opt/selection-repair-c
exec >>runtime/runner.log 2>&1
shutdown -P +120
python3 - <<'PY'
import base64,zlib
from pathlib import Path
Path('runtime/lease_agent.py').write_bytes(zlib.decompress(base64.b64decode('{code}')))
Path('runtime/initial.json').write_bytes(base64.b64decode('{blob}'))
PY
python3 runtime/lease_agent.py runtime/initial.json
'''
    if len(script.encode())>16384: raise ValueError('EC2 user data exceeds 16KiB')
    return script


_base_validate_bundle=base.validate_bundle
def validate_bundle(path):
    result=_base_validate_bundle(path)
    with tarfile.open(path,'r:gz') as archive:
        prefix=result['source_root']
        plan_bytes=archive.extractfile(prefix+'data/e7_plan.json').read()
        plan=json.loads(plan_bytes)
        validate_plan(plan,Path('.'),verify_files=False)
        manifest=json.load(archive.extractfile(prefix+'PAYLOAD_MANIFEST.json'))
        import hashlib
        if (manifest.get('e7_plan_sha256')!=hashlib.sha256(plan_bytes).hexdigest()
                or manifest.get('test_arrays_included') is not False
                or manifest.get('pretrained_weights_included') is not False):
            raise ValueError('Missing frozen E7 payload provenance')
    result.update(e7_plan_sha256=manifest['e7_plan_sha256'],registered_runs=9)
    return result


def configure_transport():
    base.PROJECT='SelectionRepairC-E7'
    base.BUCKET_PREFIX='selection-repair-c-e7-'
    base.INSTANCE_NAME='selection-repair-c-e7'
    base.MAX_MINUTES=MAX_MINUTES
    base.TRAIN_SECONDS=TRAIN_SECONDS
    base.OTHER_COST_RESERVE_USD=.25
    base.renewable_user_data=renewable_user_data
    base.validate_bundle=validate_bundle


def inspect(region,ami,session=None):
    configure_transport()
    session,plan=base.inspect(region,session,compute='cpu',renewable_control=True)
    if not ami or not re.fullmatch(r'ami-[0-9a-f]{8,17}',ami):
        plan['blockers'].append('Historical p100 AMI ID required; latest SSM is not identical-image evidence')
        return session,plan
    images=session.client('ec2').describe_images(ImageIds=[ami],Owners=['099720109477'])['Images']
    if len(images)!=1: raise ValueError('Pinned image not owned by Canonical')
    image=images[0]
    disks=[x for x in image.get('BlockDeviceMappings',[]) if 'Ebs' in x]
    if (image.get('State')!='available' or image.get('Architecture')!='x86_64'
            or image.get('ProductCodes') or 'ubuntu-noble-24.04' not in image.get('Name','')
            or len(disks)!=1 or disks[0]['DeviceName']!=image['RootDeviceName']
            or disks[0]['Ebs']['VolumeSize']>30):
        raise ValueError('Pinned image does not match the registered Ubuntu24.04 CPU/root-disk contract')
    plan.update(ami=ami,image_name=image['Name'],ami_owner=image['OwnerId'],
        root_device=image['RootDeviceName'],root_volume_gb=30,pinned_historical_ami=True,
        study='E7 nine-run same-new-instance click learning curve',budget_cap_usd=BUDGET_CAP,
        software={'torch':'2.5.1+cpu','numpy':'1.26.4','scipy':'1.14.1','python':'3.12','threads':4})
    plan['estimated_run_and_24h_storage_usd']=(plan['hourly_compute_usd']*2
        +30*plan['gp3_gb_month_usd']*24/730+.25)
    if plan['estimated_run_and_24h_storage_usd']>BUDGET_CAP:
        plan['blockers'].append('Current price plus storage/other reserve exceeds E7 USD1 cap')
    return session,plan


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--region',default='us-east-2')
    p.add_argument('--ami',help='Exact historical p100 Canonical AMI ID')
    p.add_argument('--plan',type=Path,default=Path('c_e7_aws_plan.json'))
    p.add_argument('--state',type=Path,default=Path('c_e7_aws_state.json'))
    p.add_argument('--bundle',type=Path)
    p.add_argument('--budget-usd',type=float)
    action=p.add_mutually_exclusive_group()
    action.add_argument('--launch',action='store_true');action.add_argument('--status',action='store_true')
    args=p.parse_args(argv)
    configure_transport()
    if args.status:
        state=json.loads(args.state.read_text())
        if state.get('project')!='SelectionRepairC-E7': raise ValueError('Wrong project state')
        print(json.dumps(base.status(args.state),indent=2));return
    if args.launch and (args.bundle is None or args.budget_usd is None or not 0<args.budget_usd<=BUDGET_CAP):
        p.error('Launch requires --bundle and explicit --budget-usd <= 1')
    session,plan=inspect(args.region,args.ami)
    base._write(args.plan,plan)
    print(json.dumps(plan,indent=2))
    if args.launch:
        state=base.launch(session,plan,args.bundle,args.state,args.budget_usd)
        print(json.dumps({'instance_id':state['instance_id'],'state':str(args.state),'budget_cap_usd':1}))
        base.control_job(session,args.state)


if __name__=='__main__':main()
