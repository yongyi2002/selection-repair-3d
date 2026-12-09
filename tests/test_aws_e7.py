"""Offline E7 protocol and execution-boundary tests. No AWS or optimizer calls."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock,patch

from srepair.eval import aws_e7 as cloud
from srepair.eval import e7_development as runner


def fixture_plan():
    cfg=dict(manifest='data/bulk500.json',objects='data/objects',output='unused',
             protocol='click',source='real',representation='raw',dino='pca64',backbone='pointnet2',
             parameter_matched=False,steps=4000,threads=4,device='cpu',seed=0)
    return {'schema':'c_e7_same_instance_v1','test_arrays_included':False,'reference_config':cfg,
        'runs':[{'name':name,'config':dict(cfg,seed=int(name[-1]),
                    train_ids={'file':'data/splits/e7_subsets.json','key':name.split('__')[1]})}
                for name in runner.registered_ids()]}


class E7Tests(unittest.TestCase):
    def setUp(self):
        names=('PROJECT','BUCKET_PREFIX','INSTANCE_NAME','MAX_MINUTES','TRAIN_SECONDS',
               'OTHER_COST_RESERVE_USD','renewable_user_data','validate_bundle')
        self.original={name:getattr(cloud.base,name) for name in names}

    def tearDown(self):
        for name,value in self.original.items():setattr(cloud.base,name,value)

    def test_nine_runs_seed_major_and_complete(self):
        p=fixture_plan()
        self.assertEqual(runner.registered_ids()[:3],[f'click__{x}__pointnet2__seed0' for x in ('p025','p050','p100')])
        self.assertEqual(runner.validate_plan(p,Path('.'),verify_files=False),p)
        for change in ('drop','duplicate','order'):
            bad=copy.deepcopy(p)
            if change=='drop':bad['runs'].pop()
            elif change=='duplicate':bad['runs'][1]=bad['runs'][0]
            else:bad['runs'].reverse()
            with self.assertRaises(ValueError):runner.validate_plan(bad,Path('.'),verify_files=False)

    def test_no_step_or_model_or_thread_substitution(self):
        for key,value in [('steps',100),('threads',8),('device','cuda'),('backbone','small'),('source','sim')]:
            bad=fixture_plan();bad['runs'][0]['config'][key]=value
            with self.assertRaises(ValueError):runner.validate_plan(bad,Path('.'),verify_files=False)
        bad=fixture_plan();bad['runs'][0]['config']['train_ids']['key']='p100'
        with self.assertRaises(ValueError):runner.validate_plan(bad,Path('.'),verify_files=False)

    def test_worker_routes_only_to_e7_and_preserves_cpu_safety(self):
        source=cloud.worker_source().decode();module={'__name__':'test_only'}
        exec(compile(source,'e7_worker','exec'),module)
        command=module['training_command']({},'outputs/c_e7_aws',7000)
        self.assertIn('srepair.eval.e7_development',command)
        self.assertEqual(command[command.index('--max-seconds')+1],'6300')
        with self.assertRaises(ValueError):module['training_command']({},'out',5000,'arbitrary')
        for s in ("torch==2.5.1","numpy==1.26.4","scipy==1.14.1", "OMP_NUM_THREADS='4'",
                  "config['deadline'] - 150", "lease.thread.start()", "os.killpg", "test_or_unused"):
            if s!='test_or_unused':self.assertIn(s,source)
        self.assertLess(source.index('lease.thread.start()'),source.index("run(['apt-get'"))
        self.assertNotIn('outputs/c_e6_aws',source)

    def test_userdata_size_shell_syntax_fixed_two_hours(self):
        state={'job_id':'a'*32,'bucket':'selection-repair-c-e7-fixture','plan':{'region':'us-east-2'},
               'deadline':10000,'control_key':'control/lease.json','result_key':'output/results.tar.gz',
               'progress_key':'output/progress.json','status_key':'output/status.json'}
        artifact={'sha256':'b'*64,'source_root':''}
        source=cloud.renewable_user_data({'urls':{'self_get':'https://example/'+('x'*3000)}},state,artifact)
        self.assertLess(len(source.encode()),16384)
        self.assertIn('shutdown -P +120',source)
        self.assertNotIn('+150',source)
        with tempfile.NamedTemporaryFile(mode='w',suffix='.sh') as f:
            f.write(source);f.flush()
            subprocess.run(['bash','-n',f.name],check=True)

    def test_budget_rejected_before_any_aws_client(self):
        for argv in (['--launch','--budget-usd','2','--bundle','fake'],['--launch','--bundle','fake']):
            with patch.object(cloud,'inspect') as inspect, self.assertRaises(SystemExit):cloud.main(argv)
            inspect.assert_not_called()

    def test_old_project_state_cannot_control_new_job(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'state.json';p.write_text(json.dumps({'project':'SelectionRepairC-E6'}))
            with patch.object(cloud.base,'status') as status,self.assertRaises(ValueError):
                cloud.main(['--status','--state',str(p)])
            status.assert_not_called()

    def test_pinned_image_and_cost_gate(self):
        image={'State':'available','Architecture':'x86_64','Name':'ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-20260101',
               'RootDeviceName':'/dev/sda1','OwnerId':'099720109477','BlockDeviceMappings':[{'DeviceName':'/dev/sda1','Ebs':{'VolumeSize':8}}]}
        baseplan={'blockers':[],'hourly_compute_usd':.17,'gp3_gb_month_usd':.08}
        session=Mock();session.client.return_value.describe_images.return_value={'Images':[image]}
        with patch.object(cloud.base,'inspect',return_value=(session,copy.deepcopy(baseplan))):
            _,p=cloud.inspect('us-east-2','ami-09cdee81def788c75',session)
        self.assertEqual(p['ami'],'ami-09cdee81def788c75')
        self.assertAlmostEqual(p['estimated_run_and_24h_storage_usd'],.34+30*.08*24/730+.25)
        with patch.object(cloud.base,'inspect',return_value=(session,dict(baseplan,hourly_compute_usd=1))):
            _,p=cloud.inspect('us-east-2','ami-09cdee81def788c75',session)
        self.assertTrue(p['blockers'])
        image['OwnerId']='wrong';image['Architecture']='arm64'
        with patch.object(cloud.base,'inspect',return_value=(session,baseplan)),self.assertRaises(ValueError):
            cloud.inspect('us-east-2','ami-09cdee81def788c75',session)

    def test_runner_shares_budget_and_never_counts_benchmark_as_full_run(self):
        for seconds,expected in ((1500,1),(6300,9)):
            clock=[1000.]
            configs=[]
            def fake_process(command,**kwargs):
                cfg=json.loads(Path(command[-1]).read_text());configs.append(cfg)
                clock[0]+=24 if cfg['steps']==100 else 500
                child=Mock();child.wait.return_value=0;child.poll.return_value=0
                return child
            with tempfile.TemporaryDirectory() as folder, \
                 patch.object(runner.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(runner.subprocess,'Popen',side_effect=fake_process), \
                 patch.object(runner,'validate_product',return_value={'trace':[
                     {'step':50,'elapsed_seconds':10},{'step':100,'elapsed_seconds':20}]}):
                status=runner.execute(fixture_plan(),Path.cwd(),Path(folder)/'out',seconds)
            self.assertEqual(status['completed_count'],expected)
            self.assertEqual([cfg['steps'] for cfg in configs],[100]+[4000]*expected)
            self.assertEqual(status['status'],'complete' if expected==9 else 'budget_blocked')
            self.assertEqual(status['completed'],runner.registered_ids()[:expected])


if __name__=='__main__':unittest.main()
