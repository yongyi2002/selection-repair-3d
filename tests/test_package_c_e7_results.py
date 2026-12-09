"""Synthetic packaging checks only; no actual training results or dataset access."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/package_c_e7_results.py'
spec=importlib.util.spec_from_file_location('e7_package',SCRIPT)
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(value if isinstance(value,bytes) else p.json_bytes(value))


def fixture(root):
    result=root/'results';runtime=result/'outputs/c_e7_aws';review=root/'review'
    ids=[f'object{i}' for i in range(55)]
    code={'model.py':'a'*64};items=[];runs=[];replays=[]
    for name in p.IDS:
        folder=runtime/'development'/name;subset=name.split('__')[1];seed=int(name[-1])
        cfg=dict(steps=4000,protocol='click',backbone='pointnet2',source='real',dino='pca64',representation='raw',
                 seed=seed,train_ids={'key':subset},device='cpu',threads=4)
        put(folder/'checkpoint.pt',b'fixture-checkpoint-not-loadable')
        put(folder/'pca.npz',b'fixture-pca-not-loadable')
        cp=p.sha(folder/'checkpoint.pt');pc=p.sha(folder/'pca.npz')
        pca={'pca_sha256':pc,'feature_scale':10.0}
        audit=dict(updates=4000,test_arrays_read=False,model_code_sha256=code,val_ids=ids,pca=pca,
                   parameters=178689,train_ids_sha256='b'*64)
        result_doc={'status':'complete','output_threshold':.3}
        hashes={}
        for oid in ids:
            put(folder/f'val/identity/{oid}.npy',b'fixture-native-prediction')
            hashes[oid]=p.sha(folder/f'val/identity/{oid}.npy')
        exported={'objects':{oid:{'sha256':hashes[oid]} for oid in ids},'checkpoint_sha256':cp}
        for relative,value in [('config.json',cfg),('audit.json',audit),('results.json',result_doc),
            ('pca.json',pca),('val/identity/config.json',exported),('val/identity/metrics.json',{})]:put(folder/relative,value)
        put(runtime/f'configs/{name}.json',cfg)
        put(runtime/f'logs/{name}.log',b'finite training completed\n')
        put(runtime/f'logs/{name}.runtime.json',{'steps':4000,'wall_seconds':500})
        items.append({'name':name,'stage':'development','config':cfg,
                      'config_sha256':p.sha(runtime/f'configs/{name}.json')})
        runs.append({'run_id':name,'updates':4000,'file_sha256':{n:p.sha(folder/n) for n in p.RUN_FILES if n not in ('pca.npz','pca.json')},
                     'prediction_sha256':hashes,'checkpoint_state':{'checkpoint_sha256':cp,'pca_sha256':pc}})
        replay={'run_id':name,'strict_checkpoint_load_and_inference':True,'objects':55,'threshold_refitted':False,'pca_refitted':False}
        replays.append(replay)
        for relative in ('audit.json','val/identity/config.json','val/identity/metrics.json','independent_target_deltas.json'):
            put(review/f'replay/{name}'/relative,{})
        put(review/f'replay/{name}/independent_replay_comparison.json',replay)
        put(review/f'logs/{name}.log',b'replay completed\n');put(review/f'logs/{name}.command.json',{})
    put(runtime/'plan.json',{'runs':items})
    put(runtime/'status.json',dict(status='complete',completed=p.IDS,completed_count=9,unfinished_runs=[],test_evaluated=False,same_instance=True))
    summary=dict(schema='c_e7_independent_audit_v1',study_complete=True,completed_full_runs=9,expected_full_runs=9,
                 benchmark_excluded=True,all_nine_checkpoints_replayed=True,test_arrays_read=False,training_repeated=False,
                 runs=runs,replays=replays,provenance=dict(metrics_recomputed_from_gt=True,
                 threshold_grids_independently_recomputed=9,strict_checkpoint_loads=9,replayed_probability_arrays=495,
                 runtime_plan_sha256=p.sha(runtime/'plan.json'),status_sha256=p.sha(runtime/'status.json'),
                 model_code_sha256=code,frozen_plan_sha256='c'*64))
    put(review/'summary.json',summary)
    for name in ('preflight.json','records.json','curve.csv','per_run.csv','paired.csv','REPORT.md'):put(review/name,b'{}')
    put(result/'runtime/hardware.json',{'device':'cpu'})
    # These forbidden artifacts must never be selected by a directory traversal.
    put(runtime/'benchmark/benchmark_p100_seed0/checkpoint.pt',b'excluded-benchmark')
    put(result/'runtime/private_lease.json',{'initial_url':'https://private/?X-Amz-Signature=secret'})
    put(result/'data/objects/secret_test/points.npy',b'excluded-data')
    receipt=root/'receipt.json'
    put(receipt,{'project':'SelectionRepairC-E7','job_id':'a'*32,'instance_id':'i-1234','plan':{'region':'us-east-2'},
                 'bundle':{'e7_plan_sha256':'c'*64},'initial_url':'https://private/?X-Amz-Signature=secret','credentials':{'key':'secret'}})
    return result,review,receipt


class E7PackagingTests(unittest.TestCase):
    def test_complete_bundle_allowlist_and_registered_p100_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);results,review,receipt=fixture(root)
            out=root/'delivery';report=p.package(results,review,receipt,out)
            self.assertEqual(report['full_runs'],9)
            with zipfile.ZipFile(out/'models.zip') as z:
                names=z.namelist();registry=json.loads(z.read('REGISTRY.json'))
                self.assertEqual(sum(n.endswith('checkpoint.pt') for n in names),9)
                self.assertEqual(sum(n.endswith('.npy') for n in names),495)
                self.assertFalse(any('benchmark' in n or 'data/objects' in n for n in names))
                self.assertFalse(registry['e7_p100_replaces_e6'])
                self.assertEqual(sum('E7-only' in r['role'] for r in registry['runs']),3)
            with zipfile.ZipFile(out/'evidence.zip') as z:
                text=z.read('launch_receipt_public.json').decode()
                self.assertNotIn('X-Amz',text);self.assertNotIn('initial_url',text);self.assertNotIn('secret',text)
                self.assertFalse(any('private_lease' in n or n.endswith('.npy') for n in z.namelist()))
            with self.assertRaises(ValueError):p.package(results,review,receipt,out)

    def test_incomplete_audit_rejected_before_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);results,review,receipt=fixture(root)
            summary=p.load(review/'summary.json');summary['all_nine_checkpoints_replayed']=False;put(review/'summary.json',summary)
            with self.assertRaises(ValueError):p.package(results,review,receipt,root/'out')
            self.assertFalse((root/'out').exists())

    def test_native_prediction_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);results,review,receipt=fixture(root)
            put(results/'outputs/c_e7_aws/development'/p.IDS[0]/'val/identity/object0.npy',b'changed')
            with self.assertRaises(ValueError):p.collect(results,review,receipt)

    def test_secret_log_and_symlink_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);results,review,receipt=fixture(root)
            log=results/'outputs/c_e7_aws/logs'/f'{p.IDS[0]}.log'
            put(log,b'https://private/?X-Amz-Signature=do-not-publish')
            with self.assertRaisesRegex(ValueError,'private cloud'):p.collect(results,review,receipt)
            log.unlink();log.symlink_to(receipt)
            with self.assertRaisesRegex(ValueError,'linked'):p.collect(results,review,receipt)

    def test_wrong_receipt_or_signed_value_in_public_field_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt=Path(tmp)/'receipt.json'
            put(receipt,{'project':'SelectionRepairC-E6'})
            with self.assertRaises(ValueError):p.public_receipt(receipt)
            put(receipt,{'project':'SelectionRepairC-E7','job_id':'a'*32,'instance_id':'i-1234',
                         'plan':{'image_name':'https://private/?X-Amz-Credential=do-not-publish'}})
            with self.assertRaises(ValueError):p.public_receipt(receipt)


if __name__=='__main__':unittest.main()
