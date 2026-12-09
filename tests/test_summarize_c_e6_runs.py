"""Realistic exported-run fixture; no AWS, torch, real training or test data."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location('summarize_c_e6_runs', Path(__file__).parents[1] / 'scripts/summarize_c_e6_runs.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root):
    """One full text/DINO/seed0 run, one 100-step benchmark, 55 objects/239 targets."""
    root = root / 'outputs/c_e6_aws'
    ids = [f'val{i:03}' for i in range(55)]
    name = 'text__b_dino__pointnet2__seed0'
    folder = root / 'development' / name
    cfg = dict(protocol='text', seed=0, backbone='pointnet2', source='real', dino='pca64',
               steps=4000, points=2048, batch_size=4, head='direct', representation='raw',
               parameter_matched=False, bce_weight=1., dice_weight=1., transforms=['identity'],
               output_thresholds=[.1,.2,.3,.4,.5,.6,.7], device='cpu')
    folder.mkdir(parents=True)
    # Deliberately not a loadable checkpoint: the reporter must not claim to load/replay it.
    (folder / 'checkpoint.pt').write_bytes(b'fixture checkpoint bytes; not a trained model')
    np.savez(folder / 'pca.npz', mean=np.zeros(384), components=np.eye(64,384))
    plan = dict(mode='b_main_pca64', test_evaluated=False, device='cpu', manifest_sha256='a'*64,
                train_ids=[f'train{i:03}' for i in range(290)], val_ids=ids,
                pca_sha256=report.sha(folder/'pca.npz'), val_targets={'text':239,'click':460},
                runs=[{'stage':'benchmark','name':name,'config':dict(cfg,steps=100)},
                      {'stage':'development','name':name,'config':cfg}])
    pca = dict(pca_sha256=plan['pca_sha256'],manifest_sha256=plan['manifest_sha256'],train_ids_sha256='b'*64,feature_scale=10.)
    audit = dict(updates=4000, parameters=178689, test_arrays_read=False,
                 manifest_sha256=plan['manifest_sha256'],train_ids=plan['train_ids'],val_ids=ids,
                 train_ids_sha256='b'*64,source_counts={'real':16000,'sim':0,'legacy':0},pca=pca,
                 sample_schedule_sha256='d'*64,
                 train_files_sha256={},val_files_sha256={},model_code_sha256={'experiment.py':'c'*64})
    exported = dict(format_version=1,dtype='float32',split='val',transform='identity',protocol='text',
                    evaluation_source='real',row_order='meta.json/set_targets',point_order='points.npy',
                    checkpoint_sha256=report.sha(folder/'checkpoint.pt'),config=cfg,output_threshold=.5,objects={})
    pred_dir = folder / 'val/identity';pred_dir.mkdir(parents=True)
    metric_rows=[]
    for i,oid in enumerate(ids):
        targets=[{'name':f'part{j}'} for j in range(5 if i<19 else 4)]
        scores=np.full((len(targets),2048),.5,np.float32)
        np.save(pred_dir/(oid+'.npy'),scores)
        category=['Bookcase','Chair','Lamp','Mug','Sofa','Table'][i%6]
        exported['objects'][oid]=dict(category=category,seen=True,shape=list(scores.shape),targets=targets,
                                      sha256=report.sha(pred_dir/(oid+'.npy')))
        metric_rows.extend(dict(object_id=oid,category=category,seen=True,target_index=j,
                                iou=.5,precision=.5,recall=.5) for j in range(len(targets)))
    # Source fixtures exercise actual hashes and target/point-order comparison too.
    inputs = root.parent.parent / 'fixture_inputs'
    manifest_rows = []
    for split in ('train', 'val'):
        for oid in plan[split + '_ids']:
            meta = {'split': split, 'seen': True, 'category': 'Chair'}
            if split == 'val':
                meta.update(category=exported['objects'][oid]['category'], set_targets=exported['objects'][oid]['targets'])
            path = inputs / 'objects' / oid / 'meta.json'
            write(path, meta)
            audit[split + '_files_sha256'][oid + '/meta.json'] = report.sha(path)
            np.save(path.parent / 'points.npy', np.zeros((2048, 3), np.float32))
            audit[split + '_files_sha256'][oid + '/points.npy'] = report.sha(path.parent / 'points.npy')
            manifest_rows.append(dict(object_id=oid, split=split, seen=True))
    write(inputs / 'bulk500.json', {'objects': manifest_rows})
    plan['manifest_sha256'] = audit['manifest_sha256'] = pca['manifest_sha256'] = report.sha(inputs / 'bulk500.json')
    reference = root.parent.parent / 'b_reference/E2/text/b_dino/seed0'
    write(reference / 'audit.json', audit)
    write(reference / 'config.json', dict(cfg, backbone='small'))
    all_metrics=dict(category_macro=dict(iou=.5,precision=.5,recall=.5),n_objects=55,n_targets=239)
    result=dict(status='complete',parameters=178689,elapsed_seconds=810.5,
                trace=[dict(step=4000,loss=.8,elapsed_seconds=770.6)],output_threshold=.5,
                threshold_selection=[dict(threshold=t,seen_val_category_macro_iou=.5 if t==.5 else .4) for t in cfg['output_thresholds']],
                evaluation={'identity':{'all':all_metrics}})
    for path,value in [(root/'plan.json',plan),(folder/'config.json',cfg),(folder/'audit.json',audit),
                       (folder/'results.json',result),(folder/'pca.json',pca),(pred_dir/'config.json',exported),
                       (pred_dir/'metrics.json',{'all':all_metrics,'targets':metric_rows}),
                       (root/'logs'/('development__'+name+'.runtime.json'),{'wall_seconds':824.2})]:
        write(path,value)
    return root,folder


class E6InventoryTest(unittest.TestCase):
    def test_realistic_partial_export_dedup_corruption_and_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp); root,folder=fixture(base/'job1')
            summary=report.summarize([base/'job1'])
            self.assertEqual(summary['completed_full_runs'],1)
            self.assertFalse(summary['study_complete'])
            self.assertEqual(len(summary['excluded_benchmarks']),1)
            self.assertEqual(len(summary['runs']),18)
            row=next(r for r in summary['runs'] if r['status']=='complete_artifacts')
            self.assertEqual(row['prediction_arrays'],55);self.assertEqual(row['targets'],239)
            self.assertEqual(row['category_macro']['iou'],.5)
            self.assertEqual(row['training_trace_seconds'],770.6)
            self.assertEqual(row['completion_evidence']['audit_sha256'],report.sha(folder/'audit.json'))
            self.assertEqual(row['completion_evidence']['results_sha256'],report.sha(folder/'results.json'))
            self.assertFalse(row['checkpoint_state_inspected'])
            self.assertFalse(row['input_verification']['checked_actual_files'])
            self.assertIsNone(summary['groups'][0]['iou_mean'])
            self.assertIn('1/18',report.markdown(summary))
            audited=report.summarize([base/'job1'], objects=base/'job1/fixture_inputs/objects',
                manifest=base/'job1/fixture_inputs/bulk500.json', b_reference=base/'job1/b_reference')
            self.assertEqual(audited['completed_full_runs'],1)
            self.assertTrue(audited['runs'][0]['input_verification']['checked_actual_files'])
            self.assertEqual(audited['runs'][0]['input_verification']['verified_unique_hashes'],690)
            self.assertTrue(audited['runs'][0]['b_reference_comparison']['audit_fields_match'])
            # Input-file iteration must not overwrite the run ID used for log lookup.
            self.assertEqual(audited['runs'][0]['process_wall_seconds'],824.2)
            # Importing the original PCA adds one B-authored provenance key only.
            pca=report.load(folder/'pca.json');audit=report.load(folder/'audit.json')
            pca['source_pca_sha256']=pca['pca_sha256'];audit['pca']=pca
            write(folder/'pca.json',pca);write(folder/'audit.json',audit)
            normalized=report.summarize([base/'job1'],b_reference=base/'job1/b_reference')
            self.assertEqual(normalized['completed_full_runs'],1)
            self.assertEqual(normalized['runs'][0]['b_reference_comparison']['pca_source_provenance']['e6_source_pca_sha256'],pca['pca_sha256'])
            pca['source_pca_sha256']='0'*64;audit['pca']=pca
            write(folder/'pca.json',pca);write(folder/'audit.json',audit)
            self.assertEqual(report.summarize([base/'job1'],b_reference=base/'job1/b_reference')['completed_full_runs'],0)
            pca['source_pca_sha256']=pca['pca_sha256'];audit['pca']=pca
            write(folder/'pca.json',pca);write(folder/'audit.json',audit)
            pca['feature_scale']+=1;audit['pca']=pca
            write(folder/'pca.json',pca);write(folder/'audit.json',audit)
            self.assertEqual(report.summarize([base/'job1'],b_reference=base/'job1/b_reference')['completed_full_runs'],0)
            pca['feature_scale']-=1;audit['pca']=pca
            write(folder/'pca.json',pca);write(folder/'audit.json',audit)
            shutil.copytree(base/'job1',base/'job2')
            duplicate=report.summarize([base/'job1',base/'job2'])
            self.assertEqual(duplicate['completed_full_runs'],1)
            self.assertEqual(duplicate['runs'][0]['equivalent_complete_copies'],2)
            nested=report.summarize([base])
            self.assertEqual(nested['completed_full_runs'],1)
            self.assertEqual(len(nested['plans']),2)
            self.assertEqual(nested['runs'][0]['equivalent_complete_copies'],2)
            # A different complete checkpoint for the same seed is a conflict, never best-score selection.
            second=base/'job2/outputs/c_e6_aws/development'/folder.name
            (second/'checkpoint.pt').write_bytes(b'another complete artifact')
            exported=report.load(second/'val/identity/config.json')
            exported['checkpoint_sha256']=report.sha(second/'checkpoint.pt')
            write(second/'val/identity/config.json',exported)
            conflicting=report.summarize([base/'job1',base/'job2'])
            self.assertEqual(conflicting['completed_full_runs'],0)
            self.assertEqual(conflicting['runs'][0]['status'],'conflicting_complete_artifacts')
            # Real file mutation must fail even when shape and probability range remain valid.
            np.save(folder/'val/identity/val000.npy',np.full((5,2048),.6,np.float32))
            broken=report.summarize([base/'job1'])
            self.assertEqual(broken['completed_full_runs'],0)
            self.assertIn('Probability SHA mismatch',broken['runs'][0]['candidates'][0]['errors'][0])
            # CLI writes only new reports, preserving inputs and refusing overwrite.
            report.main([str(base/'job2'),'--json',str(base/'out.json'),'--markdown',str(base/'out.md')])
            with self.assertRaises(ValueError):
                report.main([str(base/'job2'),'--json',str(base/'out.json'),'--markdown',str(base/'out.md')])


if __name__=='__main__':
    unittest.main()
