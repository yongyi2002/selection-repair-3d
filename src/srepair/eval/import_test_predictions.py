"""Logged, checkpoint-bound B test-export to C prediction-bundle conversion.

This does not run inference, select thresholds, or score GT. A frozen plan must
already authorize real test access. Synthetic rehearsal requires a separate log
and matching synthetic markers in the manifest, object metadata and B run log.
Writes OUTPUT/{text|click}; pass its saved threshold explicitly to C evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import torch

from srepair.model.configuration import ExperimentConfig
from srepair.model.experiment import build_model
from .predictions import file_sha256, read_prediction, write_prediction
from .test_access import log_test_access


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def safe_id(value):
    return (isinstance(value, str) and value not in ('', '.', '..')
            and Path(value).name == value and '/' not in value and '\\' not in value)


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def import_predictions(source, objects, manifest, output, checkpoint, expected_checkpoint_sha,
                       test_reason, audit=None, run_log=None, synthetic_test=False):
    source, objects, manifest, output, checkpoint = map(lambda p: Path(p).resolve(),
                                                       (source, objects, manifest, output, checkpoint))
    require(isinstance(test_reason, str) and bool(test_reason.strip()), 'A descriptive --test-reason is required')
    require(digest(expected_checkpoint_sha), '--expected-checkpoint-sha must be a frozen SHA-256')
    audit = Path(audit).resolve() if audit else source.parents[1]/'audit.json'
    source_config = source/'config.json'
    before = {str(p): file_sha256(p) for p in (source_config, audit, manifest, checkpoint)}
    require(before[str(checkpoint)] == expected_checkpoint_sha, 'Checkpoint differs from explicit frozen identity')
    exported, provenance, manifest_doc = read(source_config), read(audit), read(manifest)
    protocol = exported.get('protocol')
    require(protocol in ('text', 'click') and exported.get('split') == 'test'
            and exported.get('transform') == 'identity', 'Require a B identity test export')
    require(exported.get('format_version') == 1 and exported.get('dtype') == 'float32'
            and exported.get('evaluation_source') == 'real', 'Unexpected B export contract')
    require(exported.get('checkpoint_sha256') == expected_checkpoint_sha
            and provenance.get('checkpoint_sha256') == expected_checkpoint_sha,
            'Export or inference audit checkpoint identity mismatch')
    require(provenance.get('split') == 'test' and provenance.get('threshold_refitted') is False
            and provenance.get('pca_refitted') is False, 'Require frozen B test-inference audit')
    source_log = provenance.get('test_log_entry')
    require(isinstance(source_log, dict) and isinstance(source_log.get('reason'), str)
            and bool(source_log['reason'].strip()), 'Missing original B test intent log')
    require(synthetic_test == (manifest_doc.get('synthetic_test') is True)
            and synthetic_test == (source_log.get('extra', {}).get('synthetic_test') is True),
            'Manifest/B audit synthetic markers differ from --synthetic-test')
    config_json = json.dumps(source_log.get('config'), sort_keys=True, separators=(',', ':'), allow_nan=False)
    require(hashlib.sha256(config_json.encode()).hexdigest() == source_log.get('config_sha256'),
            'B logged configuration hash mismatch')
    require(source_log.get('config') == exported.get('config'), 'B log and exported configurations differ')

    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    require(state.get('format_version') == 1, 'Unknown checkpoint format')
    cfg = ExperimentConfig(**state['config'])
    relocatable = {'objects', 'manifest', 'output', 'device'}
    require({k:v for k,v in exported['config'].items() if k not in relocatable}
            == {k:v for k,v in state['config'].items() if k not in relocatable},
            'Export model configuration differs from frozen checkpoint')
    require(cfg.protocol == protocol and state.get('steps_completed') == cfg.steps,
            'Checkpoint protocol/final-step mismatch')
    manifest_hash = before[str(manifest)]
    require(state.get('manifest_sha256') == manifest_hash
            and source_log.get('extra', {}).get('manifest_sha256') == manifest_hash
            and source_log.get('extra', {}).get('checkpoint_sha256') == expected_checkpoint_sha,
            'Frozen checkpoint or B log manifest binding mismatch')
    threshold = exported.get('output_threshold')
    require(type(threshold) in (int, float) and math.isfinite(threshold) and 0 < threshold < 1
            and threshold == state.get('output_threshold') == source_log.get('extra', {}).get('output_threshold')
            and threshold in cfg.output_thresholds, 'Frozen output threshold mismatch')
    model = build_model(cfg)
    model.load_state_dict(state['model'], strict=True)
    require(all(torch.isfinite(v).all().item() for v in state['model'].values()), 'Nonfinite checkpoint tensors')
    del model
    if cfg.dino != 'none':
        pca, pca_meta = checkpoint.parent/'pca.npz', checkpoint.parent/'pca.json'
        before.update({str(p):file_sha256(p) for p in (pca,pca_meta)})
        info = read(pca_meta)
        require(before[str(pca)] == state.get('pca_sha256') == info.get('pca_sha256')
                and info.get('train_ids_sha256') == state.get('train_ids_sha256'), 'PCA checkpoint binding mismatch')
        scale = state.get('dino_feature_scale')
        require(type(scale) in (int,float) and math.isfinite(scale) and scale > 0
                and scale == info.get('feature_scale') == provenance.get('dino_feature_scale'),
                'Frozen DINO scale mismatch')
    else:
        require(state.get('pca_sha256') is None and state.get('dino_feature_scale') is None
                and provenance.get('dino_feature_scale') is None, 'Unexpected no-DINO PCA metadata')

    rows = manifest_doc['objects']
    require(all(safe_id(r.get('object_id')) for r in rows)
            and len({r['object_id'] for r in rows}) == len(rows), 'Unsafe or duplicate manifest object IDs')
    admitted = {r['object_id']:r for r in rows if r.get('split') == 'test'}
    require(admitted and all(type(r.get('seen')) is bool and isinstance(r.get('category'),str)
            and r['category'].strip() for r in admitted.values()), 'Invalid complete test registration')
    entries = exported.get('objects', {})
    require(set(entries) == set(admitted)
            and {p.stem for p in source.glob('*.npy')} == set(admitted), 'Incomplete or extra test predictions')
    target_key = 'set_targets' if protocol == 'text' else 'instance_targets'
    require(exported.get('row_order') == 'meta.json/'+target_key
            and exported.get('point_order') == 'points.npy', 'Point/target order contract mismatch')
    destination = output/protocol
    if destination.exists():
        raise FileExistsError(destination)
    access = log_test_access(objects, test_reason, {
        'entry_point':'srepair.eval.import_test_predictions', 'split':'test', 'protocol':protocol,
        'objects':str(objects), 'source':str(source), 'output':str(output), 'manifest':str(manifest),
        'manifest_sha256':manifest_hash, 'checkpoint':str(checkpoint),
        'expected_checkpoint_sha256':expected_checkpoint_sha, 'output_threshold':threshold,
        'source_config_sha256':before[str(source_config)], 'source_audit_sha256':before[str(audit)],
        'registered_test_objects':{oid:{k:r[k] for k in ('category','seen')} for oid,r in admitted.items()},
    }, log_path=run_log, synthetic=synthetic_test)

    # Only after the durable import intent log may object metadata/array bytes be read.
    input_hashes = provenance.get('files_sha256', {})
    require(isinstance(input_hashes,dict) and input_hashes, 'Missing B inference input hashes')
    required = {'meta.json','points.npy','feat_vis.npy',f'raw_prompt_{protocol}_logit.npy',
                'gt_mask_set.npy' if protocol == 'text' else 'gt_mask_instance.npy'}
    if protocol == 'click': required.add('prompt_vis_click.npy')
    if cfg.dino != 'none': required.add('dino_feat.npy')
    expected_inputs = {oid+'/'+name for oid in admitted for name in required}
    require(set(input_hashes) in (expected_inputs,expected_inputs|{'../status.json'}),
            'B input audit must cover exactly the registered protocol files')
    metadata = {}
    for oid,row in admitted.items():
        folder = objects/oid
        require(folder.resolve().is_relative_to(objects), 'Object path escapes registered root')
        meta = read(folder/'meta.json'); access.validate_meta(meta)
        require(all(meta.get(k)==row.get(k) for k in ('object_id','category','split','seen')),
                'Manifest/object metadata mismatch: '+oid)
        item=entries[oid]
        require(item.get('category')==row['category'] and type(item.get('seen')) is bool
                and item['seen']==row['seen'] and meta.get('prompt_version')==cfg.prompt_version,
                'Export/object category, seen or prompt-version mismatch: '+oid)
        require(meta.get(target_key)==item.get('targets') and bool(meta.get(target_key)),
                'Export/object target order mismatch: '+oid)
        metadata[oid]=meta
    for name, expected in input_hashes.items():
        path = objects.parent/'status.json' if name=='../status.json' else objects/name
        require(digest(expected) and file_sha256(path)==expected,'B audited input hash mismatch: '+name)
        before[str(path)]=expected
    arrays={}
    for oid,meta in metadata.items():
        path=source/(oid+'.npy');item=entries[oid]
        require(digest(item.get('sha256')) and file_sha256(path)==item['sha256'], 'Prediction hash mismatch: '+oid)
        before[str(path)]=item['sha256']
        array=np.load(path,allow_pickle=False)
        shape=(len(meta[target_key]),cfg.points)
        require(item.get('shape')==list(shape) and array.shape==shape and array.dtype==np.float32
                and np.isfinite(array).all() and ((array>=0)&(array<=1)).all(), 'Invalid prediction array: '+oid)
        points=np.load(objects/oid/'points.npy',mmap_mode='r',allow_pickle=False)
        require(points.shape==(cfg.points,3) and np.isfinite(points).all(), 'Invalid original point shape/order: '+oid)
        arrays[oid]=array

    receipt={'format_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
        'split':'test','protocol':protocol,'transform':'identity','synthetic_test':synthetic_test,
        'test_log_entry':access.entry,'source_test_log_entry':source_log,
        'output_threshold':threshold,'threshold_rule':'>=','threshold_retuned':False,'probabilities_modified':False,
        'checkpoint_sha256':expected_checkpoint_sha,'checkpoint_artifact_verified':True,'strict_state_dict_load':True,
        'seed':cfg.seed,'backbone':cfg.backbone,'head':cfg.head,'training_source':cfg.source,
        'pca_sha256':state.get('pca_sha256'),'manifest_sha256':manifest_hash,
        'object_ids':sorted(admitted),'object_groups':{group:sorted(o for o,r in admitted.items() if r['seen'] is seen)
            for group,seen in (('seen',True),('unseen',False))},
        'source':str(source),'source_file_sha256':before,'complete_registered_test_split':True,
        'inference_performed':False,'training_performed':False,'test_evaluated':False,
        'real_test_inputs_read':not synthetic_test,'gt_arrays_loaded':False,'gt_files_hashed':True,
        'claim_scope':'Frozen checkpoint/export/input consistency only; no independent forward replay or training reproduction.'}
    output.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.'+protocol+'-test-import-',dir=output))
    try:
        for oid,scores in arrays.items():
            write_prediction(staging,objects/oid,protocol,scores)
            require(np.array_equal(read_prediction(staging,objects/oid,protocol),scores), 'Bridge changed probabilities')
            sidecar=staging/(oid+'.json');identity=read(sidecar)
            identity.update(frozen_output_threshold=threshold,b_checkpoint_sha256=expected_checkpoint_sha,
                            synthetic_test=synthetic_test,source_prediction_sha256=entries[oid]['sha256'])
            sidecar.write_text(json.dumps(identity,indent=2)+'\n')
        require(all(file_sha256(Path(p))==h for p,h in before.items()), 'Source artifacts changed during import')
        (staging/'import_metadata.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        if destination.exists(): raise FileExistsError(destination)
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging)
        raise
    return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','objects','manifest','output','checkpoint'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--expected-checkpoint-sha',required=True)
    parser.add_argument('--test-reason',required=True)
    parser.add_argument('--audit',type=Path)
    parser.add_argument('--run-log',type=Path)
    parser.add_argument('--synthetic-test',action='store_true')
    result=import_predictions(**vars(parser.parse_args(argv)))
    print(json.dumps({k:result[k] for k in ('protocol','object_ids','output_threshold','synthetic_test','test_evaluated')}))


if __name__=='__main__': main()
