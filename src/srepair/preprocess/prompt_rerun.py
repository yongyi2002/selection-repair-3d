"""Prompt-only reruns with immutable source files and explicit pending simulators.

This module imports no foundation models. An injected adapter enables CPU fixture
checks of the exact lifting/serialization path without downloading any weights.
"""
import copy
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
from .lift import lift_soft_prob

POLICY = 'context__non_enclosing__quality'
PROMPTS = ['raw_prompt_' + protocol + '_' + definition + '.npy'
           for protocol in ('text', 'click') for definition in ('logit', 'vote')]
SAM_HASHES = {
    'vit_b': 'ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912',
    'vit_h': 'a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def file_hashes(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(Path(folder).rglob('*')) if p.is_file()}


def detector_identity(folder, revision, strict=True):
    """Validate trusted HF cache provenance and file ETags; exclude machine caches.

    Local metadata is not a remote signature. Never treat untrusted edited cache
    metadata as independent authentication of a Hugging Face repository.
    """
    folder = Path(folder)
    files = {str(p.relative_to(folder)): p for p in sorted(folder.rglob('*'))
             if p.is_file() and not any(x in ('.cache', '.git') for x in p.relative_to(folder).parts)}
    hashes = {name: sha(path) for name,path in files.items()}
    if strict and not re.fullmatch(r'[0-9a-f]{40}', revision or ''):
        raise ValueError('Full pinned revision required')
    resolved = folder.resolve()
    if resolved.parent.name == 'snapshots':
        if revision != resolved.name:
            raise ValueError('Snapshot path and declared revision disagree')
        return hashes, {'method':'hf_snapshot_directory', 'revision':revision}
    if not strict and revision is None:
        return hashes, {'method':'unverified_legacy','revision':None}
    verified = []
    for name, path in files.items():
        metadata = folder/'.cache/huggingface/download'/(name+'.metadata')
        if not metadata.exists():
            if strict: raise ValueError('Missing HF download metadata: '+name)
            continue
        lines = metadata.read_text().splitlines()
        if len(lines)<3 or lines[0] != revision:
            raise ValueError('HF metadata revision mismatch: '+name)
        etag = lines[1].strip('"')
        if re.fullmatch(r'[0-9a-f]{64}',etag):
            actual = hashes[name]
        elif re.fullmatch(r'[0-9a-f]{40}',etag):
            content = path.read_bytes()
            actual = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        else:
            raise ValueError('Unsupported HF metadata ETag: '+name)
        if actual != etag: raise ValueError('HF metadata ETag/content mismatch: '+name)
        verified.append(name)
    if strict and not verified: raise ValueError('No verified HF local download metadata')
    return hashes, {'method':'hf_local_dir_metadata' if verified else 'unverified_legacy',
                    'revision':revision, 'verified_files':verified}


def model_provenance(detector_path, sam_path, detector_id, revision, sam_type, device, threshold, strict=True):
    detector_path, sam_path = Path(detector_path), Path(sam_path)
    if not detector_path.is_dir():
        raise ValueError('Detector must be a local snapshot directory')
    if strict and not re.fullmatch(r'[0-9a-f]{40}', revision or ''):
        raise ValueError('A full pinned Hugging Face commit revision is required')
    hashes, verification = detector_identity(detector_path, revision, strict)
    if not hashes or not any(n.endswith(('.safetensors', '.bin')) for n in hashes):
        raise ValueError('Detector snapshot has no weights')
    sam_hash = sha(sam_path)
    if strict and sam_type in SAM_HASHES and sam_hash != SAM_HASHES[sam_type]:
        raise ValueError('SAM checkpoint SHA-256 differs from the registered expected value')
    versions = {}
    for name in ('torch', 'transformers', 'numpy', 'scipy', 'segment-anything'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not-installed-as-distribution'
    return {'detector': detector_id, 'detector_revision': revision,
            'detector_files_sha256': hashes, 'detector_revision_verification': verification, 'sam': sam_type, 'sam_sha256': sam_hash,
            'device': device, 'box_threshold': threshold, 'text_threshold': threshold,
            'versions': versions, 'python': platform.python_version()}


def read_queries(path, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError('Frozen query table hash mismatch')
    document = json.loads(Path(path).read_text())
    # This is a proposed input interface, not a change to the shared data schema.
    rows = document.get('queries') if isinstance(document, dict) else document
    if not isinstance(rows, list):
        raise ValueError('Expected a list, or an object containing queries: list')
    result = {}
    for row in rows:
        key = (row['category'], row['annotation_name'])
        text = row['query'].strip().rstrip('. ')
        if key in result or not text:
            raise ValueError('Duplicate key or empty query')
        if row.get('action') == 'review' or row.get('semantics_check') == 'needs_train_preview':
            raise ValueError('Query table contains unresolved review rows')
        result[key] = text
    return result


def object_queries(meta, queries):
    texts = [t['text'] if queries is None else queries[(meta['category'], t['name'])]
             for t in meta['set_targets']]
    normalized = [' '.join(t.casefold().rstrip('. ').split()) for t in texts]
    if len(set(normalized)) != len(normalized):
        raise ValueError('Two set targets share the same normalized query')
    return texts


def infer(source, model, texts, policy):
    meta = json.loads((source/'meta.json').read_text())
    cameras = json.loads((source/'cameras.json').read_text())['views']
    clicks = json.loads((source/'clicks.json').read_text())['instances']
    points = np.load(source/'points.npy', allow_pickle=False)
    vis = np.load(source/'visibility_by_view.npy', allow_pickle=False)
    if vis.shape != (len(cameras), len(points)):
        raise ValueError('Visibility shape does not match cameras/points')
    for record in clicks:
        views = record['views']
        if len(views)!=len(set(views)) or not views or any(v<0 or v>=len(cameras) for v in views):
            raise ValueError('Invalid click view selection')
        if sorted(r['view'] for r in record['per_view'])!=sorted(views):
            raise ValueError('Click per-view records do not match selected views')
    ids = [t['instance_id'] for t in meta['instance_targets']]
    if [c['instance_id'] for c in clicks] != ids:
        raise ValueError('Click target order does not match instance targets')
    acc = {name: np.zeros((len(texts) if '_text_' in name else len(clicks), len(points)), np.float64)
           for name in PROMPTS}
    detections = [{'name':t['name'], 'text':text, 'views':[]}
                  for t, text in zip(meta['set_targets'], texts)]
    predictions = []
    for vi in range(len(cameras)):
        rgb = np.asarray(Image.open(source/'rgb'/f'view_{vi:02d}.png').convert('RGB'))
        model.set_image(rgb)
        for i, text in enumerate(texts):
            prob, record = model.text(text, category=meta['category'], policy=policy)
            detections[i]['views'].append({'view':vi, **record})
            add_map(acc, 'text', i, prob, vi, points, cameras, vis)
        for i, click in enumerate(clicks):
            if vi not in click['views']:
                continue
            record = next(r for r in click['per_view'] if r['view'] == vi)
            coords = np.asarray([c['pixel_xy'] for c in record['clicks']], np.float32)
            prob, prediction = model.segment(clicks=coords)
            add_map(acc, 'click', i, prob, vi, points, cameras, vis)
            predictions.append({'instance_id':click['instance_id'], 'view':vi, **prediction})
    for definition in ('logit', 'vote'):
        acc[f'raw_prompt_text_{definition}.npy'] /= np.maximum(vis.sum(0), 1)
        for i, click in enumerate(clicks):
            acc[f'raw_prompt_click_{definition}.npy'][i] /= np.maximum(vis[click['views']].sum(0), 1)
    return {k:v.astype(np.float32) for k,v in acc.items()}, {'set_targets':detections}, predictions


def add_map(acc, protocol, i, prob, vi, points, cameras, vis):
    if not np.isfinite(prob).all() or np.min(prob) < 0 or np.max(prob) > 1:
        raise ValueError('Invalid probability map')
    acc[f'raw_prompt_{protocol}_logit.npy'][i] += lift_soft_prob({vi:prob}, points, cameras, vis, [vi], 'logit_mean')
    acc[f'raw_prompt_{protocol}_vote.npy'][i] += lift_soft_prob({vi:prob > .5}, points, cameras, vis, [vi], 'vote')


def validate_intermediate(folder):
    """Structural validation only. Does not evaluate held-out semantic quality."""
    meta = json.loads((folder/'meta.json').read_text())
    if meta['simulator'] != 'pending' or meta['training_ready'] is not False:
        raise ValueError('Intermediate data must remain explicitly unready for training')
    if any((folder/f'sim_prompt_{p}.npy').exists() for p in ('text','click')):
        raise ValueError('Canonical simulator files must not exist in the intermediate version')
    for protocol in ('text','click'):
        if not (folder/f'sim_prompt_legacy_{protocol}.npy').is_file():
            raise ValueError('Missing legacy simulator array')
    n = len(np.load(folder/'points.npy', allow_pickle=False))
    for name in PROMPTS:
        a = np.load(folder/name, allow_pickle=False)
        rows = len(meta['set_targets'] if '_text_' in name else meta['instance_targets'])
        if a.shape != (rows,n) or a.dtype != np.float32 or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
            raise ValueError('Invalid prompt array: '+name)
        v = np.load(folder/('feat_vis.npy' if '_text_' in name else 'prompt_vis_click.npy'))
        if np.any(a * (1-v)):
            raise ValueError('Prompt outside visibility: '+name)
    for original, target in meta['source_copy_map'].items():
        if sha(folder/target) != meta['source_files_sha256'][original]:
            raise ValueError('Copied file changed: '+target)
    return True


def rerun_object(source, output, model, config, queries=None, resume=False):
    started = time.perf_counter()
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Source and output trees must be disjoint')
    if json.loads((source/'meta.json').read_text()).get('prompt_version') in ('v2','v1-regression'):
        raise ValueError('Expected an original v1 source, not an intermediate rerun')
    source_hashes = file_hashes(source)
    fingerprint = digest({'config':config, 'source':source_hashes})
    if output.exists():
        if not resume:
            raise FileExistsError(output)
        complete = json.loads((output/'complete.json').read_text())
        if complete['fingerprint'] != fingerprint:
            raise ValueError('Resume refused: source or configuration changed')
        expected = complete['files_sha256']
        actual = file_hashes(output); actual.pop('complete.json', None)
        if actual != expected:
            raise ValueError('Resume refused: output files changed')
        validate_intermediate(output)
        return 'reused'
    stage = output.with_name(output.name+'.partial')
    if stage.exists():
        old = json.loads((stage/'run_identity.json').read_text())
        if not resume or old['fingerprint'] != fingerprint:
            raise ValueError('Partial output exists; matching --resume required')
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    write_json(stage/'run_identity.json', {'fingerprint':fingerprint})
    meta = json.loads((source/'meta.json').read_text())
    texts = object_queries(meta, queries)
    mapping = {}
    changed = set(PROMPTS + ['meta.json','detections.json','quality.json','complete.json','run_identity.json'])
    for name in source_hashes:
        if name in changed:
            continue
        target = name
        if name in ('sim_prompt_text.npy','sim_prompt_click.npy'):
            target = name.replace('sim_prompt_', 'sim_prompt_legacy_')
            if target in source_hashes:
                raise ValueError('Ambiguous legacy simulator source')
        dest = stage/target; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/name, dest); mapping[name] = target
    arrays, detections, predictions = infer(source, model, texts, config['text_policy'])
    for name, array in arrays.items():
        np.save(stage/name, array)
    meta = copy.deepcopy(meta)
    for target,text in zip(meta['set_targets'],texts):
        target['text'] = text
    meta.update({'prompt_version':config['prompt_version'], 'simulator':'pending', 'training_ready':False,
                 'text_policy':config['text_policy'], 'prompt_run_config':config,
                 'source_files_sha256':source_hashes, 'source_copy_map':mapping})
    meta['models'].update({'detector':config['models']['detector'], 'sam':config['models']['sam']})
    write_json(stage/'meta.json',meta)
    write_json(stage/'detections.json',detections)
    write_json(stage/'click_predictions_v2.json',{'instances':predictions})
    validate_intermediate(stage)
    (stage/'run_identity.json').unlink()
    write_json(stage/'complete.json', {'fingerprint':fingerprint,'files_sha256':file_hashes(stage),'processing_seconds':time.perf_counter()-started})
    stage.rename(output)
    return 'completed'
