"""Train-calibrated spatial corruption, separate from the unchanged legacy API."""
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

VERSION = 'spatial-empirical-v2.0'
QUANTILES = np.linspace(0, 1, 17)


def seed_for(object_id, protocol, target, seed=20261125):
    return int.from_bytes(hashlib.sha256(f'{seed}/{object_id}/{protocol}/{target}'.encode()).digest()[:8], 'little')


def graph(points):
    n = len(points)
    idx = cKDTree(points).query(points, k=min(16, n))[1]
    idx = np.asarray(idx).reshape(n, -1)
    rows = np.repeat(np.arange(n), idx.shape[1])
    g = coo_matrix((np.ones(idx.size), (rows, idx.ravel())), shape=(n,n)).tocsr()
    return g.maximum(g.T)


def concentration(mask, adjacency):
    ids = np.flatnonzero(mask)
    if not len(ids):
        return 0.0
    _, labels = connected_components(adjacency[ids][:,ids], directed=False)
    return float(np.bincount(labels).max()/len(ids))


def summarize(target, visible, probability, adjacency):
    y, v, p = np.asarray(target,bool), np.asarray(visible,bool), np.asarray(probability)
    pred = p > .5
    fn, fp = y & v & ~pred, ~y & v & pred
    groups = {'tp':y&v&pred, 'fn':fn, 'fp':fp, 'tn':~y&v&~pred}
    return {'fn_rate':float(fn.sum()/max(1,(y&v).sum())),
            'fp_rate':float(fp.sum()/max(1,(~y&v).sum())),
            'fn_concentration':concentration(fn,adjacency),
            'fp_concentration':concentration(fp,adjacency),
            'iou':float((pred&y).sum()/max(1,(pred|y).sum())),
            'empty':bool(not pred.any()),
            'quantiles':{k:np.quantile(p[m],QUANTILES).tolist() if m.any() else None for k,m in groups.items()}}


def fit_records(records):
    """Fail closed on non-training donors; caller supplies provenance separately."""
    result = {'version':VERSION, 'protocols':{}}
    for r in records:
        if r['split'] != 'train' or not r['seen']:
            raise ValueError('Calibration requires seen train objects only')
        objects = result['protocols'].setdefault(r['protocol'],{})
        objects.setdefault(r['object_id'],[]).append(r['summary'])
    for protocol in ('text','click'):
        if len(result['protocols'].get(protocol,{})) < 2:
            raise ValueError('Each protocol needs at least two training objects')
    return result


def choose_template(calibration, protocol, recipient, rng):
    objects = calibration['protocols'][protocol]
    ids = sorted(set(objects)-{recipient})
    if not ids: raise ValueError('No independent donor')
    donor = ids[int(rng.integers(len(ids)))]
    entries = objects[donor]
    return entries[int(rng.integers(len(entries)))], donor


def patch_selection(points, eligible, count, mass, rng, target=None):
    ids = np.flatnonzero(eligible)
    chosen = np.zeros(len(points), bool)
    count = min(max(int(count),0),len(ids))
    if count == 0:return chosen
    if count == len(ids):chosen[ids]=True;return chosen
    k = min(len(ids), max(1,min(8,int(round(1/max(mass,1e-6))))))
    weights = None
    if target is not None and np.any(target):
        distance = cKDTree(points[target]).query(points[ids])[0]
        scale = max(float(np.median(distance)),1e-6)
        weights = np.exp(-distance/scale)+1e-9
        weights /= weights.sum()
    centers = rng.choice(ids,k,replace=False,p=weights)
    distance = np.linalg.norm(points[ids,None,:]-points[centers][None,:,:],axis=-1).min(1)
    chosen[ids[np.argsort(distance,kind='stable')[:count]]] = True
    return chosen


def simulate(points, target, visible, template, rng):
    xyz=np.asarray(points,float); y=np.asarray(target,bool);v=np.asarray(visible,bool)
    if xyz.shape!=(len(y),3) or v.shape!=y.shape:raise ValueError('Shape mismatch')
    if not np.isfinite(xyz).all():raise ValueError('Nonfinite coordinates')
    fn=patch_selection(xyz,y&v,round((y&v).sum()*template['fn_rate']),template['fn_concentration'],rng)
    fp=patch_selection(xyz,~y&v,round((~y&v).sum()*template['fp_rate']),template['fp_concentration'],rng,y&v)
    groups={'tp':y&v&~fn,'fn':fn,'fp':fp,'tn':~y&v&~fp}
    p=np.zeros(len(y),np.float32)
    defaults={'tp':.9,'fn':.1,'fp':.7,'tn':.02}
    field=xyz@rng.normal(size=3)
    for label,mask in groups.items():
        ids=np.flatnonzero(mask)
        if not len(ids):continue
        ids=ids[np.argsort(field[ids],kind='stable')]
        q=template['quantiles'][label]
        values=np.full(len(ids),defaults[label]) if q is None else np.interp((np.arange(len(ids))+.5)/len(ids),QUANTILES,q)
        lo,hi=(np.nextafter(np.float32(.5),np.float32(1)),1.) if label in ('tp','fp') else (0.,.5)
        p[ids]=np.clip(values,lo,hi)
    return p
