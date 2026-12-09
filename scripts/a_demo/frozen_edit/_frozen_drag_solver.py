"""Post-freeze exploration on seen val: does selection repair help a drag edit under LBS, ARAP and ASAP?

For each target, a mask defines the handle (selected points, translated by an
offset), the anchors (unselected points farther than a radius from the
selection) and the free ring in between. Each editor is run with the GT mask
(reference) and with raw-prompt and repaired masks. Errors are distances to
the reference, normalized by the drag length, split into GT-target points and
background points. Saved val predictions of the frozen main models are used;
nothing is trained and no test data is read.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

GT = {'text': 'gt_mask_set.npy', 'click': 'gt_mask_instance.npy'}
ARM = {'text': 'B01', 'click': 'B02'}
RAW_THR = {'text': 0.5, 'click': 0.1}


def knn_edges(points, k=8):
    _, idx = cKDTree(points).query(points, k=k + 1)
    pairs = np.stack([np.repeat(np.arange(len(points)), k), idx[:, 1:].reshape(-1)], 1)
    return np.unique(np.sort(pairs, axis=1), axis=0)


class Graph:
    def __init__(self, points, k=8):
        self.p = points
        self.e = knn_edges(points, k)
        i, j = self.e[:, 0], self.e[:, 1]
        n = len(points)
        W = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self.L = (diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
        self.d0 = points[i] - points[j]
        self.len0 = np.zeros(n)
        np.add.at(self.len0, i, (self.d0 ** 2).sum(1))
        np.add.at(self.len0, j, (self.d0 ** 2).sum(1))


def solve(g, handle, anchors, offset, similarity, iterations=20):
    """ARAP (similarity=False) or ASAP (similarity=True) with fixed handle and anchors."""
    n = len(g.p)
    x = g.p.copy()
    x[handle] += offset
    fixed = handle | anchors
    free = np.flatnonzero(~fixed)
    if not len(free):
        return x
    cons = np.flatnonzero(fixed)
    lu = splu(g.L[free][:, free].tocsc())
    rhs_fixed = g.L[free][:, cons] @ x[cons]
    i, j = g.e[:, 0], g.e[:, 1]
    for _ in range(iterations):
        d1 = x[i] - x[j]
        cov = np.zeros((n, 3, 3))
        outer = np.einsum('ea,eb->eab', g.d0, d1)
        np.add.at(cov, i, outer)
        np.add.at(cov, j, outer)
        u, sigma, vt = np.linalg.svd(cov)
        v = vt.transpose(0, 2, 1)
        det = np.linalg.det(v @ u.transpose(0, 2, 1))
        v[det < 0, :, 2] *= -1
        sigma[det < 0, 2] *= -1
        rot = v @ u.transpose(0, 2, 1)
        if similarity:
            scale = np.where(g.len0 > 0, sigma.sum(1) / np.maximum(g.len0, 1e-12), 1.0)
            rot = rot * np.clip(scale, 0.2, 5.0)[:, None, None]
        rhs_e = 0.5 * np.einsum('eab,eb->ea', rot[i] + rot[j], g.d0)
        b = np.zeros((n, 3))
        np.add.at(b, i, rhs_e)
        np.add.at(b, j, -rhs_e)
        rhs = b[free] - rhs_fixed
        x[free] = np.column_stack([lu.solve(rhs[:, c]) for c in range(3)])
    return x


def edit(editor, g, mask, offset, radius):
    if editor == 'lbs':
        return g.p + mask[:, None] * offset
    if not mask.any():
        return g.p.copy()
    dist = cKDTree(g.p[mask]).query(g.p)[0]
    anchors = ~mask & (dist > radius)
    return solve(g, mask, anchors, offset, similarity=(editor == 'asap'))


def errors(out, ref, target, length):
    d = np.linalg.norm(out - ref, axis=1) / length
    rms = lambda m: float(np.sqrt((d[m] ** 2).mean())) if m.any() else 0.0
    return rms(target), rms(~target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--objects', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    registry = json.loads((args.repo / 'docs/seed_registry_b_models.json').read_text())
    editors = ('lbs', 'arap', 'asap')
    directions = {'x': np.array([1.0, 0, 0]), 'y': np.array([0, 1.0, 0])}
    rows = []
    start = time.perf_counter()
    for protocol in ('click', 'text'):
        runs = sorted((r for r in registry if r['arm'] == ARM[protocol]), key=lambda r: r['seed'])
        dirs = [args.repo / r['run'] for r in runs]
        thr = [json.loads((d / 'results.json').read_text())['output_threshold'] for d in dirs]
        oids = sorted(json.loads((dirs[0] / 'val/identity/config.json').read_text())['objects'])
        if args.limit:
            oids = oids[:args.limit]
        for k, oid in enumerate(oids, 1):
            f = args.objects / oid
            meta = json.loads((f / 'meta.json').read_text())
            assert meta['split'] == 'val'
            pts = np.load(f / 'points.npy').astype(float)
            gt = np.load(f / GT[protocol]).astype(bool)
            raw = np.load(f / f'raw_prompt_{protocol}_logit.npy')
            reps = [np.load(d / 'val/identity' / f'{oid}.npy') for d in dirs]
            g = Graph(pts)
            height = pts[:, 1].max() - pts[:, 1].min()
            length, radius = 0.1 * height, 0.15 * height
            for t in range(len(gt)):
                if not gt[t].any():
                    continue
                masks = {'raw': [raw[t] >= RAW_THR[protocol]]}
                masks['repair'] = [rep[t] >= th for rep, th in zip(reps, thr)]
                for dname, direction in directions.items():
                    offset = direction * length
                    for editor in editors:
                        ref = edit(editor, g, gt[t], offset, radius)
                        res = {}
                        for name, ms in masks.items():
                            errs = [errors(edit(editor, g, m, offset, radius), ref, gt[t], length) for m in ms]
                            res[name] = np.mean(errs, axis=0)
                        rows.append(dict(protocol=protocol, object_id=oid, category=meta['category'], target=t,
                                         direction=dname, editor=editor,
                                         raw_target=res['raw'][0], raw_background=res['raw'][1],
                                         repair_target=res['repair'][0], repair_background=res['repair'][1]))
            print(f'[{protocol} {k}/{len(oids)}] {meta["category"]:9s} {oid[:8]} targets={len(gt)} '
                  f'elapsed {time.perf_counter() - start:6.0f}s', flush=True)
            args.output.write_text(json.dumps(rows) + '\n')
    print(f'DONE {len(rows)} rows in {time.perf_counter() - start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
