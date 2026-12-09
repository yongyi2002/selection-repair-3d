"""Preview-only mesh LBS from one predetermined seen-validation chair.

This is deliberately separate from quantitative point-cloud evaluation. Sparse
point weights are transferred to mesh vertices with a shared 1NN/3NN rule;
nearby surfaces can therefore contaminate one another. Even the projected GT
point mask is not a ground-truth vertex segmentation. No topology, continuity
or mesh-quality claim follows from the pictures. Source texture is replaced
by selection colors for legibility; geometry and scene transforms are kept.

Example (local mesh already downloaded and SHA-256 checked against metadata):
  python -m srepair.eval.mesh_preview --objects DATA/objects --mesh CHAIR.glb \
    --output outputs/mesh_preview_case \
    --prediction raw=RUN/predictions/raw --prediction smooth16=RUN/predictions/smooth16

Prediction roots contain text/ and click/ bundles. The case is always the first
seen-val Chair by object ID and target row 0, never selected by its outcome.
This module does not download data or open held-out test semantic arrays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .lbs_edit import apply_lbs, bend, stretch
from .predictions import file_sha256, read_prediction


def first_val_chair(objects):
    """Inspect metadata only, then deterministically choose one seen-val chair."""
    rows = []
    for path in sorted(Path(objects).glob('*/meta.json')):
        meta = json.loads(path.read_text())
        if meta['split'] == 'val' and meta['seen'] and meta['category'].lower() == 'chair':
            rows.append((meta['object_id'], path.parent, meta))
    if not rows:
        raise ValueError('No seen-validation chair; do not substitute a test object')
    _, folder, meta = min(rows, key=lambda row: row[0])
    return folder, meta


def load_normalized_mesh(path, meta):
    """Preserve source scene-node transforms and recorded point normalization."""
    import trimesh

    if file_sha256(path) != meta['mesh_sha256']:
        raise ValueError('Source mesh SHA-256 differs from object metadata')
    center = np.asarray(meta['normalization']['center'], dtype=float)
    scale = float(meta['normalization']['scale'])
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid recorded mesh normalization')
    scene = trimesh.load(path, force='scene', process=False)
    parts = []
    # Match the original renderer's geometry order; never drop graph transforms.
    for name, geometry in scene.geometry.items():
        for node in scene.graph.geometry_nodes[name]:
            mesh = geometry.copy()
            transform, _ = scene.graph[node]
            mesh.apply_transform(transform)
            parts.append(mesh)
    if not parts:
        raise ValueError('Source has no mesh geometry')
    merged = trimesh.util.concatenate(parts)
    vertices = (np.asarray(merged.vertices, dtype=float) - center) / scale
    faces = np.asarray(merged.faces, dtype=np.int64)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or not len(faces) or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Invalid normalized mesh')
    return vertices, faces


def interpolation_map(points, vertices, neighbors=3):
    """One shared convex inverse-distance map, computed without any masks.

    Exact coincident samples receive equal weight, and all other samples get
    zero weight at that vertex. Distances use the recorded normalized frame.
    """
    points, vertices = np.asarray(points, dtype=float), np.asarray(vertices, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(points).all() or not np.isfinite(vertices).all()):
        raise ValueError('Expected finite nonempty point and vertex arrays (N,3)')
    if isinstance(neighbors, bool) or neighbors not in (1, 3):
        raise ValueError('Preview supports only 1NN or 3NN transfer')
    count = min(neighbors, len(points))
    distance, indices = cKDTree(points).query(vertices, k=count)
    if count == 1:
        distance, indices = distance[:, None], indices[:, None]
    exact = distance <= 1e-12
    inverse = np.divide(1., distance, out=np.zeros_like(distance), where=~exact)
    coefficients = inverse / np.maximum(inverse.sum(1, keepdims=True), 1e-300)
    has_exact = exact.any(1)
    coefficients[has_exact] = exact[has_exact] / exact[has_exact].sum(1, keepdims=True)
    return indices, coefficients, distance


def transfer_weights(point_weights, indices, coefficients):
    """Apply a precomputed map identically to model and GT point masks."""
    values = np.asarray(point_weights, dtype=float)
    indices, coefficients = np.asarray(indices), np.asarray(coefficients, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))):
        raise ValueError('Point weights must be a finite vector in [0,1]')
    if (indices.ndim != 2 or indices.shape != coefficients.shape or indices.dtype.kind not in 'iu'
            or not indices.size or indices.min() < 0 or indices.max() >= len(values)
            or not np.isfinite(coefficients).all() or (coefficients < 0).any()
            or not np.allclose(coefficients.sum(1), 1, atol=1e-12, rtol=0)):
        raise ValueError('Invalid convex interpolation map')
    return np.clip(np.sum(values[indices] * coefficients, axis=1), 0, 1)


def check_sample_alignment(folder, points, vertices, faces):
    """Use original sampled-face IDs to catch coordinate/scene-order mistakes."""
    import trimesh

    ids = np.load(Path(folder) / 'sample_face_ids.npy', allow_pickle=False)
    if ids.shape != (len(points),) or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= len(faces):
        raise ValueError('Sample-face correspondence is unavailable or invalid')
    triangles = vertices[faces[ids]]
    origins = triangles[:, 0]
    local = triangles - origins[:, None]
    scales = np.linalg.norm(local, axis=2).max(1)
    if (scales <= 0).any():
        raise ValueError('A sampled face is degenerate')
    # Condition each tiny triangle before using trimesh's global numeric tolerances.
    # This does not enlarge the acceptance tolerance in the original coordinates.
    closest = (trimesh.triangles.closest_point(local / scales[:, None, None],
                                              (points - origins) / scales[:, None])
               * scales[:, None] + origins)
    error = np.linalg.norm(closest - points, axis=1)
    if error.max() > 2e-6:
        raise ValueError('Mesh does not align with the recorded sampled points')
    return {'max_sample_to_recorded_face_distance': float(error.max()),
            'mean_sample_to_recorded_face_distance': float(error.mean()),
            'tolerance': 2e-6, 'checked_points': len(points),
            'method': 'per-triangle local conditioning; error in normalized object units'}


def render_mesh(vertices, faces, vertex_weights, camera):
    """Opaque selection-color rasterization using the existing CPU renderer."""
    from srepair.preprocess.render import _raster

    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
    rotation, offset, intrinsics = (np.asarray(camera[k]) for k in ('R', 't', 'K'))
    cp = vertices @ rotation.T + offset
    if np.any(cp[:, 2] <= 0):
        raise ValueError('Preview camera does not enclose all mesh vertices')
    screen = cp[:, :2] / cp[:, 2:] * intrinsics[0, 0] + intrinsics[:2, 2]
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    light = .65 + .35 * np.abs(normals @ (-rotation[2]))
    weight = np.asarray(vertex_weights)[faces].mean(1)
    gray, orange = np.array([155., 168., 181.]), np.array([229., 106., 45.])
    colors = np.round(gray + weight[:, None] * (orange - gray)).clip(0, 255).astype(np.uint8)
    height, width = camera['height'], camera['width']
    depth = np.full((height, width), np.inf)
    face_map = np.full((height, width), -1, np.int32)
    rgb = np.full((height, width, 3), 250, np.uint8)
    _raster(screen, cp[:, 2], faces, np.zeros((len(vertices), 2)),
            np.zeros((1, 1, 3), np.uint8), colors, False, light, 0, depth, face_map, rgb)
    return rgb


def _font(size):
    from PIL import ImageFont

    for path in ('/System/Library/Fonts/Supplemental/Arial.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _figure(path, columns, camera, vertices, faces, title, subtitle):
    from PIL import Image, ImageDraw

    size = camera['width']
    header, row_title, footer = 82, 30, 78
    image = Image.new('RGB', (size * len(columns), header + 2 * (size + row_title) + footer), 'white')
    draw = ImageDraw.Draw(image)
    draw.text((20, 10), title, font=_font(25), fill=(25, 35, 45))
    draw.text((20, 45), subtitle, font=_font(18), fill=(70, 80, 90))
    for index, (name, weight, edited) in enumerate(columns):
        x = index * size
        for row, (mesh_vertices, label) in enumerate(((vertices, 'Selection weights'), (edited, 'After fixed LBS'))):
            y = header + row * (size + row_title)
            draw.text((x + 12, y + 3), name + ' | ' + label, font=_font(17), fill=(30, 40, 50))
            image.paste(Image.fromarray(render_mesh(mesh_vertices, faces, weight, camera)), (x, y + row_title))
    y = image.height - footer + 8
    draw.text((20, y), 'Preview only: all point masks use the same 3NN-to-vertex map and the same operator parameters.',
              font=_font(16), fill=(70, 75, 80))
    draw.text((20, y + 23), 'GT transfer reference is projected from sparse point labels; nearby surfaces can bleed. No topology/continuity claim.',
              font=_font(16), fill=(70, 75, 80))
    draw.text((20, y + 46), 'Orange: high selection weight. Gray: low weight. Source texture replaced by selection colors.',
              font=_font(16), fill=(70, 75, 80))
    image.save(path)


def main(argv=None):
    from .evaluate import edit_transforms
    from srepair.preprocess.render import make_cameras

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objects', type=Path, required=True)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prediction', action='append', required=True, metavar='NAME=DIR')
    parser.add_argument('--image-size', type=int, default=448)
    args = parser.parse_args(argv)
    folder, meta = first_val_chair(args.objects)
    if args.image_size < 128:
        raise ValueError('Preview image must be at least 128 pixels')
    prediction_dirs = {}
    for value in args.prediction:
        name, directory = value.split('=', 1)
        if not name or name in prediction_dirs or name in ('Original', 'GT transfer reference'):
            raise ValueError('Prediction labels must be unique')
        prediction_dirs[name] = Path(directory)
    vertices, faces = load_normalized_mesh(args.mesh, meta)
    points = np.load(folder / 'points.npy', allow_pickle=False)
    alignment = check_sample_alignment(folder, points, vertices, faces)
    indices, coefficients, distance = interpolation_map(points, vertices, neighbors=3)
    _, parameters = edit_transforms(points)
    candidates = {
        'stretch': stretch(vertices, factor=parameters['stretch_factor'], axis=(0, 1, 0), pivot=parameters['pivot']),
        'bend': bend(vertices, angle_degrees=parameters['bend_degrees'], axis=(0, 1, 0),
                     bend_axis=(0, 0, 1), pivot=parameters['pivot'], span=parameters['span']),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'purpose': 'mesh preview only, not quantitative evaluation',
              'selection_rule': 'first seen-val Chair by object_id; target row 0 per protocol',
              'object_id': meta['object_id'], 'category': meta['category'], 'split': meta['split'],
              'source_mesh_sha256': file_sha256(args.mesh), 'normalization': meta['normalization'],
              'point_sha256': file_sha256(folder / 'points.npy'),
              'vertices': len(vertices), 'faces': len(faces), 'alignment': alignment,
              'transfer': {'neighbors': 3, 'weights': 'inverse distance; exact matches averaged',
                           'nearest_distance_mean': float(distance[:, 0].mean()),
                           'nearest_distance_p95': float(np.quantile(distance[:, 0], .95)),
                           'nearest_distance_max': float(distance[:, 0].max())},
              'operator_parameters': parameters, 'protocols': {}, 'test_semantics_read': False,
              'limitations': ['Sparse point-to-vertex transfer may cross nearby surfaces.',
                             'GT transfer is not ground-truth mesh vertex segmentation.',
                             'Mesh connectivity/topology and physical plausibility are not validated.',
                             'Display colors replace source texture.']}
    for protocol in ('text', 'click'):
        targets = meta['set_targets' if protocol == 'text' else 'instance_targets']
        if not targets:
            raise ValueError('Fixed object has no targets for protocol ' + protocol)
        gt_name = 'gt_mask_set.npy' if protocol == 'text' else 'gt_mask_instance.npy'
        target = np.load(folder / gt_name, allow_pickle=False)[0]
        weights = {name: read_prediction(directory / protocol, folder, protocol)[0]
                   for name, directory in prediction_dirs.items()}
        weights['GT transfer reference'] = target.astype(float)
        vertex_weights = {name: transfer_weights(w, indices, coefficients) for name, w in weights.items()}
        states = {op: {name: apply_lbs(vertices, weight, transformed) for name, weight in vertex_weights.items()}
                  for op, transformed in candidates.items()}
        all_vertices = np.concatenate([vertices] + [v for methods in states.values() for v in methods.values()])
        camera = make_cameras(all_vertices, image_size=args.image_size, azimuths=(30,), elevations=(18,), occupancy=.85)[0]
        record = {'target_index': 0, 'target': targets[0], 'gt_sha256': file_sha256(folder / gt_name),
                  'camera': camera, 'figures': [], 'point_weights_sha256': {}}
        for name, directory in prediction_dirs.items():
            record['point_weights_sha256'][name] = file_sha256(directory / protocol / (meta['object_id'] + '.npy'))
        for operation in candidates:
            columns = [('Original', np.zeros(len(vertices)), vertices)]
            columns += [(name, vertex_weights[name], states[operation][name]) for name in weights]
            name = protocol + '_' + operation + '.png'
            _figure(args.output / name, columns, camera, vertices, faces,
                    'Fixed validation chair | ' + protocol + ' | ' + operation,
                    'Target 0: ' + targets[0]['name'] + ' | object ' + meta['object_id'])
            record['figures'].append(name)
        report['protocols'][protocol] = record
    report['code_sha256'] = {'mesh_preview.py': file_sha256(__file__),
                            'lbs_edit.py': file_sha256(Path(__file__).with_name('lbs_edit.py')),
                            'evaluate.py': file_sha256(Path(__file__).with_name('evaluate.py'))}
    (args.output / 'preview_manifest.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'object_id': meta['object_id'], 'vertices': len(vertices), 'faces': len(faces),
                      'alignment': alignment, 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
