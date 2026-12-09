"""Transfer per-point selection weights to the source mesh, for display only.

Each sampled point records the mesh face it was drawn from
(``sample_face_ids.npy``). Faces are indexed in the order of the merged GLB
scene: meshes and primitives in file order, each instanced by every node that
references it, with world transforms applied. ``check`` below verifies this by
measuring the distance from every point to its recorded face.

Transfer rule:

1. Vertices are welded by position so that UV seams do not break adjacency.
2. A seed vertex belongs to at least one sampled face. Its weight is the mean
   weight of the points sampled on its incident faces.
3. Every other vertex takes the weight of its nearest seed along mesh edges
   (multi-source Dijkstra), within the welded graph. Position welding may join touching source parts.
4. A connected component with no sampled face takes the weight of the nearest
   point in space.

This is a visualization of the point predictions. It is not a mesh
segmentation, and it adds no evaluation result. Boundaries follow the sparse
samples, so small faces near a selection boundary may take either side.
"""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
              5125: np.uint32, 5126: np.float32}
_WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def _read_glb(path):
    data = Path(path).read_bytes()
    if struct.unpack_from('<I', data, 0)[0] != 0x46546C67:
        raise ValueError('Not a binary glTF file')
    offset, gltf, binary = 12, None, None
    while offset < len(data):
        length, kind = struct.unpack_from('<II', data, offset)
        chunk = data[offset + 8: offset + 8 + length]
        if kind == 0x4E4F534A:
            gltf = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + length
    if gltf is None or binary is None:
        raise ValueError('GLB is missing its JSON or binary chunk')
    return gltf, binary


def _accessor(gltf, binary, index):
    acc = gltf['accessors'][index]
    view = gltf['bufferViews'][acc['bufferView']]
    dtype = np.dtype(_COMPONENT[acc['componentType']])
    width = _WIDTH[acc['type']]
    start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = view.get('byteStride', 0) or dtype.itemsize * width
    count = acc['count']
    raw = np.frombuffer(binary, dtype=np.uint8, count=stride * (count - 1) + dtype.itemsize * width, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, dtype.itemsize * width), strides=(stride, 1))
    return np.ascontiguousarray(rows).view(dtype).reshape(count, width)


def _node_matrix(node):
    if 'matrix' in node:
        return np.asarray(node['matrix'], dtype=float).reshape(4, 4).T
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.asarray(node.get('scale', [1, 1, 1]), dtype=float)
    matrix[:3, 3] = node.get('translation', [0, 0, 0])
    return matrix


def load_merged_mesh(path):
    """Return (vertices, faces) of the whole default scene, in world coordinates."""
    gltf, binary = _read_glb(path)
    worlds = {}
    stack = [(n, np.eye(4)) for n in gltf['scenes'][gltf.get('scene', 0)]['nodes']]
    while stack:
        index, parent = stack.pop()
        world = parent @ _node_matrix(gltf['nodes'][index])
        worlds[index] = world
        stack += [(child, world) for child in gltf['nodes'][index].get('children', [])]
    instances = {}
    for index in sorted(worlds):
        if 'mesh' in gltf['nodes'][index]:
            instances.setdefault(gltf['nodes'][index]['mesh'], []).append(index)
    vertices, faces, base = [], [], 0
    for mesh_index, mesh in enumerate(gltf['meshes']):
        for primitive in mesh['primitives']:
            if primitive.get('mode', 4) != 4:
                continue
            positions = _accessor(gltf, binary, primitive['attributes']['POSITION']).astype(float)
            if 'indices' in primitive:
                triangles = _accessor(gltf, binary, primitive['indices']).reshape(-1, 3).astype(np.int64)
            else:
                triangles = np.arange(len(positions)).reshape(-1, 3)
            for node_index in instances.get(mesh_index, []):
                world = worlds[node_index]
                vertices.append(positions @ world[:3, :3].T + world[:3, 3])
                faces.append(triangles + base)
                base += len(positions)
    if not faces:
        raise ValueError('GLB has no triangle geometry')
    return np.concatenate(vertices), np.concatenate(faces)


def _point_face_distance(points, a, b, c):
    ab, ac, ap = b - a, c - a, points - a
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
    denom = d00 * d11 - d01 * d01
    denom = np.where(np.abs(denom) < 1e-20, 1e-20, denom)
    v = np.clip((d11 * d20 - d01 * d21) / denom, 0, 1)
    w = np.clip((d00 * d21 - d01 * d20) / denom, 0, 1)
    total = v + w
    v, w = np.where(total > 1, v / total, v), np.where(total > 1, w / total, w)
    return np.linalg.norm(points - (a + v[:, None] * ab + w[:, None] * ac), axis=1)


def build_transfer(glb_path, folder, tolerance=1e-5):
    """Load one object's mesh and build the point-to-vertex weight transfer.

    Returns a dict ready for JSON: welded vertices and faces in the dataset's
    normalized frame, plus ``seed_ptr``/``seed_points`` (CSR lists of point
    indices for each seed) and ``vertex_seed`` (seed index for each vertex,
    or -1 with ``vertex_point`` giving the nearest point instead).
    """
    folder = Path(folder)
    meta = json.loads((folder / 'meta.json').read_text())
    if hashlib.sha256(Path(glb_path).read_bytes()).hexdigest() != meta['mesh_sha256']:
        raise ValueError('Mesh SHA-256 differs from object metadata')
    vertices, faces = load_merged_mesh(glb_path)
    center = np.asarray(meta['normalization']['center'], dtype=float)
    vertices = (vertices - center) / float(meta['normalization']['scale'])
    points = np.load(folder / 'points.npy', allow_pickle=False).astype(float)
    face_ids = np.load(folder / 'sample_face_ids.npy', allow_pickle=False).astype(np.int64)
    if face_ids.shape != (len(points),) or face_ids.min() < 0 or face_ids.max() >= len(faces):
        raise ValueError('sample_face_ids do not index this mesh')
    distance = _point_face_distance(points, *(vertices[faces[face_ids, k]] for k in range(3)))
    if distance.max() > 1e-4:
        raise ValueError(f'Points do not lie on their recorded faces (max distance {distance.max():.2e})')

    # Weld duplicated vertices so adjacency crosses UV seams.
    keys = np.round(vertices / tolerance).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    welded = vertices[first]
    faces = inverse[faces]

    # Seeds: welded vertices of sampled faces, each with the points on its incident faces.
    pairs = np.unique(np.stack([faces[face_ids].reshape(-1), np.repeat(np.arange(len(points)), 3)], 1), axis=0)
    seed_vertices, seed_start = np.unique(pairs[:, 0], return_index=True)
    seed_ptr = np.append(seed_start, len(pairs))
    seed_points = pairs[:, 1]

    # Nearest seed along mesh edges for every welded vertex.
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
    lengths = np.linalg.norm(welded[edges[:, 0]] - welded[edges[:, 1]], axis=1) + 1e-12
    n = len(welded)
    graph = coo_matrix((lengths, (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    _, _, sources = dijkstra(graph, directed=False, indices=seed_vertices, min_only=True,
                             return_predecessors=True)
    seed_index = np.full(n, -1, dtype=np.int64)
    seed_index[seed_vertices] = np.arange(len(seed_vertices))
    vertex_seed = np.where(sources >= 0, seed_index[np.maximum(sources, 0)], -1)
    vertex_point = np.full(n, -1, dtype=np.int64)
    orphan = vertex_seed < 0
    if orphan.any():
        vertex_point[orphan] = cKDTree(points).query(welded[orphan])[1]
    return {'vertices': welded.astype(np.float32), 'faces': faces.astype(np.int32),
            'seed_ptr': seed_ptr.astype(np.int32), 'seed_points': seed_points.astype(np.int32),
            'vertex_seed': vertex_seed.astype(np.int32), 'vertex_point': vertex_point.astype(np.int32),
            'stats': {'source_faces': int(len(faces)), 'welded_vertices': int(n),
                      'sampled_faces': int(len(np.unique(face_ids))), 'seed_vertices': int(len(seed_vertices)),
                      'vertices_from_nearest_point': int(orphan.sum()),
                      'max_point_face_distance': float(distance.max())}}


def vertex_weights(transfer, point_weights):
    """Python reference of the browser rule: mean over seed points, then copy to vertices."""
    w = np.asarray(point_weights, dtype=float)
    ptr, idx = transfer['seed_ptr'], transfer['seed_points']
    seed_w = np.add.reduceat(w[idx], ptr[:-1]) / np.diff(ptr)
    vs, vp = transfer['vertex_seed'], transfer['vertex_point']
    return np.where(vs >= 0, seed_w[np.maximum(vs, 0)], w[np.maximum(vp, 0)])


if __name__ == '__main__':
    import argparse
    import time
    parser = argparse.ArgumentParser(description='Check point-to-mesh transfer for the demo meshes.')
    parser.add_argument('--objects', type=Path, required=True)
    parser.add_argument('--meshes', type=Path, required=True)
    args = parser.parse_args()
    for glb in sorted(args.meshes.glob('*.glb')):
        start = time.perf_counter()
        transfer = build_transfer(glb, args.objects / glb.stem)
        print(glb.stem[:8], json.dumps(transfer['stats']), f'{time.perf_counter() - start:.2f}s')
