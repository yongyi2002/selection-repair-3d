"""Checks for the display-only point-to-mesh weight transfer, on a tiny synthetic GLB."""
import hashlib
import json
import struct
import tempfile
import unittest
from unittest.mock import patch
import mesh_transfer
from pathlib import Path

import numpy as np

from mesh_transfer import build_transfer, vertex_weights


def write_glb(path, positions, indices):
    """Write one indexed triangle mesh as a minimal GLB with a single node."""
    pos = np.asarray(positions, dtype=np.float32).tobytes()
    idx = np.asarray(indices, dtype=np.uint32).tobytes()
    binary = pos + idx
    binary += b'\0' * (-len(binary) % 4)
    gltf = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
            'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}]}],
            'buffers': [{'byteLength': len(binary)}],
            'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': len(pos)},
                            {'buffer': 0, 'byteOffset': len(pos), 'byteLength': len(idx)}],
            'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': len(positions), 'type': 'VEC3'},
                          {'bufferView': 1, 'componentType': 5125, 'count': len(indices), 'type': 'SCALAR'}]}
    text = json.dumps(gltf).encode()
    text += b' ' * (-len(text) % 4)
    body = struct.pack('<II', len(text), 0x4E4F534A) + text + struct.pack('<II', len(binary), 0x004E4942) + binary
    Path(path).write_bytes(struct.pack('<III', 0x46546C67, 2, 12 + len(body)) + body)


class MeshTransferTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        b = [(x, 0, 0) for x in range(4)]
        t = [(x, 1, 0) for x in range(4)]
        strip = [(b[0], b[1], t[0]), (b[1], t[1], t[0]), (b[1], b[2], t[1]),
                 (b[2], t[2], t[1]), (b[2], b[3], t[2]), (b[3], t[3], t[2])]
        island = [((2.7, 0.7, 5), (2.9, 0.7, 5), (2.8, 0.9, 5))]
        # Every triangle has its own vertex copies, as at UV seams, so welding is required.
        positions = [v for tri in strip + island for v in tri]
        self.glb = root / 'mesh.glb'
        write_glb(self.glb, positions, list(range(len(positions))))
        self.folder = root / 'object'
        self.folder.mkdir()
        points = np.array([[1 / 3, 1 / 3, 0], [0.5, 0.2, 0], [8 / 3, 2 / 3, 0]])
        np.save(self.folder / 'points.npy', points)
        np.save(self.folder / 'sample_face_ids.npy', np.array([0, 0, 5]))
        self.meta = {'mesh_sha256': hashlib.sha256(self.glb.read_bytes()).hexdigest(),
                     'normalization': {'center': [0, 0, 0], 'scale': 1.0}}
        (self.folder / 'meta.json').write_text(json.dumps(self.meta))

    def tearDown(self):
        self.temp.cleanup()

    def test_seeds_paths_and_isolated_parts(self):
        transfer = build_transfer(self.glb, self.folder)
        self.assertEqual(transfer['stats']['welded_vertices'], 11)
        self.assertEqual(transfer['stats']['vertices_from_nearest_point'], 3)
        weights = vertex_weights(transfer, [1.0, 1.0, 0.3])
        vertices = transfer['vertices']
        def at(x, y, z=0):
            return weights[np.flatnonzero(np.all(np.isclose(vertices, (x, y, z)), axis=1))[0]]
        for corner in ((0, 0), (1, 0), (0, 1)):
            self.assertAlmostEqual(at(*corner), 1.0, places=6)
        for corner in ((3, 0), (3, 1), (2, 1)):
            self.assertAlmostEqual(at(*corner), 0.3, places=6)
        for corner in ((2, 0), (1, 1)):
            self.assertIn(round(float(at(*corner)), 6), (1.0, 0.3))
        self.assertTrue(np.allclose(weights[vertices[:, 2] == 5], 0.3))

    def test_shared_edges_are_not_counted_twice(self):
        original = mesh_transfer.dijkstra
        def inspect_graph(graph, **kwargs):
            # Synthetic strip has unit and sqrt(2) edges, independent of
            # the number of incident faces or their winding.
            self.assertTrue(np.all(np.isclose(graph.data, 1.0) | np.isclose(graph.data, 2 ** .5) | (graph.data < .3)))
            return original(graph, **kwargs)
        with patch.object(mesh_transfer, 'dijkstra', side_effect=inspect_graph):
            build_transfer(self.glb, self.folder)

    def test_mismatched_inputs_are_rejected(self):
        np.save(self.folder / 'sample_face_ids.npy', np.array([0, 0, 3]))
        with self.assertRaisesRegex(ValueError, 'do not lie on their recorded faces'):
            build_transfer(self.glb, self.folder)
        (self.folder / 'meta.json').write_text(json.dumps(dict(self.meta, mesh_sha256='0' * 64)))
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            build_transfer(self.glb, self.folder)


if __name__ == '__main__':
    unittest.main()
