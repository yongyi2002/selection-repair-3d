"""Synthetic geometry tests, with no real object/test-split semantic access."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from srepair.eval.mesh_preview import (
    check_sample_alignment, first_val_chair, interpolation_map, load_normalized_mesh, transfer_weights,
)


class MeshPreviewTests(unittest.TestCase):
    def test_shared_interpolation_preserves_constants_and_exact_samples(self):
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0]])
        vertices = np.array([[0., 0, 0], [.3, .2, 0]])
        indices, coeff, distance = interpolation_map(points, vertices)
        np.testing.assert_allclose(coeff.sum(1), 1)
        np.testing.assert_allclose(transfer_weights(np.full(3, .7), indices, coeff), .7)
        result = transfer_weights([.2, .8, 1.], indices, coeff)
        self.assertAlmostEqual(result[0], .2)
        self.assertTrue(np.all((result >= .2) & (result <= 1)))
        self.assertEqual(distance.shape, (2, 3))

    def test_exact_duplicate_samples_are_averaged(self):
        points = np.array([[0., 0, 0], [0., 0, 0], [1., 0, 0]])
        indices, coeff, _ = interpolation_map(points, [[0., 0, 0]])
        self.assertAlmostEqual(transfer_weights([0., 1, .9], indices, coeff)[0], .5)

    def test_nearest_neighbor_and_small_point_sets(self):
        indices, coeff, _ = interpolation_map([[0., 0, 0]], [[1., 0, 0]], neighbors=3)
        np.testing.assert_array_equal(transfer_weights([.4], indices, coeff), [.4])
        indices, coeff, _ = interpolation_map([[0., 0, 0], [2., 0, 0]], [[1.9, 0, 0]], neighbors=1)
        np.testing.assert_array_equal(transfer_weights([0., 1], indices, coeff), [1.])

    def test_invalid_transfer_data_is_rejected(self):
        for k in [0, 2, True]:
            with self.assertRaises(ValueError):
                interpolation_map([[0., 0, 0]], [[1., 0, 0]], neighbors=k)
        with self.assertRaises(ValueError):
            interpolation_map([[np.nan, 0, 0]], [[1., 0, 0]])
        indices, coeff, _ = interpolation_map([[0., 0, 0]], [[1., 0, 0]])
        for values in [[2.], [np.nan], []]:
            with self.assertRaises(ValueError):
                transfer_weights(values, indices, coeff)
        with self.assertRaises(ValueError):
            transfer_weights([.3], indices, np.zeros_like(coeff))

    def test_case_selection_uses_only_seen_val_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for oid, split, seen, category in [('a', 'test', False, 'Chair'),
                                               ('b', 'train', True, 'Chair'),
                                               ('d', 'val', True, 'Chair'),
                                               ('c', 'val', True, 'Chair')]:
                folder = root / oid; folder.mkdir()
                (folder / 'meta.json').write_text(json.dumps(dict(object_id=oid, split=split, seen=seen, category=category)))
            folder, meta = first_val_chair(root)
            self.assertEqual(folder.name, 'c')
            self.assertEqual(meta['split'], 'val')

    def test_source_hash_and_scene_transforms_are_preserved(self):
        import trimesh

        scene = trimesh.Scene()
        geometry = trimesh.creation.box(extents=[1., 2., 3.])
        transform = trimesh.transformations.rotation_matrix(np.pi / 2, [0., 0., 1.])
        transform[:3, 3] = [4., 5., 6.]
        scene.add_geometry(geometry, node_name='test_node', geom_name='box', transform=transform)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'mesh.glb'; path.write_bytes(scene.export(file_type='glb'))
            meta = {'mesh_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'normalization': {'center': [4., 5., 6.], 'scale': 2.}}
            vertices, faces = load_normalized_mesh(path, meta)
            expected = (trimesh.transform_points(geometry.vertices, transform) - [4, 5, 6]) / 2
            np.testing.assert_allclose(vertices.min(0), expected.min(0))
            np.testing.assert_allclose(vertices.max(0), expected.max(0))
            self.assertEqual(len(faces), len(geometry.faces))
            meta['mesh_sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                load_normalized_mesh(path, meta)

    def test_alignment_check_conditions_tiny_triangles_without_relaxing_tolerance(self):
        vertices = np.array([[.15, -.49, .1], [.1502, -.4901, .1001], [.1501, -.4903, .1004]])
        faces = np.array([[0, 1, 2]])
        points = (np.array([[.2, .3, .5]]) @ vertices).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            np.save(Path(temp) / 'sample_face_ids.npy', np.array([0]))
            result = check_sample_alignment(temp, points, vertices, faces)
            self.assertLess(result['max_sample_to_recorded_face_distance'], 1e-7)
            with self.assertRaises(ValueError):
                check_sample_alignment(temp, points + [0, 0, .1], vertices, faces)


if __name__ == '__main__':
    unittest.main()
