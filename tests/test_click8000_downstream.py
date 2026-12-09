"""Synthetic downstream protocol tests; no real data, model, or cloud access."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

path=Path(__file__).resolve().parents[1]/'scripts/run_c_click8000_downstream.py'
spec=importlib.util.spec_from_file_location('click8000_downstream',path)
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)


class DownstreamTests(unittest.TestCase):
    def cache(self):
        points=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],dtype=np.float32)
        gt=np.array([[False,False,True,True]])
        transforms,_=d.edit_transforms(points)
        return {'toy':({'category':'Chair'},points,gt,np.zeros((1,4),dtype=np.float32),transforms)}

    def test_empty_selection_remains_strict_failure(self):
        seg,edits=d.score_native({'toy':np.zeros((1,4),dtype=np.float32)},.4,self.cache(),edits=True)
        self.assertEqual(seg[0]['metrics']['empty_selection'],1.)
        for rows in edits.values():
            self.assertTrue(rows[0]['evaluation']['valid'])
            self.assertFalse(rows[0]['evaluation']['success'])
            self.assertEqual(rows[0]['evaluation']['completion'],0.)
            self.assertTrue(rows[0]['evaluation']['empty_selection'])

    def test_hard_uses_frozen_threshold_soft_does_not(self):
        scores={'toy':np.array([[.15,.15,.6,.6]],dtype=np.float32)}
        _,low=d.score_native(scores,.2,self.cache(),edits=True)
        _,high=d.score_native(scores,.7,self.cache(),edits=True)
        for op in ('stretch','bend'):
            self.assertEqual(low[op+'/soft'],high[op+'/soft'])
            self.assertTrue(low[op+'/hard'][0]['evaluation']['success'])
            self.assertFalse(high[op+'/hard'][0]['evaluation']['success'])

    def test_partial_independent_audit_cannot_start_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'audit.json'
            for doc in ({'study_complete':False},{'study_complete':True,'test_arrays_read':False,'runs':[]}):
                path.write_text(json.dumps(doc))
                with self.assertRaises(ValueError):d.admitted_new_runs(path,Path(folder))

    def test_old_records_not_mutated_and_deterministic_seeds_collapsed(self):
        cache=self.cache();scores={'toy':np.array([[0,0,1,1]],dtype=np.float32)}
        seg,_=d.score_native(scores,.3,cache,edits=False)
        source=copy.deepcopy(seg)
        by_seed={str(i):copy.deepcopy(seg) for i in range(3)}
        self.assertEqual(list(d.collapse(by_seed,'raw')),['deterministic'])
        self.assertEqual(d.collapse(by_seed,'pointnet2_8000'),by_seed)
        self.assertEqual(source,seg)
        by_seed['1'][0]['metrics']['iou']=.2
        with self.assertRaises(ValueError):d.collapse(by_seed,'raw')


if __name__=='__main__':unittest.main()
