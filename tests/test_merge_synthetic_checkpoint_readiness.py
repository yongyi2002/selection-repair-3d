import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

path=Path(__file__).resolve().parents[1]/'scripts/merge_synthetic_checkpoint_readiness.py'
spec=importlib.util.spec_from_file_location('merge_synthetic_readiness',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class MergeReadinessTests(unittest.TestCase):
    def row(self,number):
        return {'id':f'text__method{number}__seed0','protocol':'text','method':f'method{number}',
                'seed':'0','updates':4000,'original_checkpoint':f'/fixture/{number}/checkpoint.pt',
                'original_checkpoint_sha256':str(number)*64,'original_conditions':['identity'],'condition_count':1,'status':'path_verified_and_synthetic_forward_complete'}

    def test_merge_append_only_counts_and_keeps_notes(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'merged'
            with patch.object(m,'inspect_batch',side_effect=[([self.row(0)],{'root':'old'}),([self.row(1)],{'root':'new'})]):
                result=m.merge(['old','new'],output,['E1 raw pending'],['Text E7 available'])
            self.assertEqual(result['checkpoint_count'],2)
            self.assertEqual(result['condition_cells'],2)
            self.assertFalse(result['new_inference_performed'])
            self.assertFalse(result['production_registry_frozen'])
            self.assertEqual(result['remaining_coverage'],['E1 raw pending'])
            self.assertIn('/fixture/1/checkpoint.pt',(output/'all_paths.csv').read_text())
            with self.assertRaisesRegex(ValueError,'Output exists'):m.merge([],output,[],[])

    def test_original_pca_missing_or_changed_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cp=root/'checkpoint.pt'
            (root/'pca.npz').write_bytes(b'PCA'); (root/'pca.json').write_text('{}')
            proof={'pca_files_copied_unchanged':{n:m.sha(root/n) for n in ('pca.npz','pca.json')}}
            self.assertEqual(len(m.verify_source_pca(cp,proof)),2)
            (root/'pca.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Original PCA missing or changed'):m.verify_source_pca(cp,proof)
            (root/'pca.npz').unlink()
            with self.assertRaisesRegex(ValueError,'Original PCA missing or changed'):m.verify_source_pca(cp,proof)

    def test_same_original_bytes_under_different_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.row(0);b=self.row(1);b['original_checkpoint_sha256']=a['original_checkpoint_sha256']
            with patch.object(m,'inspect_batch',side_effect=[([a],{}),([b],{})]):
                with self.assertRaisesRegex(ValueError,'Original checkpoint SHA repeated'):
                    m.merge(['old','new'],Path(d)/'merged',[],[])

    def test_all_execution_sources_and_production_logs_rechecked(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'source';source.write_text('frozen')
            log=Path(d)/'production.jsonl';summary={'original_sha256':{str(source):m.sha(source)},'production_log_sha256':{str(log):None}}
            m.verify_immutability(summary)
            source.write_text('changed')
            with self.assertRaisesRegex(ValueError,'Original execution source changed'):m.verify_immutability(summary)
            source.write_text('frozen');log.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Production test log changed'):m.verify_immutability(summary)

    def test_duplicate_source_is_not_counted_as_new_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(m,'inspect_batch',return_value=([self.row(0)],{'root':'same'})):
                with self.assertRaisesRegex(ValueError,'Duplicate run'):m.merge(['old','duplicate'],Path(d)/'merged',[],[])
            self.assertFalse((Path(d)/'merged').exists())

if __name__=='__main__':unittest.main()
