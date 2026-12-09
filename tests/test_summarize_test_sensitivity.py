"""Synthetic JSON records only: criterion boundaries, denominators and entry gates."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from srepair.eval import summarize_test_sensitivity as e5

CONFIG_PATH=e5.ROOT/'configs/final_test/c_e5_candidate.json'


def config():return json.loads(CONFIG_PATH.read_text())


def record(target='0',*,completion=1.,nrmse=0.,background=0.,valid=True,empty=False):
    c=config();ev={'valid':valid,'empty_selection':empty,'completion':completion if valid else None,
        'target_nrmse':nrmse if valid else None,'non_target_rms':background,'object_height':2.,
        'non_target_rms_over_height':background/2.,'thresholds':{k:c['metric_defaults'][k]
        for k in ('completion_range','max_target_nrmse','max_non_target_rms_ratio','min_target_rms_ratio')}}
    ev['success']=e5.success_at(ev,.002,c);ev['failed_non_target_rms']=e5.background_failure(ev,.002)
    return {'object_id':'objectA','category':'Chair','target_id':target,'seen':True,'evaluation':ev}


def receipt():
    doc={'schema':'srepair_identity_test_batch_v1','synthetic_test':True,'condition':'identity','protocols':{},'tasks':[]}
    for p in ('text','click'):
        ts={'raw':.5,'smooth16':.5,'pointsam_mask':.5} if p=='text' else {'raw':.1,'smooth16':.3,'pointsam_mask':.7}
        methods={m:{'kind':'deterministic','seeds':['deterministic'],'thresholds':{'deterministic':t}} for m,t in ts.items()}
        methods['main']={'kind':'learned','seeds':['0','1','2'],'thresholds':{'0':.2,'1':.3,'2':.3}}
        doc['protocols'][p]={'methods':methods,'baseline_thresholds':{m:ts[m] for m in ('raw','smooth16')},
            'comparisons':[{'method':'main','baseline':m} for m in ts]}
        doc['tasks'] += [{'protocol':p,'method':m,'seed':s} for m,v in methods.items() for s in v['seeds']]
    return doc


class E5SensitivityTests(unittest.TestCase):
    def test_candidate_matches_executed_source_and_cannot_authorize_test(self):
        c=config();e5.validator.validate(c)
        with self.assertRaisesRegex(ValueError,'not authorized'):
            e5.validator.require_execution(c,{'synthetic_test':False},'a'*64,synthetic=False)
        changed=copy.deepcopy(c);changed['operators']['bend']['angle_degrees']=30
        with self.assertRaisesRegex(ValueError,'Operator parameters'):e5.validator.validate(changed)
        changed=copy.deepcopy(c);changed['source_sha256']['src/srepair/eval/lbs_edit.py']='0'*64
        with self.assertRaisesRegex(ValueError,'Source changed'):e5.validator.validate(changed)
        signed=copy.deepcopy(c);signed.update(status='frozen',frozen_tag='test-freeze',team_signoff={'A':True,'B':True,'C':True},test_access_authorized=True)
        with self.assertRaisesRegex(ValueError,'Six signed main'):
            e5.validator.require_execution(signed,{'synthetic_test':False},'a'*64,synthetic=False)

    def test_complete_scope_and_frozen_baseline_thresholds(self):
        c=config();r=receipt();e5.batch_api.check_receipt(r,synthetic=True,bootstrap=20);e5.check_scope(r,c)
        changed=copy.deepcopy(r);changed['protocols'].pop('click')
        with self.assertRaisesRegex(ValueError,'both registered protocols'):e5.check_scope(changed,c)
        changed=copy.deepcopy(r);changed['protocols']['click']['methods']['main']['kind']='deterministic'
        with self.assertRaisesRegex(ValueError,'actual learned seeds'):e5.check_scope(changed,c)
        changed=copy.deepcopy(r);changed['protocols']['text']['comparisons'].pop()
        with self.assertRaisesRegex(ValueError,'all three registered'):e5.check_scope(changed,c)
        changed=copy.deepcopy(r);changed['protocols']['click']['methods']['pointsam_mask']['thresholds']['deterministic']=.5
        with self.assertRaisesRegex(ValueError,'Baseline output threshold'):e5.check_scope(changed,c)

    def test_inclusive_boundaries_empty_invalid_and_original_exact(self):
        c=config()
        for completion in (.8,1.2):
            row=record(completion=completion,nrmse=.5,background=.004)
            e5.validate_record(row,c);self.assertTrue(e5.success_at(row['evaluation'],.002,c))
        row=record(background=.00400001);e5.validate_record(row,c)
        self.assertEqual([e5.success_at(row['evaluation'],t,c) for t in c['sensitivity']['background_taus']],[False,True,True,True,True])
        for row in (record(empty=True),record(valid=False)):
            e5.validate_record(row,c);self.assertFalse(any(e5.success_at(row['evaluation'],t,c) for t in c['sensitivity']['background_taus']))
        row=record();row['evaluation']['success']=False
        with self.assertRaisesRegex(ValueError,'recordwise'):e5.validate_record(row,c)

    def test_invalid_denominator_and_undefined_continuous_not_zero_filled(self):
        rows=[record('0'),record('1',valid=False)]
        t=e5.summarize_group({'main':{'0':rows},'raw':{'0':copy.deepcopy(rows)}},
            {'main':'learned','raw':'deterministic'},[{'method':'main','baseline':'raw'}],config(),bootstrap=20,seed=7)
        self.assertEqual(t['continuous_valid_only']['main']['mean']['completion'],1.)
        self.assertEqual(t['continuous_valid_only']['main']['n_targets'],1)
        self.assertEqual(t['sensitivity_all_targets']['main']['mean']['success_0'],.5)
        self.assertEqual(t['sensitivity_valid_only_diagnostic']['main']['mean']['success_0'],1.)
        self.assertEqual(t['sensitivity_all_targets']['main']['n_targets'],2)
        self.assertEqual(t['counts']['main']['0']['invalid'],1)
        with self.assertRaisesRegex(ValueError,'zero-filled'):e5.metric_rows([record(valid=False)],config(),continuous=True)

    def test_seed_average_baseline_collapse_and_population_checks(self):
        main={str(s):[record(completion=v)] for s,v in enumerate((.8,1.,1.2))}
        raw={str(s):[record(completion=.8)] for s in range(3)}
        args=({'main':main,'raw':raw},{'main':'learned','raw':'deterministic'},[{'method':'main','baseline':'raw'}],config())
        t=e5.summarize_group(*args,bootstrap=20,seed=7)
        self.assertEqual(t['continuous_valid_only']['main']['n_seeds'],3)
        self.assertEqual(t['continuous_valid_only']['raw']['n_seeds'],1)
        self.assertAlmostEqual(t['continuous_valid_only']['main']['mean']['completion'],1.)
        self.assertAlmostEqual(t['paired_continuous_valid_only'][0]['mean']['completion'],.2)
        raw['2'][0]['evaluation']['completion']=.9
        with self.assertRaisesRegex(ValueError,'baseline changed'):e5.summarize_group(*args,bootstrap=20,seed=7)
        raw['2']=copy.deepcopy(raw['0']);main['2'].append(record('1'))
        with self.assertRaisesRegex(ValueError,'population differs'):e5.summarize_group(*args,bootstrap=20,seed=7)

    def test_failed_gt_control_rejected(self):
        row=record();e5.check_controls([row],config());row['evaluation']['completion']=.9
        with self.assertRaisesRegex(ValueError,'GT edit control'):e5.check_controls([row],config())

    def test_main_8000_config_is_checked_from_bound_json(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'config.json';c={**config()['scope']['main_configs']['click'],'seed':0,'protocol':'click'}
            c['steps']=c.pop('updates');doc={'config':c,'checkpoint_sha256':'a'*64};p.write_text(json.dumps(doc))
            task={'protocol':'click','seed':'0','learned_binding':{'kind':'b_native_export'}}
            binding={'path':str(p),'sha256':e5.file_sha256(p),'checkpoint_sha256':'a'*64}
            e5.check_main_identity(task,binding,Path(temp),config())
            c['steps']=4000;p.write_text(json.dumps(doc));binding['sha256']=e5.file_sha256(p)
            with self.assertRaisesRegex(ValueError,'Main config differs'):e5.check_main_identity(task,binding,Path(temp),config())

    def test_candidate_and_failed_log_cannot_open_referenced_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'batch.json';p.write_text(json.dumps(receipt()))
            with patch.object(e5.batch_api,'manifest_contract') as manifest,patch.object(e5.batch_api,'read_task') as records,patch.object(e5.run_log,'log_test_run') as log:
                with self.assertRaisesRegex(ValueError,'not authorized'):
                    e5.run(p,CONFIG_PATH,root/'unauthorized','No test permission',synthetic=False)
                manifest.assert_not_called();records.assert_not_called();log.assert_not_called()
            with patch.object(e5.run_log,'log_test_run',side_effect=OSError('cannot log')),patch.object(e5.batch_api,'manifest_contract') as manifest,patch.object(e5.batch_api,'read_task') as records:
                with self.assertRaisesRegex(OSError,'cannot log'):
                    e5.run(p,CONFIG_PATH,root/'synthetic','Synthetic unit fixture',synthetic=True,log_path=root/'synthetic.jsonl',bootstrap=20)
                manifest.assert_not_called();records.assert_not_called()


if __name__=='__main__':unittest.main()
