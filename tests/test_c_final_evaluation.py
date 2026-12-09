"""Final caller authorization/coverage gates; no held-out arrays."""
import copy,json
from pathlib import Path
import pytest
from srepair.edit.c_final_evaluation import design,run,ROWS_PER_TARGET,FROZEN_CHECKPOINTS
ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture
def plan():
 return {'schema':'c_final_edit_registration_v1','scope':'C1_C4_AND_REV4_SIX_CHECKPOINTS','methods':['C1','C2','C3','C4','A','B'],'repair_seeds':[0,1,2],'editing_seeds':[0,1,2],'drags':16,'repaired_thresholds':{'0':.4,'1':.3,'2':.2},'raw_threshold':.1,'C4_recompute':False,'training_tuning_selection':False,'rev5_included':False,'workers':6,'geometry_threads':1,'network_threads':2,'checkpoints':[{'network':n,'editing_seed':s,'sha256':h} for (n,s),h in FROZEN_CHECKPOINTS.items()],'bootstrap':{'draws':5000,'seed':0,'generator':'PCG64','confidence':.95,'unit':'objects_within_category','quantile_method':'linear'},'valid_targets':459,'objects':55,'split':'val','expected_rows':{m:v*459 for m,v in ROWS_PER_TARGET.items()},'output':'/tmp/c-final-unused-output','batch_log':'/tmp/c-final-unused-log','preflight':'/tmp/c-final-unused-preflight','confirmed':False,'A_confirmation':None,'C_confirmation':None,'A_separate_release':None}

def test_registered_full_design(plan):design(plan)
@pytest.mark.parametrize('change',[{'C4_recompute':True},{'rev5_included':True},{'training_tuning_selection':True},{'raw_threshold':.5},{'workers':5},{'methods':['C4','B']},{'repaired_thresholds':{'0':.5,'1':.3,'2':.2}}])
def test_reject_changed_contract(plan,change):
 plan.update(change)
 with pytest.raises(ValueError):design(plan)
def test_reject_checkpoint_substitution(plan):
 plan['checkpoints'][0]['sha256']='0'*64
 with pytest.raises(ValueError):design(plan)
def test_reject_overcounting_objects(plan):
 plan['expected_rows']['C4']*=55
 with pytest.raises(ValueError):design(plan)
def test_no_final_without_release(plan,monkeypatch):
 from srepair.edit import c_final_evaluation as m
 plan.update(split='edit_holdout',objects=60,valid_targets=496,expected_rows={k:v*496 for k,v in ROWS_PER_TARGET.items()})
 for k in m.THREADS:monkeypatch.setenv(k,'1')
 plan['environment']=m.environment()
 monkeypatch.setattr(m,'admission',lambda *args:pytest.fail('Admission before release'))
 with pytest.raises(ValueError,match='not released'):run(plan,Path('/unused'))
def test_original_test_rejected(plan,monkeypatch):
 from srepair.edit import c_final_evaluation as m
 for k in m.THREADS:monkeypatch.setenv(k,'1')
 plan['environment']=m.environment();plan['split']='test'
 with pytest.raises(ValueError,match='Wrong held-out scope'):run(plan,Path('/unused'))
