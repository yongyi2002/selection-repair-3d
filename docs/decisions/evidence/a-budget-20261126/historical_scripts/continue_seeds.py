import pathlib,subprocess,os,json,datetime,fcntl,traceback,hashlib
r=pathlib.Path(__file__).resolve().parents[2];out=r/'outputs/training_budget_review';code=r/'work/b_integration_79dfa29';py='/opt/anaconda3/bin/python3'
lock=open(out/'run.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def status(stage,**kw):write(out/'status.json',dict(stage=stage,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw))
reg={'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seeds':[1,2],'steps':[4000,8000],'purpose':'Replicate exploratory seed-0 training-budget comparison. Seed-0 results were already observed.','changes':['seed','steps','output'],'analysis':'Average each object across seeds, then category-stratified paired object bootstrap; report seed variation separately. Report selected thresholds and fixed 0.5. No test reads and no automatic formal configuration change.'}
assert not (out/'ADDITIONAL_SEEDS_REGISTRATION.json').exists(),'Continuation already registered; inspect before restarting'
write(out/'ADDITIONAL_SEEDS_REGISTRATION.json',reg)
base=json.loads((out/'config_4000.json').read_text())
ref=json.loads((out/'click_dino_seed0_4000/audit.json').read_text())
for name,expected in ref['model_code_sha256'].items():assert hashlib.sha256((code/'src/srepair/model'/name).read_bytes()).hexdigest()==expected,name
env=dict(os.environ,PYTHONPATH=str(code/'src'),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
try:
 for seed in (1,2):
  for steps in (4000,8000):
   name=f'click_dino_seed{seed}_{steps}';cfg=dict(base,seed=seed,steps=steps,output=str(out/name));path=out/f'config_seed{seed}_{steps}.json';write(path,cfg)
   status('training',seed=seed,steps=steps)
   with open(out/(name+'.log'),'w') as log:subprocess.run([py,'-m','srepair.model.train','--config',str(path)],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 status('all_three_seeds_complete_analysis_pending')
except Exception as e:
 status('failed',error=str(e));traceback.print_exc();raise
