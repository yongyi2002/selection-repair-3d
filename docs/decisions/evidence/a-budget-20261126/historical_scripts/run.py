import pathlib,subprocess,os,json,datetime,fcntl,traceback
r=pathlib.Path(__file__).resolve().parents[2];out=r/'outputs/training_budget_review';code=r/'work/b_integration_79dfa29';ref=r/'work/training_budget_reference/E6_pointnet2/click/b_dino/seed0';data=r/'outputs/simulator_v21/data';py='/opt/anaconda3/bin/python3'
lock=open(out/'run.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=dict(os.environ,PYTHONPATH=str(code/'src'),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
def status(stage,**kw):
 (out/'status.json').write_text(json.dumps(dict(stage=stage,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw),indent=2)+'\n')
def run(stage,args):
 status(stage)
 with open(out/(stage+'.log'),'w') as log:subprocess.run([py,*args],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
try:
 run('reference_replay',['-m','srepair.model.predict','--checkpoint',str(ref/'checkpoint.pt'),'--output',str(out/'reference_replay'),'--split','val','--objects',str(data/'objects'),'--manifest',str(data/'bulk500.json')])
 for steps in (4000,8000):run('train_'+str(steps),['-m','srepair.model.train','--config',str(out/f'config_{steps}.json')])
 status('training_complete_analysis_pending')
except Exception as e:
 status('failed',error=str(e));traceback.print_exc();raise
