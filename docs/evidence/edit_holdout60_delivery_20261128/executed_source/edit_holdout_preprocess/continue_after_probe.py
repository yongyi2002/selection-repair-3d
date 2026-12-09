from pathlib import Path
import json,time,subprocess,sys,fcntl,hashlib
R=Path(__file__).resolve().parents[2];O=R/'outputs/edit_holdout_preprocess';start=time.monotonic()
while time.monotonic()-start<1800:
 s=json.loads((O/'status.json').read_text()) if (O/'status.json').exists() else {}
 if s.get('stage')=='requested_batch_complete' and s.get('requested')==1:break
 if 'Traceback (most recent call last)' in (O/'run.log').read_text():raise RuntimeError('Probe failed; full preprocessing not started')
 time.sleep(5)
else:raise RuntimeError('Probe timed out; full preprocessing not started')
with (O/'run.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 reports=list((O/'objects').glob('*/processing.json'));assert len(reports)==1
 a=json.loads(reports[0].read_text());p=reports[0].parent
 for n,h in a['files'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
 benchmark={'fixed_object_id':a['object_id'],'wall_seconds':a['wall_seconds'],'geometry_seconds':a['geometry_seconds'],'sam_timings':a['sam_timings'],'dino_seconds':a['dino_seconds'],'projected60_hours':a['wall_seconds']*60/3600,'limitation':'One fixed object, not a reliable category-wide runtime estimate; no semantic scores inspected.'}
 (O/'benchmark.json').write_text(json.dumps(benchmark,indent=2)+'\n')
print('Probe structure and hashes pass; continuing frozen60 with identical configuration.',flush=True)
with (O/'bulk.log').open('w') as log:
 subprocess.run([sys.executable,str(R/'work/edit_holdout_preprocess/run.py'),'--limit','60'],stdout=log,stderr=subprocess.STDOUT,check=True,cwd=R)
print('Frozen60 input preprocessing finished; independent delivery validation remains.',flush=True)
