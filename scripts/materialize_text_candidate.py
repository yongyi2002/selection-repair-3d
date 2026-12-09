import json,shutil,hashlib,sys,copy
from pathlib import Path
import numpy as np
R=Path.cwd();repo=R/'work/selection-repair-git';sys.path[:0]=[str(repo/'src'),str(repo/'scripts')]
from validate_object import validate
E=R/'outputs/text_repair_exp';S=R/'outputs/scale_cpu/pilot30/objects';O=R/'outputs/scale_cpu_v2';a=json.loads((E/'analysis.json').read_text());k=a['selected_on_tuning'];assert a['eligible_for_integration'] and json.loads((E/'near_collision_audit.json').read_text())['pass']
base=json.loads((R/'outputs/a_handoff_opaque/manifest.json').read_text());items=json.loads((R/'outputs/scale_cpu/pilot_manifest.json').read_text());checks={}
for item in items:
 oid=item['object_id'];out=O/'pilot30/objects'/oid
 if not out.exists():shutil.copytree(S/oid,out)
 manifest=copy.deepcopy(base);manifest.update(text_policy=k,objects=[item],purpose='30-object development pilot',diagnostics=True)
 mp=O/'pilot_manifests'/f'{oid}.json';mp.parent.mkdir(parents=True,exist_ok=True);mp.write_text(json.dumps(manifest,indent=2))
 for src,dst in [(k+'.npy','raw_prompt_text_logit.npy'),(k+'_vote.npy','raw_prompt_text_vote.npy')]:shutil.copy2(E/oid/src,out/dst)
 meta=json.loads((out/'meta.json').read_text());meta.update(text_policy=k,manifest_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),text_prompt_provenance={'source':str(E/oid),'strategy_selected_on_six_development_objects':True,'reused_geometry_clicks_dino_from':str(S/oid),'original_manifest_sha256':json.loads((S/oid/'meta.json').read_text())['manifest_sha256']});(out/'meta.json').write_text(json.dumps(meta,indent=2))
 details=json.loads((E/oid/'detections.json').read_text());records=[]
 for ti,t in enumerate(meta['set_targets']):
  views=[]
  for d in details:
   if d['target_index']!=ti or d['query']!='context':continue
   boxes=[dict(b,selected=b['quality']) for b in d['boxes']]
   views.append(dict(view=d['view'],text=d['text'],policy=k,boxes=boxes,detected=bool(boxes),box_threshold=.25,text_threshold=.25,fusion='per_pixel_max over retained non-enclosing boxes',candidate_selection='SAM predicted quality argmax, not GT'))
  records.append(dict(name=t['name'],text=t['text'],views=views))
 (out/'detections.json').write_text(json.dumps({'set_targets':records},indent=2))
 q=json.loads((E/oid/'results.json').read_text())['variants'][k];q['text_policy']=k;q['timing_note']='seconds inherited from original full preprocessing, not measured new policy runtime';(out/'quality.json').write_text(json.dumps(q,indent=2))
 errors=validate(out,full=True)
 for f in (S/oid).glob('*.npy'):
  if f.name not in ('raw_prompt_text_logit.npy','raw_prompt_text_vote.npy'):assert hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256((out/f.name).read_bytes()).digest()
 assert np.array_equal(np.load(out/'raw_prompt_text_logit.npy'),np.load(E/oid/(k+'.npy')))
 checks[oid]=errors
(O/'integration_validation.json').write_text(json.dumps(checks,indent=2));assert not any(checks.values());print('30 full schema passes; unchanged geometry/click/DINO/GT verified bytewise; chosen arrays exact')
