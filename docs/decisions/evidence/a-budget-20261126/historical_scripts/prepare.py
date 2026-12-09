import pathlib,json,hashlib
r=pathlib.Path.cwd(); out=r/'outputs/training_budget_review'; ref=r/'work/training_budget_reference/E6_pointnet2/click/b_dino/seed0'; code=r/'work/b_integration_79dfa29'; data=r/'outputs/simulator_v21/data'
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads((ref/'audit.json').read_text()); mismatches=[]
for n,v in a['model_code_sha256'].items():
 p=code/'src/srepair/model'/n
 if h(p)!=v:mismatches.append(n)
assert not mismatches,mismatches
assert h(ref/'pca.npz')=='4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'
assert h(data/'bulk500.json')==a['manifest_sha256']
checked=0
for name,v in (a['train_files_sha256']|a['val_files_sha256']).items():
 if name.endswith('.npy'):
  assert h(data/'objects'/name)==v,name
  checked+=1
for steps in (4000,8000):
 cfg=json.loads((ref/'config.json').read_text());cfg.update(manifest=str(data/'bulk500.json'),objects=str(data/'objects'),output=str(out/f'click_dino_seed0_{steps}'),pca=str(ref/'pca.npz'),steps=steps)
 (out/f'config_{steps}.json').write_text(json.dumps(cfg,indent=2)+'\n')
reg={'purpose':'Exploratory training-budget check before E7; no test evaluation or automatic configuration change','protocol':'click','backbone':'pointnet2','seed':0,'steps':[4000,8000],'comparison':'Two fresh runs on the same local CPU/software, differing only in steps and output. No optimizer resume.','selection':'Original validation threshold grid unchanged; also report fixed threshold 0.5. No early stopping or further settings selected by these results.','statistics':'Report category-macro IoU, precision and recall, paired object-level changes; single seed cannot establish robustness.','source_model_files_verified':len(a['model_code_sha256']),'input_arrays_verified':checked,'reference_pca_sha256':h(ref/'pca.npz'),'reference_checkpoint_sha256':h(ref/'checkpoint.pt'),'test_arrays_read':False,'environment_note':'Reference torch 2.5.1+cpu on Linux; local torch 2.10.0 on macOS. Replay reference first; matched local training pair controls environment.'}
(out/'EXPERIMENT_REGISTRATION.json').write_text(json.dumps(reg,indent=2)+'\n');print(reg)
