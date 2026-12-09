import pathlib,json,hashlib,shutil,zipfile
r=pathlib.Path.cwd();repo=r/'work/selection-repair-git';src=r/'outputs/training_budget_review';dest=repo/'docs/decisions/evidence/a-budget-20261126';dest.mkdir(parents=True,exist_ok=True);pub=r/'outputs/a_budget_publish'
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n in ['EXPERIMENT_REGISTRATION.json','ADDITIONAL_SEEDS_REGISTRATION.json','analysis.json','three_seed_analysis.json','THREE_SEED_RESULTS.txt']:
 shutil.copyfile(src/n,dest/n)
for seed in range(3):
 for steps in [4000,8000]:
  name=f'click_dino_seed{seed}_{steps}';p=src/name;d=dest/name;d.mkdir(exist_ok=True)
  for n in ['config.json','audit.json','results.json']:shutil.copyfile(p/n,d/n)
  shutil.copyfile(p/'val/identity/metrics.json',d/'val_metrics.json')
  (d/'artifact_hashes.json').write_text(json.dumps({str(f.relative_to(p)):h(f) for f in sorted(p.rglob('*')) if f.is_file()},indent=2)+'\n')
scripts=dest/'historical_scripts';scripts.mkdir(exist_ok=True)
for p in (r/'work/training_budget_check').glob('*.py'):shutil.copyfile(p,scripts/p.name)
for n in ['README.txt','verification.json','SHA256.json']:
 d=dest/'e7_handoff';d.mkdir(exist_ok=True);shutil.copyfile(r/'outputs/e7_click8000_handoff'/n,d/n)
(dest/'README.txt').write_text('''A training-budget evidence and E7 handoff — 2026-11-26

Exploratory click PointNet++ + DINO comparison, seeds 0/1/2, 4000 versus 8000 updates, on one local CPU environment using unchanged B unified training code. All runs start from initialization. Historical scripts and configuration paths document the original local execution and require path adaptation elsewhere. Audit files bind the actual model code and input files. No test arrays were read.

Mean category-macro validation IoU: 53.952% -> 55.768% (+1.816 percentage points). Paired category-stratified object-bootstrap interval after seed averaging: [+0.872, +2.802] percentage points. All three fixed-0.5 comparisons also improve. Seed-0 evidence preceded the registration of seeds 1/2; this is exploratory repeated-validation evidence, not a new preregistered confirmatory test. Cross-machine runs must not be counted as independent seeds.

The team subsequently approved an 8000-step click PointNet++ configuration revision despite the earlier decision rule favoring 4000. B owns the definitive decisions.md and seed registry update and will run all 15 formal configurations from scratch on B's machine. These A runs remain supporting evidence; they are not substitutes for B's formal runs. Text and the original matched-4000-step E6 stay unchanged.

A owns E7 subset design and verification; B executes E7 training. The enclosed E7 handoff hashes bind unchanged nested 74/145/290-object subsets and their PCA files. Binary PCA/checkpoint/prediction assets belong in the associated Release, not Git. No formal seed registry or model implementation is changed here.
''')
z=pub/'a_budget_evidence_20261126.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
 for p in sorted(dest.rglob('*')):
  if p.is_file():f.write(p,'evidence/'+str(p.relative_to(dest)))
 for seed in range(3):
  for steps in [4000,8000]:
   p=src/f'click_dino_seed{seed}_{steps}'
   for x in sorted(p.rglob('*')):
    if x.is_file():f.write(x,'runs/'+str(x.relative_to(src)))
 for x in sorted((src/'reference_replay').rglob('*')):
  if x.is_file():f.write(x,'reference_replay/'+str(x.relative_to(src/'reference_replay')))
shutil.copyfile(r/'outputs/e7_click8000_handoff.zip',pub/'e7_click8000_handoff.zip')
assets={p.name:h(p) for p in pub.glob('*.zip')};(pub/'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in assets.items()));(dest/'release_assets.json').write_text(json.dumps({'tag':'a-budget-e7-2026-11-26','sha256':assets},indent=2)+'\n')
print('assets',[(p.name,p.stat().st_size) for p in pub.glob('*.zip')]);print('git evidence bytes',sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()))
