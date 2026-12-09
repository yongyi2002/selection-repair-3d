from pathlib import Path
import requests,hashlib,json,pyarrow as pa,pyarrow.ipc as ipc,concurrent.futures
root=Path('work/scale_cpu');revision='2723a6430a612203f514e560bfd6e86d47399b12'
entries=requests.get(f'https://huggingface.co/api/datasets/AuWang/PartNeXt/tree/{revision}',timeout=30).json()
entries=[e for e in entries if e['path'].endswith('.arrow')]
def fetch(e):
 num=int(e['path'].split('-')[1]);p=root/f'annotations-{num}.arrow'
 if not p.exists():
  with requests.get(f'https://huggingface.co/datasets/AuWang/PartNeXt/resolve/{revision}/'+e['path'],stream=True,timeout=(20,120)) as r:
   r.raise_for_status()
   with p.with_suffix('.partial').open('wb') as f:
    for b in r.iter_content(4*1024*1024):f.write(b)
  p.with_suffix('.partial').rename(p)
 h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==e['lfs']['oid'];print('verified',p,flush=True)
 folder=root/'annotations';folder.mkdir(exist_ok=True);index=[]
 with pa.memory_map(str(p),'r') as f:
  for batch in ipc.open_stream(f):
   for row in batch.to_pylist():
    for key in ('hierarchyList','masks','mesh_face_num'):
     if isinstance(row[key],str):row[key]=json.loads(row[key])
    oid=row['model_id'];(folder/(oid+'.json')).write_text(json.dumps({k:row[k] for k in ('model_id','type_id','mesh_face_num','masks','hierarchyList')}))
    index.append(dict(model_id=oid,type_id=row['type_id'],category=row['hierarchyList'][0]['name']))
 return index
rows=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
 for result in ex.map(fetch,entries):rows.extend(result)
# Multiple entries for the same model are not independent objects.
unique={}
for r in rows:unique.setdefault(r['model_id'],r)
rows=sorted(unique.values(),key=lambda r:r['model_id']);(root/'index.json').write_text(json.dumps(rows,indent=2))
summary=dict(objects=len(rows),categories=dict(__import__('collections').Counter(r['category'] for r in rows)),annotation_revision=revision,mesh_revision='62f25b9b9313713f5ff854701b0f0446a096c51f')
(root/'index_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
