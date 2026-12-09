from pathlib import Path,PurePosixPath
import tarfile,zipfile,io,ast,struct,json
B=Path(__file__).resolve().parent;D=B.parent/'c_b02_holdout_v3_intake_20261128/download'
def header(f):
 assert f.read(6)==b'\x93NUMPY';version=f.read(2);n=struct.unpack('<H' if version[0]==1 else '<I',f.read(2 if version[0]==1 else 4))[0]
 return ast.literal_eval(f.read(n).decode('latin1' if version[0]<3 else 'utf8'))
records=[]
with tarfile.open(D/'holdout60_references.tar.gz') as t:
 for m in t:
  p=PurePosixPath(m.name)
  if not m.isfile() or p.name.startswith('._') or not p.name.startswith('target_') or p.suffix!='.npz':continue
  with zipfile.ZipFile(io.BytesIO(t.extractfile(m).read())) as z:
   h={n:header(z.open(n+'.npy')) for n in ('positions','drags','control_indices')}
  assert h['positions']['shape']==(16,2048,3) and h['positions']['descr'].endswith('f8')
  assert h['drags']['shape']==(16,3) and h['drags']['descr'].endswith('f8')
  assert len(h['control_indices']['shape'])==1 and h['control_indices']['shape'][0]>0 and ('i' in h['control_indices']['descr'] or 'u' in h['control_indices']['descr'])
  records.append({'object_id':p.parts[-2],'target_file':p.name,'headers':h})
assert len(records)==496
(B/'FORMAT_HEADER_PREFLIGHT.json').write_text(json.dumps({'reference_files':records,'all_required_fields_and_headers_match_reader':True,'coordinate_or_control_values_decoded':False,'solver_or_model_or_scoring':False},indent=2)+'\n')
print('496 reference NPZ field/shape/dtype headers match; no coordinate/control data decoded')
