from pathlib import Path
import hashlib,json,io
import numpy as np
import argparse
parser=argparse.ArgumentParser(description='Verify acquisition float64 to delivered float32 point-file identity; geometry only.')
parser.add_argument('--workspace-root',type=Path,required=True,help='Workspace containing the archived work/ and outputs/ source paths')
parser.add_argument('--output',type=Path,required=True,help='Directory for a newly recomputed mapping.json')
args=parser.parse_args()
R=args.workspace_root.resolve(); O=args.output.resolve(); O.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
fl=R/'outputs/edit_holdout_dedup/frozen_holdout60.json'; ix=R/'outputs/edit_holdout60_release/INPUT_FILES_SHA256.json'
f=json.loads(fl.read_text()); index=json.loads(ix.read_text()); rows=[]
for obj in f['objects']:
 oid=obj['object_id'];src=R/'work/edit_holdout_acquisition'/f'{oid}_points.npy';dst=R/'outputs/edit_holdout_preprocess/objects'/oid/'points.npy'
 a=np.load(src,allow_pickle=False);b=np.load(dst,allow_pickle=False)
 cast=a.astype(np.float32);buf=io.BytesIO();np.save(buf,cast,allow_pickle=False)
 row={'object_id':oid,'frozen_points_sha256':obj['points_sha256'],'acquisition_npy_sha256':sha(src),'delivered_npy_sha256':sha(dst),'input_index_sha256':index[f'objects/{oid}/points.npy'],'acquisition_dtype':str(a.dtype),'delivered_dtype':str(b.dtype),'shape':list(b.shape),'same_point_order_after_float32_cast':cast.shape==b.shape and cast.tobytes()==b.tobytes(),'float32_npy_reserialization_sha256':hashlib.sha256(buf.getvalue()).hexdigest(),'max_abs_cast_difference':float(np.max(np.abs(a-b.astype(np.float64))))}
 assert row['frozen_points_sha256']==row['acquisition_npy_sha256']
 assert row['delivered_npy_sha256']==row['input_index_sha256']==row['float32_npy_reserialization_sha256']
 assert row['same_point_order_after_float32_cast'] and a.dtype==np.float64 and b.dtype==np.float32
 rows.append(row)
report={'scope':'Geometry and existing hash records only; no GT, prompts, features, predictions or metrics loaded. No inference, scoring, mutation or rerun.','frozen_list_sha256':sha(fl),'input_index_file_sha256':sha(ix),'count':len(rows),'all_passed':True,'definition':'Frozen points_sha256 hashes acquisition-stage float64 NPY file bytes. Delivered points.npy is the same ordered array cast to float32 and saved as NPY; the input index hashes that file.','objects':rows}
assert len(rows)==60
(O/'mapping.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'count':len(rows),'all_passed':True,'first':rows[0]},indent=2))
