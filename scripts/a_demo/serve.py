"""Local-only exploratory live demo. Uses no GT and only registered seen-val IDs."""
from pathlib import Path
import sys,json,time,threading,uuid,traceback,hashlib
import numpy as np
from PIL import Image
from scipy.special import expit
import argparse
parser=argparse.ArgumentParser(description="Local-only seen-val demonstration")
parser.add_argument('--config',required=True,help='Local paths JSON; never commit private paths')
parser.add_argument('--port',type=int,default=8768)
args=parser.parse_args()
R=Path(__file__).resolve().parents[2];D=Path(__file__).parent
sys.path.insert(0,str(R/'src'))
from flask import Flask,request,jsonify,send_file
from srepair.demo.single_object import FrozenRepairModel,load_cached_object
from srepair.preprocess.lift import lift_soft_prob
from safety import resolve_config,checked_object,verify_weight_files,raw_threshold,checked_target
config,objects,CK,weights,logs=resolve_config(Path(args.config))
for key in ('edit_checkpoint_A','edit_checkpoint_B','edit_pca'):
 if key in config:
  config[key]=str((Path(args.config).resolve().parent/Path(config[key]).expanduser()).resolve())
logs.mkdir(parents=True,exist_ok=True)
reg=json.loads((D/'objects.json').read_text());allowed={v['object_id']:v for v in reg['objects']}
for oid in allowed: checked_object(objects,allowed,oid)
for proto,path in CK.items():
 if hashlib.sha256(path.read_bytes()).hexdigest()!=reg['checkpoint_sha256'][proto]:
  raise ValueError('Use the registered seed-0 checkpoint for '+proto)
app=Flask(__name__);app.config['MAX_CONTENT_LENGTH']=8*1024*1024
models={};sam=None;detector=None;embeddings={};lock=threading.Lock();verified_weights=False
drag_editor=None
SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def getobj(oid):return checked_object(objects,allowed,oid)
def model(proto,times):
 if proto not in CK:raise ValueError('Unsupported protocol')
 t=time.perf_counter()
 if proto not in models:models[proto]=FrozenRepairModel(CK[proto])
 times['repair_model_load']=time.perf_counter()-t
 return models[proto]
def get_sam(times):
 global sam
 t=time.perf_counter()
 if sam is None:
  verify_weight_files(weights,D/'weights_manifest.json')
  import torch
  from segment_anything import sam_model_registry,SamPredictor
  torch.set_num_threads(4);sam=SamPredictor(sam_model_registry['vit_h'](checkpoint=str(weights/'sam_vit_h_4b8939.pth')).eval())
 times['sam_model_load']=time.perf_counter()-t
 return sam
def image_features(oid,view,predictor,times):
 key=(oid,view);t=time.perf_counter();hit=key in embeddings
 if hit:
  predictor.features,predictor.original_size,predictor.input_size=embeddings[key];predictor.is_image_set=True
 else:
  rgb=np.asarray(Image.open(getobj(oid)/'rgb'/f'view_{view:02d}.png').convert('RGB'));predictor.set_image(rgb)
  embeddings[key]=(predictor.features,predictor.original_size,predictor.input_size)
 times['sam_image_encode']=times.get('sam_image_encode',0)+time.perf_counter()-t
 return hit
@app.get('/')
def index():return send_file(D/'index.html')
@app.get('/favicon.ico')
def favicon():return '',204
@app.get('/drag_ui.js')
def drag_ui():return send_file(D/'drag_ui.js')
@app.post('/api/export-image')
def export_image():
 import base64,io
 value=request.get_json().get('image','')
 if not value.startswith('data:image/png;base64,'):raise ValueError('Expected a PNG image')
 data=base64.b64decode(value.split(',',1)[1],validate=True)
 with Image.open(io.BytesIO(data)) as im:
  if im.format!='PNG' or im.width*im.height>16000000:raise ValueError('Invalid image dimensions')
  im.verify()
 folder=logs/'exports';folder.mkdir(exist_ok=True)
 name=uuid.uuid4().hex+'.png';(folder/name).write_bytes(data)
 return jsonify({'url':'/exports/'+name,'saved_to':str(folder/name)})
@app.get('/exports/<name>')
def exported_image(name):
 import re
 if not re.fullmatch(r'[0-9a-f]{32}\.(png|json)',name):raise ValueError('Invalid export name')
 return send_file(logs/'exports'/name)
@app.post('/api/export-session')
def export_session():
 value=request.get_json()
 if not isinstance(value,dict):raise ValueError('Expected a session object')
 folder=logs/'exports';folder.mkdir(exist_ok=True)
 name=uuid.uuid4().hex+'.json';(folder/name).write_text(json.dumps(value,allow_nan=False,indent=2)+'\n')
 return jsonify({'url':'/exports/'+name,'saved_to':str(folder/name)})
@app.get('/vendor/three.r128.min.js')
def three_js():return send_file(D/'vendor'/'three.r128.min.js')
@app.get('/api/objects')
def listing():return jsonify([{'id':k,'category':v['category']} for k,v in allowed.items()])
@app.get('/api/capabilities')
def capabilities():
 return jsonify({'drag_editing':all(k in config for k in ('edit_checkpoint_A','edit_checkpoint_B','edit_pca'))})
@app.post('/api/drag')
def drag_edit():
 global drag_editor
 with lock:
  import re
  from drag_editor import DragEditor
  payload=request.get_json();runid=str(payload.get('selection_id',''))
  if not re.fullmatch('[0-9a-f]{32}',runid):raise ValueError('Invalid selection session')
  folder=logs/'interactions';record=json.loads((folder/(runid+'.json')).read_text())
  if record['protocol']!='click' or record['mode']!='cached':
   raise ValueError('Drag comparison requires a recorded click prompt and its documented controls')
  p=getobj(record['object_id'])
  if drag_editor is None:drag_editor=DragEditor(config)
  with np.load(folder/(runid+'.npz'),allow_pickle=False) as z:
   result=drag_editor.run(p,int(record['request'].get('target',0)),z['raw'],z['repaired'],
                          record['model']['output_threshold'],payload['direction'],float(payload['fraction']))
  result.update(selection_id=runid,object_id=record['object_id'],id=uuid.uuid4().hex)
  dest=logs/'drag_interactions';dest.mkdir(exist_ok=True)
  (dest/(result['id']+'.json')).write_text(json.dumps(result,allow_nan=False)+'\n')
  return jsonify(result)
@app.get('/api/object/<oid>')
def obj(oid):
 p=getobj(oid);meta=json.loads((p/'meta.json').read_text());return jsonify({'points':np.load(p/'points.npy').tolist(),'targets':{k:[v['name'] for v in meta['instance_targets' if k=='click' else 'set_targets']] for k in ['click','text']}})
@app.get('/image/<oid>/<int:view>')
def img(oid,view):
 if view not in range(8):raise ValueError('Invalid view')
 return send_file(getobj(oid)/'rgb'/f'view_{view:02d}.png')
# Optional source meshes for display: <meshes>/<object_id>.glb, hash-checked against metadata.
from mesh_transfer import build_transfer
MESHES=(Path(args.config).resolve().parent/Path(config['meshes']).expanduser()).resolve() if config.get('meshes') else None
mesh_cache={}
@app.get('/api/mesh/<oid>')
def mesh(oid):
 p=getobj(oid)
 if MESHES is None or not (MESHES/f'{oid}.glb').is_file():return jsonify({'available':False})
 if oid not in mesh_cache:
  t=build_transfer(MESHES/f'{oid}.glb',p);mesh_cache[oid]={'available':True,**{k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in t.items()}}
 return jsonify(mesh_cache[oid])
@app.errorhandler(Exception)
def error(e):
 traceback.print_exc()
 folder=logs/'failures';folder.mkdir(parents=True,exist_ok=True)
 (folder/(uuid.uuid4().hex+'.json')).write_text(json.dumps({'path':request.path,'error':str(e),'request':request.get_json(silent=True),'time_unix':time.time()},indent=2))
 return jsonify({'error':str(e)}),400
@app.post('/api/infer')
def inference():
 with lock:
  start=time.perf_counter();payload=request.get_json();oid=payload['object_id'];p=getobj(oid);proto=payload['protocol'];mode=payload['mode'];times={};m=model(proto,times)
  t=time.perf_counter();arrays,_=load_cached_object(objects,oid,proto);times['cached_input_load']=time.perf_counter()-t
  # Cached loader never reads GT; live prompts replace the cached prompt array entirely.
  points=arrays['points'];views=np.load(p/'visibility_by_view.npy');cameras=json.loads((p/'cameras.json').read_text())['views'];details={};hits=[]
  if mode=='cached':
   target=checked_target(payload.get('target',0),len(arrays['prompts']))
   result=m.predict(**arrays,object_id=oid);raw=arrays['prompts'][target];prob=result['probabilities'][target]
  elif mode=='live':
   predict=get_sam(times)
   if proto=='click':
    vi=int(payload['view']);coords=np.asarray(payload['clicks'],np.float32)
    if vi not in range(8) or coords.ndim!=2 or coords.shape[1]!=2 or not 1<=len(coords)<=3 or not np.isfinite(coords).all() or np.any(coords<0) or np.any(coords>=448):raise ValueError('Use 1–3 positive clicks in one 448px view')
    hits.append(image_features(oid,vi,predict,times));t=time.perf_counter();logits,q,_=predict.predict(point_coords=coords,point_labels=np.ones(len(coords),int),multimask_output=True,return_logits=True);ix=int(np.argmax(q));map2d=expit(logits[ix]);times['sam_mask_decode']=time.perf_counter()-t
    t=time.perf_counter();raw=lift_soft_prob({vi:map2d},points,cameras,views,[vi],'logit_mean');times['lifting']=time.perf_counter()-t;arrays['vis']=views[vi:vi+1];details={'view':vi,'pixel_xy':coords.tolist(),'positive_only':True,'sam_candidate':ix,'sam_quality':q.tolist(),'exploratory':'Client-supplied coordinates; provenance is declared by the client, not inferred by the server.'}
   else:
    global detector
    query=str(payload['text']).strip()
    if not query or len(query)>150:raise ValueError('Enter a part description (1–150 characters)')
    t=time.perf_counter()
    if detector is None:
     from srepair.preprocess.prompts_text import GroundedSAM
     from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
     detector=GroundedSAM.__new__(GroundedSAM);detector.device='cpu';detector.threshold=.25;detector.sam=predict
     detector.processor=AutoProcessor.from_pretrained(weights/'grounding-dino-base',local_files_only=True,use_fast=True)
     detector.detector=AutoModelForZeroShotObjectDetection.from_pretrained(weights/'grounding-dino-base',local_files_only=True).eval()
    times['detector_load']=time.perf_counter()-t;maps={};records=[]
    for vi in range(8):
     hits.append(image_features(oid,vi,predict,times));detector.rgb=np.asarray(Image.open(p/'rgb'/f'view_{vi:02d}.png').convert('RGB'));t=time.perf_counter();maps[vi],record=detector.text(query,category=allowed[oid]['category'],policy='context__non_enclosing__quality');times['detector_and_mask_decode']=times.get('detector_and_mask_decode',0)+time.perf_counter()-t;records.append(record)
    t=time.perf_counter();raw=lift_soft_prob(maps,points,cameras,views,list(range(8)),'logit_mean');times['lifting']=time.perf_counter()-t;details={'query':query,'views':records,'policy':'context__non_enclosing__quality','detector_threshold':.25}
   arrays['prompts']=raw[None];result=m.predict(**arrays,object_id=oid);prob=result['probabilities'][0]
  else:raise ValueError('Unknown mode')
  times.update({'repair_prepare':result['seconds']['prepare'],'repair_forward':result['seconds']['model'],'total_server':time.perf_counter()-start})
  runid=uuid.uuid4().hex;dest=logs/'interactions';dest.mkdir(parents=True,exist_ok=True)
  log={'id':runid,'object_id':oid,'protocol':proto,'mode':mode,'request':payload,'raw_threshold':raw_threshold(proto),'client_declared_origin':payload.get('input_origin','unspecified'),'details':details,'model':m.describe(),'timings_seconds':times,'sam_embedding_cache_hits':hits,'cached_stages':['rendering','DINO extraction','visibility'],'test_arrays_read':False,'gt_read':False,'server_sha256':SOURCE_SHA256,'weights_manifest':json.loads((D/'weights_manifest.json').read_text())}
  np.savez_compressed(dest/(runid+'.npz'),raw=raw,repaired=prob);(dest/(runid+'.json')).write_text(json.dumps(log,indent=2)+'\n')
  return jsonify({'raw':raw.tolist(),'repaired':prob.tolist(),'threshold':m.threshold,'raw_threshold':raw_threshold(proto),'timings':times,'id':runid,'cache_hits':hits})
if __name__=='__main__':app.run(host='127.0.0.1',port=args.port,threaded=True,use_reloader=False)
