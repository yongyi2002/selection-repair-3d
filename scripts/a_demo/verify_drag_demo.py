"""Integration smoke checks on the six val demo objects; never scores outputs."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from srepair.demo.single_object import FrozenRepairModel,load_cached_object
from drag_editor import DragEditor

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    config=json.loads(Path(a.config).read_text());root=Path(config['objects'])
    editor=DragEditor(config);repair=FrozenRepairModel(config['click_checkpoint'])
    ids=json.loads((Path(__file__).parent/'objects.json').read_text())['objects'];rows=[]
    original_load=np.load
    def checked_load(path,*args,**kwargs):
        if 'gt_mask' in str(path) or 'reference' in str(path):
            raise AssertionError('Demo attempted to load GT or reference: '+str(path))
        return original_load(path,*args,**kwargs)
    np.load=checked_load
    for item in ids:
        oid=item['object_id'];arrays,meta=load_cached_object(root,oid,'click')
        pred=repair.predict(**arrays,object_id=oid)
        for fraction,direction in [(.05,[1,0,0]),(.15,[0,1,0])]:
            out=editor.run(root/oid,0,arrays['prompts'][0],pred['probabilities'][0],repair.threshold,direction,fraction)
            xyz=arrays['points'].astype(np.float64);ctrl=out['controls'];drag=np.array(out['drag'])
            for name,values in out['positions'].items():
                values=np.asarray(values);assert values.shape==(2048,3) and np.isfinite(values).all()
                np.testing.assert_array_equal(values[ctrl],xyz[ctrl]+drag)
            rows.append({'object_id':oid,'fraction':fraction,'direction':direction,'timings':out['timings'],'methods':list(out['positions']),'controls_exact':True})
    report={'cases':len(rows),'objects':len(ids),'all_passed':True,'gt_reference_load_guard':True,'scored':False,'rows':rows}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'all_passed':True,'cases':len(rows),'objects':len(ids)}))
if __name__=='__main__':main()
