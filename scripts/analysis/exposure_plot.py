from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('outputs/train_equal_exposure');r=json.loads((out/'results.json').read_text());s=json.loads((out/'summary.json').read_text())
steps=[1500,5000,10000,13594]
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,key,title in zip(axes,['iou','harm_all'],['Seen-val category-macro IoU','Correct points changed to wrong']):
 vals=np.array([[r[f'full_seed{seed}']['milestones'][str(step)]['val']['category_macro'][key] for step in steps] for seed in [0,1,2]])*100
 for seed in range(3):ax.plot(steps,vals[seed],alpha=.35,lw=1)
 ax.plot(steps,vals.mean(0),'o-',color='navy',lw=2,label='290 objects: 3-seed mean')
 ax.axhline(s['small']['mean'][key]*100,ls='--',color='darkorange',label='32 objects / 1,500 updates')
 if key=='iou':ax.axhline(s['raw_prompt_iou']*100,ls=':',color='gray',label='Raw prompt')
 ax.set_title(title);ax.set_xlabel('Updates (fixed observations)');ax.set_ylabel('%');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(out/'training_curve.png',dpi=160)
