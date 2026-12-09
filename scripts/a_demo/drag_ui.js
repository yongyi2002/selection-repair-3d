let dragResult=null,dragBusy=false,dragEnabled=false;
const methods=['Raw + hard ARAP','Repair + hard ARAP','Repair + soft ARAP','Network A','Network B'];
methods.forEach((name,i)=>{let card=document.createElement('div');card.className='editor-card';let h=document.createElement('h3');h.textContent=name+(name==='Network B'?' · registered primary':'');card.append(h);let c=document.createElement('canvas');c.id='editCanvas'+i;card.append(c);$('editorGrid').append(card);attachDrag(c)});
window.drawDrag=()=>{
 methods.forEach((name,i)=>{let c=$('editCanvas'+i),dpr=devicePixelRatio||1;c.width=c.clientWidth*dpr;c.height=c.clientHeight*dpr;let ctx=c.getContext('2d');ctx.fillStyle='#101820';ctx.fillRect(0,0,c.width,c.height);
  for(let p of points){let q=screen(p,c);ctx.fillStyle='#6aa3b755';ctx.fillRect(q[0],q[1],2*dpr,2*dpr)}
  let ps=dragResult?.positions[name];if(!ps)return;
  ps.map((p,j)=>({q:screen(p,c),control:dragResult.controls.includes(j)})).sort((a,b)=>a.q[2]-b.q[2]).forEach(({q,control})=>{ctx.fillStyle=control?'#ffffff':'#f0ac69';ctx.beginPath();ctx.arc(q[0],q[1],(control?4:1.8)*dpr,0,Math.PI*2);ctx.fill()});
 });
};
window.clearDrag=()=>{dragResult=null;$('dragTiming').textContent='';$('dragStatus').textContent='Selection changed. Compute a new comparison after repairing a recorded click prompt.';window.drawDrag()};
for(const id of ['dragDirection','dragSize'])$(id).onchange=window.clearDrag;
$('computeDrag').onclick=async()=>{
 if(dragBusy||busy)return;
 if(!dragEnabled){$('dragStatus').textContent='Editing checkpoints are not configured on this server.';return}
 if(!sessionRecord||sessionRecord.protocol!=='click'||sessionRecord.mode!=='cached'){$('dragStatus').textContent='Choose Click protocol and press Repair recorded prompt first.';return}
 dragBusy=true;for(const id of ['computeDrag','dragDirection','dragSize'])$(id).disabled=true;const selectionId=sessionRecord.server_log_id;
 $('dragStatus').textContent='Computing geometric solvers and both editing networks on local CPU…';
 try{let r=await fetch('/api/drag',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({selection_id:selectionId,direction:$('dragDirection').value.split(',').map(Number),fraction:+$('dragSize').value})});let v=await r.json();if(!r.ok)throw Error(v.error);
  if(sessionRecord?.server_log_id!==selectionId){$('dragStatus').textContent='Selection changed during computation; stale result discarded.';return}
  dragResult=v;window.drawDrag();$('dragStatus').textContent='Complete · '+v.target_name+' · '+Math.round(v.height_fraction*100)+'% height · actual inference · repair seed 0 / editing seed 0';
  $('dragTiming').textContent=JSON.stringify({seconds:v.timings,network_B_including_soft_ARAP:v.timings['Network B']+v.timings['Repair + soft ARAP'],scope:v.scope},null,2);
 }catch(e){dragResult=null;$('dragStatus').textContent='Failed: '+e.message;window.drawDrag()}finally{dragBusy=false;for(const id of ['computeDrag','dragDirection','dragSize'])$(id).disabled=false}
};
$('saveDrag').onclick=async()=>{if(!dragResult){$('dragStatus').textContent='Compute a comparison first.';return}await saveRenderedSession(dragResult,'dragStatus')};
get('/api/capabilities').then(v=>{dragEnabled=v.drag_editing;$('computeDrag').disabled=!dragEnabled;if(!dragEnabled)$('dragStatus').textContent='Drag comparison unavailable: configure the registered editing checkpoints.';window.drawDrag()});

$('saveDragImage').onclick=async()=>{
 if(!dragResult){$('dragStatus').textContent='Compute a comparison first.';return}
 const c=document.createElement('canvas');c.width=1500;c.height=850;let x=c.getContext('2d');x.fillStyle='#101820';x.fillRect(0,0,c.width,c.height);x.fillStyle='#e7edf5';x.font='22px sans-serif';x.fillText('Seen-val drag demonstration · repair seed 0 / editing seed 0',20,32);x.font='16px sans-serif';x.fillText('Both editing networks failed the registered held-out success criterion. No scores shown here.',20,60);x.fillText('Object '+dragResult.object_id+' · drag '+dragResult.drag.map(v=>v.toFixed(4)).join(', '),20,85);
 methods.forEach((name,i)=>{let col=i%3,row=Math.floor(i/3),ox=col*500,oy=110+row*360;x.fillStyle='#e7edf5';x.fillText(name,ox+15,oy+20);x.drawImage($('editCanvas'+i),ox+10,oy+30,480,310)});
 await saveRenderedImage(c,'dragStatus');
};

async function saveRenderedImage(canvas,statusId){
 try{let r=await fetch('/api/export-image',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:canvas.toDataURL('image/png')})});let v=await r.json();if(!r.ok)throw Error(v.error);let status=$(statusId);status.textContent='Image saved locally. ';let link=document.createElement('a');link.href=v.url;link.target='_blank';link.textContent='Open saved PNG';link.style.color='#80ddc1';status.append(link)}catch(e){$(statusId).textContent='Image export failed: '+e.message}
}

async function saveRenderedSession(record,statusId){
 try{let r=await fetch('/api/export-session',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(record)});let v=await r.json();if(!r.ok)throw Error(v.error);$(statusId).textContent='Session saved locally. ';let a=document.createElement('a');a.href=v.url;a.target='_blank';a.textContent='Open saved JSON';a.style.color='#80ddc1';$(statusId).append(a)}catch(e){$(statusId).textContent='Session export failed: '+e.message}
}
