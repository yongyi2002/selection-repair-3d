from pathlib import Path
import json,html,hashlib,shutil,zipfile
R=Path(__file__).resolve().parents[2];O=R/'outputs/edit_teacher_pilot'
s=json.loads((O/'summary.json').read_text());ts=json.loads((O/'targets.json').read_text());rs=json.loads((O/'rows.json').read_text());objs=json.loads((O/'objects.json').read_text())
parts=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Teacher pilot diagnostics</title><style>body{max-width:1200px;margin:40px auto;font:16px system-ui;color:#203040;padding:20px}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:left}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>GT-conditioned ARAP teacher: train-only pilot</h1><p>Revision 1, pre-confirmation diagnostics. No network training, no training-label export, no val/test arrays. All outcomes retained; reference is not a unique correct edit.</p>']
parts.append('<h2>Summary</h2><pre>'+html.escape(json.dumps(s,indent=2))+'</pre>')
parts.append('<h2>Per-object audit</h2><table><tr><th>Category / ID</th><th>Targets</th><th>Empty anchors</th><th>Unconstrained components (targets)</th><th>Outside-GT controls (targets)</th><th>Solve failures</th></tr>')
for o in objs:
 tt=[t for t in ts if t['object_id']==o['object_id']];rr=[r for r in rs if r['object_id']==o['object_id']]
 vals=[o['category']+' / '+o['object_id'][:8],len(tt),sum(t['excluded_empty_anchor'] for t in tt),sum(bool(t['unconstrained_components']) for t in tt),sum(t['controls_outside_gt']>0 for t in tt),sum(r['status']!='ok' for r in rr)]
 parts.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in vals)+'</tr>')
parts.append('</table><h2>Fixed visual audit</h2><p>First target of each registered object, +x drag of 0.15h. Orange denotes GT target, blue denotes other points, magenta crosses mark sampled controls. Y is displayed vertically. Left: original; right: reference. Identical bounds per pair. Preview alone does not establish topology, collision freedom or naturalness.</p><img src="first_targets.png" alt="18 fixed diagnostic pairs"><h2>Interpretation limits</h2><p>Stored point_index is used exactly as revision 1 prescribes; it is a nearest sampled point, not the original xyz click. Snapping distance and outside-target controls are reported. Any unanchored graph component is flagged even if numerical factorization returns a result. No extra anchors or component filtering were applied. Timing is single-process CPU with explicit one-thread limits, excludes model training and new-object preprocessing, and cannot establish parallel throughput.</p><p>See registration.json, targets.json, rows.json, solver_checks.json and source/ for reproduction.</p></html>')
(O/'report.html').write_text(''.join(parts));src=O/'source';src.mkdir(exist_ok=True)
for n in ['run.py','registered_solver.py','report.py','decisions_snapshot.md','visuals.py']:shutil.copy2(R/'work/edit_teacher_pilot'/n,src/n)
files={str(p.relative_to(O)):hashlib.sha256(p.read_bytes()).hexdigest() for p in O.rglob('*') if p.is_file() and p.name not in ('SHA256.json','teacher_pilot.zip')}
(O/'SHA256.json').write_text(json.dumps(files,indent=2)+'\n')
with zipfile.ZipFile(O/'teacher_pilot.zip','w',zipfile.ZIP_DEFLATED) as z:
 for n in sorted(files):z.write(O/n,n)
 z.write(O/'SHA256.json','SHA256.json')
