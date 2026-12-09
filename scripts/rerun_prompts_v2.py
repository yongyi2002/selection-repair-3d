"""Regress v1 or generate prompt-only v2 intermediates; never fit a simulator."""
import argparse
import fcntl
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess.prompt_rerun import (
    POLICY, PROMPTS, model_provenance, object_queries, read_queries, rerun_object,
    sha, digest, write_json,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['v1-regression','v2-pilot','v2-bulk'], required=True)
    p.add_argument('--source', type=Path, required=True, help='Existing objects directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--object-ids', type=Path, help='JSON list of object IDs; required except bulk')
    p.add_argument('--detector-path', type=Path, required=True)
    p.add_argument('--detector-id', required=True)
    p.add_argument('--detector-revision', required=True)
    p.add_argument('--sam-checkpoint', type=Path, required=True)
    p.add_argument('--sam-type', choices=['vit_b','vit_h'], required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--threshold', type=float, choices=[.25,.30,.35], default=.25)
    p.add_argument('--queries', type=Path)
    p.add_argument('--query-sha256')
    p.add_argument('--approval', type=Path, help='Team-reviewed frozen run approval JSON')
    p.add_argument('--selection-rules',type=Path,help='Frozen machine-readable rules; required for v2')
    p.add_argument('--threshold-audit',type=Path,help='Required for bulk; successful machine-readable threshold audit')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        p.error('Source and output must be disjoint')
    rows = json.loads(args.manifest.read_text())['objects']
    by_id = {r['object_id']:r for r in rows}
    if len(by_id) != len(rows):
        p.error('Duplicate IDs in manifest')
    if args.mode != 'v2-bulk' and args.object_ids is None:
        p.error('A fixed object ID list is required for pilot or regression')
    ids = json.loads(args.object_ids.read_text()) if args.object_ids else list(by_id)
    if len(ids) != len(set(ids)) or not set(ids) <= set(by_id):
        p.error('Invalid object ID list')
    if args.mode != 'v2-bulk' and any(not by_id[i]['seen'] or by_id[i]['split']!='train' for i in ids):
        p.error('Regression and pilot are restricted to seen-train objects')
    queries = None
    approval = None
    if args.mode != 'v1-regression':
        if not args.queries or not args.query_sha256 or not args.approval:
            p.error('V2 requires a frozen query hash and team-reviewed approval')
        if args.detector_id != 'IDEA-Research/grounding-dino-base' or args.sam_type != 'vit_h':
            p.error('V2 requires the team-selected base detector and ViT-H')
        queries = read_queries(args.queries, args.query_sha256)
        approval = json.loads(args.approval.read_text())
        if not args.selection_rules or sha(args.selection_rules)!=approval.get('selection_rules_sha256'):
            p.error('Frozen selection rules file is required and must match approval hash')
        from srepair.preprocess.threshold_selection import validate_rules
        selection_rules=json.loads(args.selection_rules.read_text());validate_rules(selection_rules)
        if selection_rules['decision_record_sha256']!=approval.get('decision_record_sha256'):
            p.error('Selection rules and approval use different decision records')
        if any(not approval.get(k) for k in ('selection_rule','near_collision_rule','decision_record_sha256','selection_rules_sha256')):
            p.error('Reviewed selection, near-collision rules and decision hash are required')
        if approval.get('query_sha256') != args.query_sha256 or approval.get('query_frozen') is not True:
            p.error('Query freeze not approved')
        if approval.get('text_policy') != POLICY or approval.get('threshold_candidates') != [.25,.30,.35]:
            p.error('Approved policy/candidates differ')
        if approval.get('box_filter') != {'containment':.9,'area_ratio':.5}:
            p.error('Approved enclosing-box policy differs')
        pilots = approval.get('pilot_ids', [])
        if set(pilots)!=set(selection_rules['pilot_ids']):p.error('Approval and rules have different pilots')
        if len(set(pilots)) != 30 or any(i not in by_id or not by_id[i]['seen'] or by_id[i]['split']!='train' for i in pilots):
            p.error('Approval must identify the original 30 seen-train pilot objects')
        if args.mode == 'v2-pilot' and not set(ids) <= set(pilots):
            p.error('Pilot selection is outside the approved list')
        if args.mode == 'v2-bulk':
            if not args.threshold_audit:p.error('Bulk requires a threshold selection audit')
            audit=json.loads(args.threshold_audit.read_text())
            if audit.get('confirmation_passed') is not True or audit.get('selected_threshold')!=args.threshold or audit.get('rules_sha256')!=approval.get('selection_rules_sha256'):
                p.error('Failed or mismatched threshold audit')
            if sha(args.threshold_audit)!=approval.get('threshold_audit_sha256'):p.error('Threshold audit hash mismatch')
            if set(ids) != set(by_id):
                p.error('Bulk rerun must preserve every frozen object')
            if approval.get('bulk_approved') is not True or approval.get('threshold_confirmation_passed') is not True or approval.get('selected_threshold') != args.threshold:
                p.error('Bulk rerun requires explicit approval and a confirmed threshold')
    else:
        if args.sam_type != 'vit_b' or args.detector_id != 'IDEA-Research/grounding-dino-tiny' or args.threshold != .25:
            p.error('V1 regression requires tiny, ViT-B, and threshold 0.25')
        if args.queries:
            p.error('V1 regression uses original per-object query text')
    models = model_provenance(args.detector_path,args.sam_checkpoint,args.detector_id,
                              args.detector_revision,args.sam_type,args.device,args.threshold)
    if args.mode=='v2-bulk':
        selected=audit['input_configs'][str(args.threshold)]['config']
        if selected['models']!=models or selected['query_sha256']!=args.query_sha256 or selected['manifest_sha256']!=sha(args.manifest):
            p.error('Bulk models/queries/manifest differ from selected pilot')
    config = {'mode':args.mode, 'prompt_version':'v1-regression' if queries is None else 'v2',
              'models':models, 'text_policy':POLICY,
              'box_filter':{'containment':.9,'area_ratio':.5},
              'selection_rules_sha256':approval.get('selection_rules_sha256') if approval else None,
              'query_sha256':args.query_sha256, 'manifest_sha256':sha(args.manifest),
              'object_ids':ids, 'approval_sha256':sha(args.approval) if args.approval else None,
              'code_sha256':{name:sha(Path(__file__).resolve().parents[1]/name) for name in
                             ['scripts/rerun_prompts_v2.py','src/srepair/preprocess/prompt_rerun.py',
                              'src/srepair/preprocess/prompts_text.py','src/srepair/preprocess/lift.py',
                              'src/srepair/preprocess/visibility.py','src/srepair/preprocess/text_candidates.py',
                              'src/srepair/preprocess/threshold_selection.py']}}
    # Check every query and identity before expensive model loading. No GT metrics.
    for oid in ids:
        if Path(oid).name != oid or oid in ('.','..'):
            p.error('Unsafe object ID')
        meta = json.loads((source/oid/'meta.json').read_text())
        if any(meta[k] != by_id[oid][k] for k in ('object_id','category','seen','split')):
            p.error('Source metadata differs from manifest')
        object_queries(meta,queries)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runfile = output/'run_config.json'
        if runfile.exists():
            if not args.resume or json.loads(runfile.read_text()) != config:
                p.error('Output already exists; matching configuration and --resume required')
        else:
            write_json(runfile,config)
        import torch
        from srepair.preprocess.prompts_text import GroundedSAM
        torch.set_num_threads(4);torch.manual_seed(20261124)
        write_json(output/'environment.json', {'models':models,'cuda':torch.version.cuda,
                    'cudnn':torch.backends.cudnn.version(), 'platform':sys.platform})
        model = GroundedSAM(args.detector_path,args.sam_checkpoint,args.device,args.threshold,
                            args.sam_type,args.detector_id,args.detector_revision)
        for number,oid in enumerate(ids,1):
            state = rerun_object(source/oid,output/'objects'/oid,model,config,queries,args.resume)
            write_json(output/'status.json', {'completed':number,'total':len(ids),'last_object':oid,
                        'state':state,'simulator':'pending','training_ready':False})
            print(f'{number}/{len(ids)} {oid}: {state}',flush=True)
    print('Prompt intermediates complete. Simulator pending; not a frozen training dataset.')


if __name__ == '__main__':
    main()
