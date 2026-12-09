# Documentation index

This folder holds the study design, every recorded decision, the published
results and the execution records behind them. Files keep the names and
locations they had when they were written, because configs and audit records
bind several of them by path and SHA-256. Use this page to find them by purpose.

Prefixes in file names mark the owning role during the project:
`a_` data, prompts, simulator and demo; `b_` repair and editing models;
`c_` baselines, evaluation, statistics and execution.

## Start here

| Document | What it is |
|---|---|
| [spec_v2.txt](spec_v2.txt) | Frozen execution spec (revision 2): research questions, splits, protocols, metrics |
| [decisions.md](decisions.md) | Append-only decision log, one entry per frozen parameter or protocol change |
| [seed_registry.md](seed_registry.md) | Registered model configurations, seeds and validation thresholds |
| [results/](results/) | One folder per published result, with tables, figures and audit evidence |
| [report/](report/README.md) | Report text, captions and the claim-to-source map |

## Final results

| Result | Folder |
|---|---|
| Frozen selection test (155 objects) | [results/final-test-20261126/](results/final-test-20261126/README.md) |
| Editing holdout (60 new objects) | [results/c-final-edit-holdout60-v1-20261129/](results/c-final-edit-holdout60-v1-20261129/README.md) |
| Segment-then-vote baseline, seen validation | [results/segment-vote-val-20261208/](results/segment-vote-val-20261208/README.md) |
| Segment-then-vote baseline, supplementary test | [results/segment-vote-test-20261208/](results/segment-vote-test-20261208/README.md) |

## Data, prompts and simulator

| Document | What it is |
|---|---|
| [handoff/SETUP.md](handoff/SETUP.md) | Historical (2026-11-24): installing the first dataset handoff |
| [handoff/EXPERIMENT_REPORT.md](handoff/EXPERIMENT_REPORT.md) | Dataset construction and early experiment report |
| [prompt_rerun_v2.md](prompt_rerun_v2.md) | Real-prompt (V2) rerun: threshold rules and query mapping |
| [proposals/query_text_v2.md](proposals/query_text_v2.md) | Text query table review |
| [text_candidate_ablation.txt](text_candidate_ablation.txt) | Development ablation of text prompt candidate policies |
| [simulator_v2_rules.txt](simulator_v2_rules.txt), [simulator_v21_rules.txt](simulator_v21_rules.txt) | Prompt-error simulator rules, fixed before calibration |
| [e7_interface.txt](e7_interface.txt) | Training-set subsets and per-subset PCA for the scale study |
| [local_scale.txt](local_scale.txt) | Local CPU run notes for `scripts/run_scale_cpu.py` |
| [a_demo/](a_demo/) | Demo validation and quality checks |

## Models and baselines

| Document | What it is |
|---|---|
| [seed_registry_b_models.json](seed_registry_b_models.json) | Machine-readable registry of every model arm |
| [b_edit_networks_20261127.md](b_edit_networks_20261127.md) | Editing networks A and B (revision 4) |
| [b_edit_aws_runbook.md](b_edit_aws_runbook.md) | Runbook for editing-network screening on AWS |
| [c_edit_v4_implementation_20261127.md](c_edit_v4_implementation_20261127.md) | Editing comparators, metrics and lambda selection (revision 4) |
| [pointsam_runtime_notes.en.md](pointsam_runtime_notes.en.md) | Point-SAM runtime and adapter notes (English; the original [pointsam_runtime_notes.md](pointsam_runtime_notes.md) is hash-bound) |
| [c_pointsam_pretraining_audit_20261125.md](c_pointsam_pretraining_audit_20261125.md) | Point-SAM pretraining data overlap audit |
| [decisions/](decisions/) | Supporting evidence for individual decisions |

## Evaluation and execution records

| Document | What it is |
|---|---|
| [final_execution_source.md](final_execution_source.md) | Which commit and tag the frozen test ran from |
| [final_execution_recipe.md](final_execution_recipe.md) | Step-by-step frozen test execution |
| [c_test_rehearsal_20261126.md](c_test_rehearsal_20261126.md) | Synthetic rehearsal before the test |
| [test_run_log.jsonl](test_run_log.jsonl) | Append-only log of every test-split run |
| [c_e5_protocol_20261125.md](c_e5_protocol_20261125.md) | Downstream edit (E5) protocol |
| [c_e6_registration_20261125.md](c_e6_registration_20261125.md), [c_e6_gpu_execution_proposal_20261125.md](c_e6_gpu_execution_proposal_20261125.md), [c_e6_own_aws_execution_20261125.md](c_e6_own_aws_execution_20261125.md), [c_e6_results_20261125.md](c_e6_results_20261125.md) | Backbone comparison (E6): registration, execution and results |
| [c_editor_replay_contract_20261128.md](c_editor_replay_contract_20261128.md) | Independent replay of editing checkpoints on seen validation |
| [c_integration_provenance.json](c_integration_provenance.json) | Commits merged into the integration branch |
| [plans/](plans/) | Registration plans for the editing holdout and the supplementary test |
| [evidence/](evidence/) | Audit evidence referenced by the decision log and results |
| [figures/](figures/) | Figures referenced by the E6 results |
