# Selection Repair: from incomplete prompts to complete 3D parts

Yongyi Xiong, Yunxiang Ma, Xinyi Li. Course project for CMU 16-825 Learning
for 3D Vision, Fall 2026.

A user who wants to edit one part of a 3D object first has to select it. Text
queries and a few clicks on rendered views give an incomplete, noisy selection
once lifted to the point cloud. This project trains a repair network that takes
the lifted prompt probabilities (optionally with DINOv2 features) and outputs a
complete per-point part mask. It asks what makes such repair reliable on real
inputs, and whether the benefit transfers to unseen categories.

A post-freeze extension then tests whether learned drag-editing networks can
improve on a fixed geometric (soft ARAP) editor driven by the repaired mask.

## How it works

1. **Prompt.** A part name (text) or two clicks on one rendered view (click)
   is turned into 2D masks with Grounding DINO and SAM.
2. **Lift.** Mask scores and visibility are projected onto the object's fixed
   point cloud; DINOv2 features are lifted in a parallel branch.
3. **Repair.** A small point network (text) or PointNet++ (click) predicts a
   complete per-point part mask from these channels.
4. **Edit.** The repaired mask drives a drag edit with geometric (ARAP) or
   learned editors.

## Results at a glance

The selection and editing numbers below come from the single frozen test run
and the separately registered editing holdout; no setting was chosen after
looking at test results. The supplementary baseline was added later and is
marked as such.

**Selection (category-macro IoU, %, 155 test objects: 55 seen, 100 unseen):**

| Method | Text seen | Text unseen | Click seen | Click unseen |
|---|---:|---:|---:|---:|
| Raw prompt | 42.02 | 25.78 | 31.75 | 29.59 |
| Smooth16 | 45.54 | 28.68 | 51.63 | 39.21 |
| Point-SAM | 38.09 | 25.82 | 57.05 | 40.12 |
| Repair (frozen main) | **52.00** | 26.17 | **59.69** | **41.63** |

- Learned repair clearly helps on seen categories under both prompt protocols.
- DINOv2 features help on seen categories (+6.95 pp text, +5.85 pp click) but
  show no stable unseen-category benefit (text −0.97 pp, click interval
  includes zero).
- Full tables, intervals and audits:
  [docs/results/final-test-20261126/README.md](docs/results/final-test-20261126/README.md).

**Supplementary baseline (post-freeze, added after the test results were known):**
a fixed geometric 3D segmentation plus raw-prompt voting, with its parameters
chosen on seen-train and its thresholds on seen-val, then run once on the same
test objects. It scores 45.55 / 27.31 / 48.34 / 34.13 (text seen, text unseen,
click seen, click unseen). Repair beats it on text seen and on both click
groups; on text unseen the difference (−1.14 pp, CI [−2.47, +0.09]) crosses
zero. It does not beat Smooth16 overall. See
[docs/results/segment-vote-test-20261208/](docs/results/segment-vote-test-20261208/README.md).

**Editing extension (60 new held-out objects, 496 targets):** both learned
editors (networks A and B) lower the balanced drag error against the soft ARAP
reference (B minus C4: −0.032, 95% CI [−0.043, −0.021]), but worsen three guard
metrics (target error, completion deviation, local distortion). The registered
success criterion is therefore **not met** for either network. See
[docs/results/c-final-edit-holdout60-v1-20261129/README.md](docs/results/c-final-edit-holdout60-v1-20261129/README.md).

## Where to start

| You want | Read |
|---|---|
| A map of all documentation | [docs/README.md](docs/README.md) |
| The study design and frozen protocol | [docs/spec_v2.txt](docs/spec_v2.txt), [configs/protocol.yaml](configs/protocol.yaml) |
| Every decision, in order | [docs/decisions.md](docs/decisions.md) (append-only) |
| Final selection results | [docs/results/final-test-20261126/](docs/results/final-test-20261126/README.md) |
| Final editing results | [docs/results/c-final-edit-holdout60-v1-20261129/](docs/results/c-final-edit-holdout60-v1-20261129/README.md) |
| Report text, figures and claim sources | [docs/report/README.md](docs/report/README.md) |
| How the frozen test was executed | [docs/final_execution_recipe.md](docs/final_execution_recipe.md), [docs/final_execution_source.md](docs/final_execution_source.md) |
| Dataset construction and setup | [docs/handoff/SETUP.md](docs/handoff/SETUP.md), [docs/handoff/EXPERIMENT_REPORT.md](docs/handoff/EXPERIMENT_REPORT.md) |
| Repair model code | [src/srepair/model/README.md](src/srepair/model/README.md) |
| Editing extension code | [src/srepair/edit/README.md](src/srepair/edit/README.md), [docs/b_edit_networks_20261127.md](docs/b_edit_networks_20261127.md) |
| Interactive demo | [scripts/a_demo/README.md](scripts/a_demo/README.md) |
| Post-freeze segment-then-vote baseline (seen-val) | [docs/results/segment-vote-val-20261208/](docs/results/segment-vote-val-20261208/README.md) |
| Post-freeze segment-then-vote baseline (supplementary test) | [docs/results/segment-vote-test-20261208/](docs/results/segment-vote-test-20261208/README.md) |

## Repository layout

```
configs/                 frozen protocol parameters, text query table, threshold rules, split lists
data/                    local data, not tracked (see data/README.md)
docs/
  decisions.md           append-only decision log
  spec_v2.txt            execution spec (revision 2)
  seed_registry.md       registered seeds
  test_run_log.jsonl     append-only log of every test-split run
  results/               one folder per published result, with tables, figures and audit evidence
  report/                report text, captions and claim sources
  handoff/               dataset setup and early experiment report
envs/                    pinned requirements for local CPU, AWS GPU, preprocessing and editor replay
experiments/             experiment index (E1 to E8)
scripts/
  a_demo/                local interactive selection and drag-editing demo
  a_edit_teacher/        reference (teacher) drag targets for the editing extension
  b_edit/                editing-network staging, training and coordinate export
  c_edit/                registration, rehearsal and audit of the final editing evaluation
  post_freeze/           post-freeze exploration scripts
  run_final_*.py         frozen test controllers (selection and downstream)
  ...                    data building, baselines, audits and packaging tools
src/srepair/
  io/schema.py           per-object file interface (single source of truth)
  preprocess/            rendering, visibility, prompt protocols, simulators, DINOv2 features
  model/                 prompt representations, repair networks, training
  baselines/             neighborhood smoothing, Point-SAM adapter
  eval/                  metrics, bootstrap statistics, downstream LBS edits, test-run logging
  edit/                  drag comparators (LBS, hard/soft ARAP), editing networks A and B, metrics
  demo/                  single-object inference wrapper used by the demo
tests/                   unit and integration tests
```

## Setup

Python 3.11 or later. CPU is enough for inference, evaluation and the demo.

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r envs/requirements-local.txt
```

For GPU training on AWS, install a CUDA build of PyTorch that matches the
driver, then `envs/requirements-aws.txt`. The editing replay uses
`envs/requirements-c-editor-replay.txt`.

Run the tests from the repository root:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py'
```

Run the suite from a git clone. The test-run logger records the current commit
and refuses to run without one, so 12 logging tests fail in an exported archive
that has no `.git` folder. Three mesh-preview tests need `trimesh`.

The demo and teacher scripts carry their own tests next to them
(`scripts/a_demo/test_*.py`, `scripts/a_edit_teacher/test_*.py`).

## Data and checkpoints

The dataset, model checkpoints and per-point prediction archives are not yet
included in this public repository. The team keeps them, with SHA-256
checksums, in its private development repository; contact the authors for
access. Every result folder under `docs/results/` records the names and hashes
of the archives it used.

The dataset was built from two public Hugging Face datasets released under
CC BY 4.0: annotations from
[AuWang/PartNeXt](https://huggingface.co/datasets/AuWang/PartNeXt) at revision
`2723a6430a612203f514e560bfd6e86d47399b12` and meshes from
[AuWang/PartNeXt_mesh](https://huggingface.co/datasets/AuWang/PartNeXt_mesh) at
revision `62f25b9b9313713f5ff854701b0f0446a096c51f`.
`scripts/fetch_partnext_index.py` downloads the pinned annotation index. The
preprocessing stages (rendering, 2D prompts, lifting, DINOv2 features and the
click simulator) are in `src/srepair/preprocess/`. The rebuild ran in the team's
own workspace and is not packaged as a single command.

[docs/handoff/SETUP.md](docs/handoff/SETUP.md) is a historical guide for
installing the team's first prepared archives.

Validate every object folder before use:

```bash
python scripts/validate_object.py --all data/objects
```

To develop without the real data, generate a synthetic object:

```bash
python tests/make_fake_object.py outputs/fake_objects/fake_000 --seed 0
```

## Reproducing the main results

1. **Training and development experiments (E1 to E7).** Commands are in
   [docs/handoff/SETUP.md](docs/handoff/SETUP.md) and the per-experiment result
   folders under `docs/results/`. Model selection used the seen-category
   validation split only.
2. **Frozen test.** The test ran from commit `07b031e` (tag
   `freeze-2026-11-28`) of the private development repository; the files it
   used are bound by SHA-256 in `configs/final_test/`. The procedure is in
   [docs/final_execution_recipe.md](docs/final_execution_recipe.md):
   synthetic and validation rehearsals first, then
   `scripts/run_final_model_registry.py` and `scripts/run_final_downstream.py`.
   The test split was run exactly once; rerunning it is not part of the
   protocol. With the stored probability archives, the published numbers
   can be checked without rerunning any model.
3. **Editing extension.** Reference targets come from
   `scripts/a_edit_teacher/`; network training follows
   [docs/b_edit_aws_runbook.md](docs/b_edit_aws_runbook.md); the held-out
   evaluation is registered and audited with `scripts/c_edit/`.

## Interactive demo

The demo runs locally on CPU and only on registered seen-category validation
objects. It shows prompt generation, repair, mesh display and a drag
comparison of the five editors.

```bash
pip install -r envs/requirements-demo.txt
python scripts/a_demo/serve.py --config /path/to/local-paths.json --port 8768
```

Then open `http://127.0.0.1:8768/`. Weight files, the paths config and the
optional meshes are described in [scripts/a_demo/README.md](scripts/a_demo/README.md).

## Protocol rules

1. Configurations, thresholds and hyperparameters were chosen on the
   seen-category validation split only.
2. Every test-split run is logged with `srepair.eval.run_log.log_test_run`
   before it starts; entries are in `docs/test_run_log.jsonl`.
3. Seeds were registered in [docs/seed_registry.md](docs/seed_registry.md)
   before the final runs.
4. The freeze tag is never moved. A correction would need a new tag and a new
   decision record.
5. Code comments and docstrings are in English.

## Provenance

This repository is a public snapshot of the team's private development
repository at commit `3606f5c`, published with a fresh history. The private
repository keeps the full commit history, the `freeze-2026-11-28` tag and the
release archives. Some documents link to it; those links need access to the
private repository. Audit records under `docs/` are kept unchanged, so the
SHA-256 bindings in `configs/final_test/` still match.

## License

MIT; see [LICENSE](LICENSE).
