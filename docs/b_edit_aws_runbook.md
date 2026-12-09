# Runbook: editing-network screening on one AWS CPU instance

Revision 4, stage 4 (development on seen val). Code and configurations are B's;
this runbook lets any team member execute them. All editing networks (stage 1
and stage 2, networks A and B, every seed) run on the same instance type with
the same environment; each run's audit records the host. No test or held-out
object is read.

## 1. Instance

- Type: `c7a.8xlarge` (32 physical cores, 64 GiB). `c7i.8xlarge` also works.
  Stage 1 runs 5 processes with 4 threads each; the comparator-4 precompute uses
  up to 30 processes. A GPU does not help this model (batch 4, 2,048 points).
- Ubuntu 22.04 LTS (Python 3.10), 60 GB gp3 root volume.
- Keep the instance until stage 2 finishes, so both stages share one host type.

## 2. Environment

```bash
sudo apt-get update && sudo apt-get install -y python3-venv git tmux
python3 -m venv ~/edit-env && source ~/edit-env/bin/activate
pip install --upgrade pip
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 scipy==1.15.3
```

## 3. Code and data

```bash
gh auth login    # the repository is private
git clone --branch yongyi/b-edit-extension https://github.com/yongyi2002/selection-repair.git
cd selection-repair && git log --oneline -1    # must match the commit B announces
mkdir -p ~/data && cd ~/data
gh release download b-edit-run-inputs-v1-20261128 --repo yongyi2002/selection-repair
gh release download a-edit-teacher-train-v4-20261127 --repo yongyi2002/selection-repair -p 'edit_teacher_train_v4.tar.gz'
gh release download a-edit-teacher-val-v4-20261127 --repo yongyi2002/selection-repair -p 'edit_teacher_val_v4.tar.gz'
sha256sum b_edit_run_inputs_v1.tar.gz edit_teacher_train_v4.tar.gz edit_teacher_val_v4.tar.gz
```

Expected SHA-256:

| File | SHA-256 |
| --- | --- |
| `b_edit_run_inputs_v1.tar.gz` | `43c056aba92bb2ed727d7a56be1336ade9910b5f5dd5e2672a4882a7f68a3d1a` |
| `edit_teacher_train_v4.tar.gz` | `d0e8bc3f3852c2234d20c2df5fd5827d195c1ad11cad9f2656324dad94de8c87` |
| `edit_teacher_val_v4.tar.gz` | `e28e5124c6b3ebd284c83de1f792e3d75c8aba2607cd97dfa3136a0c2024fd86` |

```bash
for f in *.tar.gz; do tar -xzf "$f"; done
```

The input bundle holds the 345 seen train/val object folders (only the files
the code reads), B's cross-fitted probabilities, the three frozen B02 click
runs, C's lambda `FREEZE.json` (lambda_h 100, lambda_a 1) and A's frozen
held-out list.

## 4. Preflight and configs

Run everything inside `tmux` from the repository root with the venv active.

```bash
cd ~/selection-repair && export PYTHONPATH=src
IN=~/data/b_edit_run_inputs_v1
TR=~/data/edit_teacher_train_v4
VR=~/data/edit_teacher_val_v4
RUNS=~/edit_runs
python -m unittest tests/test_edit_b_networks.py tests/test_edit_crossfit.py tests/test_c_edit_comparators.py tests/test_c_edit_metrics.py tests/test_c_edit_selection.py
python scripts/b_edit/stage.py preflight --inputs $IN --train-refs $TR --val-refs $VR
python scripts/b_edit/stage.py configs --inputs $IN --train-refs $TR --val-refs $VR --runs $RUNS
```

Preflight checks package versions, every bundle and reference file hash, the
registered FREEZE/held-out/manifest/cross-fit hashes and the B02 checkpoints.
Stop and report if it prints `FAILED`.

## 5. Comparator-4 precompute (network B's residual base)

```bash
python -m srepair.edit.b_soft train --config $RUNS/configs/soft.json --freeze $IN/FREEZE.json --out $RUNS/soft_train --workers 30
python -m srepair.edit.b_soft val   --config $RUNS/configs/soft.json --freeze $IN/FREEZE.json --out $RUNS/soft_val   --workers 30
```

About 5 to 10 minutes in total; each prints one progress line per object.

## 6. Stage 1: seed-0 screening (5 runs in parallel)

```bash
bash scripts/b_edit/run_parallel.sh $RUNS $RUNS/configs/stage1_*.json
```

Networks A and B at learning rates 1e-3 and 3e-4, 20,000 updates each, scored
on seen val at 10,000 and 20,000; plus a separate 10,000-update run of A at
1e-3 that must equal the 10,000 snapshot bit for bit. A progress table prints
every minute. Expected 40 to 60 minutes. Then:

```bash
python scripts/b_edit/stage.py select --runs $RUNS
```

This applies the registered rule: per network, the lowest seen-val balanced
error (ties within 1e-4 to fewer updates, then lr 1e-3); stop if neither
selected setting is below comparator 4 (0.2017024). It writes
`$RUNS/selection.json`.

- `decision: stop`: do not run stage 2 and do not touch the held-out set.
  Send the results (step 8) and report.
- `decision: continue`: it writes the stage-2 configs.

## 7. Stage 2: seeds 1 and 2 for both selected settings

```bash
bash scripts/b_edit/run_parallel.sh $RUNS $RUNS/configs/stage2_*.json
python scripts/b_edit/stage.py summary --runs $RUNS
```

Network B stays primary even if only network A passed. The summary aggregates
seen val over editing seeds 0 to 2 for both networks.

## 8. Return results

Comparator-4 caches are large and recomputable; return their metadata only.

```bash
cd ~ && cp edit_runs/soft_train/soft_meta.json edit_runs/soft_train_meta.json \
  && cp edit_runs/soft_val/soft_meta.json edit_runs/soft_val_meta.json \
  && tar -czf edit_runs_v1.tar.gz --exclude=edit_runs/soft_train --exclude=edit_runs/soft_val edit_runs
sha256sum edit_runs_v1.tar.gz
```

Publish the archive (for example as a release on `yongyi2002/selection-repair`)
and send its SHA-256 to B. B checks the results; C then performs the
independent checkpoint replay on seen val. The held-out evaluation runs only
after that replay passes. Stop the instance when done.

## Failure handling

A failed run keeps its log in `$RUNS/logs/`. Do not delete rows, edit configs
or rerun with other settings; report the log to B. Outputs are never
overwritten, so a rerun needs a new runs directory and is recorded as such.

## 9. Coordinate re-export for the stage-5 replay

`b_train.evaluate` saved metrics only, so revision 4's replay comparison of
coordinates before and after control clamping had no saved coordinates to
compare against. `scripts/b_edit/export_coordinates.py` reloads the six
selected checkpoints and repeats the seen-val loop unchanged. Its outputs are
**coordinates re-exported from fixed checkpoints**, not the outputs saved at
training time, and must be named that way everywhere. No training, no held-out
or test object.

It runs on the retained instance (same type, same `~/edit-env`, same EBS) so
that the original comparator-4 val cache and host are reused.

```bash
cd ~/selection-repair && source ~/edit-env/bin/activate
git fetch && git checkout <commit B announces>
git diff --stat 1a6454542c22208984288db32b73d6579edff4f5 HEAD    # only this runbook and export_coordinates.py
pip freeze | diff - <path to the published environment_freeze.txt> && echo env-unchanged
ls ~/edit_runs/soft_val/soft_meta.json ~/edit_runs/soft_val_meta.json ~/edit_runs/selection.json
df -h ~    # about 30 GB free: 13 GB export plus 13 GB archives
```

If `~/edit_runs/soft_val` is gone, stop and report to B: a recomputed cache
would not be the one the checkpoints were scored with.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python scripts/b_edit/export_coordinates.py --runs ~/edit_runs --out ~/coord_export_v1 --workers 6 2>&1 | tee ~/coord_export_v1.log
```

Six processes with 4 threads each, about 10 minutes; one progress line per
object and checkpoint. Before writing anything the script checks that the
model, feature and metric code hashes equal the training audit, every
checkpoint hash equals `results.json`, and every comparator-4 val file equals
the hashes the training run recorded. It ends with one `bitwise` flag and the
largest metric difference per checkpoint. On this host type all six are
expected to be `true` with difference 0; any other outcome is reported as is,
never rerun with other settings.

Outputs in `~/coord_export_v1`: `coordinates/<A|B>_seed<k>/<object>.npz`
(`raw_positions` and `clamped_positions`, `[targets x 3 repair seeds, 16 drags,
2048, 3]` float64 as scored, with `target_ids`, `repair_seeds`, `editing_seed`,
`drag_indices`), `constraints.json` (per object the `points.npy` SHA-256 and
per target the control indices and drag vectors), `metrics/`,
`metric_comparison.json`, `export_receipt.json` (code, checkpoint, config,
input and cache hashes, host, `pip freeze`), `packing/` and
`FILES_SHA256.json`.

Package by object groups (each archive below 1.8 GB) and publish:

```bash
mkdir ~/coord_release && cd ~/coord_export_v1
tar -cf ~/coord_release/coord_meta.tar --exclude=./coordinates .
for f in packing/part_*.txt; do tar -cf ~/coord_release/coord_$(basename "$f" .txt).tar -T "$f"; done
cp ~/coord_export_v1.log ~/coord_release/ && cd ~/coord_release && sha256sum * > SHA256SUMS && cat SHA256SUMS
gh release create a-edit-coord-reexport-v1-20261128 --repo yongyi2002/selection-repair --prerelease \
  --target <commit B announces> --title "Editing networks: coordinates re-exported from fixed checkpoints (seen val)" \
  --notes "Coordinates re-exported from the six fixed selected checkpoints on seen val. Not the outputs saved at training time. No training, no held-out or test object." \
  ~/coord_release/*
```

Send the release link and the `SHA256SUMS` hash to B and C, then stop the
instance. C compares these arrays with C's replay coordinates, keyed by
checkpoint, object, target, repair seed and drag; the file layout matches C's
replay export.

## 10. Revision 5: zero-weight regression, screening and confirmation

Run only after revision 5 is confirmed by all three roles in
`docs/decisions.md` (branch `yongyi/b-model-experiments`). Train split and seen
val only; no held-out or test object is read. Cost ceiling set by A: USD 6 of
instance time. If the run will exceed it, stop and report; the batch is then
incomplete and is not rerun with other settings.

Same instance type, `~/edit-env`, and the revision-4 EBS volume: the revision-4
runs directory `~/edit_runs` supplies `base.json` and the comparator-4 caches
`soft_train` and `soft_val` (same lambda and data seed), so nothing is
recomputed.

```bash
cd ~/selection-repair && source ~/edit-env/bin/activate
git fetch && git checkout <commit B announces>
git worktree add ~/rev4code 1a6454542c22208984288db32b73d6579edff4f5    # revision-4 code for the regression
ls ~/edit_runs/base.json ~/edit_runs/soft_train/soft_meta.json ~/edit_runs/soft_val/soft_meta.json
df -h ~    # about 20 GB free: seen-val coordinates are about 2.2 GB per scored run
export PYTHONPATH=src
python -m unittest tests/test_edit_b_rev5.py tests/test_edit_b_rev5_regress.py tests/test_edit_b_rev5_select.py tests/test_edit_b_networks.py tests/test_edit_crossfit.py
python scripts/b_edit/stage.py r5configs --runs ~/edit_runs --r5 ~/edit_runs_r5
```

If space is short, the coordinate re-export folders from section 9 may be
removed once their release is confirmed; nothing else.

### 10.1 Zero-weight regression (about 25 minutes)

Revision-4 code and revision-5 code with both weights at zero each train
network A and network B for 1,000 updates, then score seen val.

```bash
(cd ~/rev4code && bash scripts/b_edit/run_parallel.sh ~/edit_runs_r5 ~/edit_runs_r5/configs/regress_old_*.json)
bash scripts/b_edit/run_parallel.sh ~/edit_runs_r5 ~/edit_runs_r5/configs/regress_new_*.json
python scripts/b_edit/stage.py r5regress --r5 ~/edit_runs_r5 --new-commit <commit B announces>
```

`r5regress` passes only for the formal regression, and must run from the clean
checkout of the announced commit. For both networks and both code versions it
checks the completed artifacts, not only their names: config with 1,000
updates, no smoke run and no data-count limit, and the registered network,
learning rate, seeds and snapshots; the checkpoint's own update count (1,000)
and embedded config equal to `config.json`; a training trace ending at 1,000;
`results.json` scored at 1,000 updates only, with checkpoint and
`val_rows.json` hashes equal to the actual files; clean working tree, no
held-out or test read, and the revision-4 source plan. The old runs must be
`1a64545` with the revision-4 code hashes; the new runs the announced commit
with the code hashes of the checkout running `r5regress`, both weights zero and
otherwise identical configs. Seen-val coverage must be exactly the archived
revision-4 population: 22,032 unique conditions (55 objects, 459 targets,
repair seeds 0 to 2, 16 drags), the same metric names, all finite. Old and new
must have byte-identical checkpoint state dictionaries (keys, dtypes, shapes,
bytes; numeric equality is reported separately), equal training traces and
byte-identical `val_rows.json` files. Every failed check is listed under
`problems` in `regression.json`. If it prints `FAILED`, stop: do not run 10.2, and send
`regression.json` and the logs to B. A local or shortened run never replaces
this step.

### 10.2 Screening, seed 0 (45 to 60 minutes)

```bash
bash scripts/b_edit/run_parallel.sh ~/edit_runs_r5 ~/edit_runs_r5/configs/screen_*.json
python scripts/b_edit/stage.py r5select --runs ~/edit_runs --r5 ~/edit_runs_r5
```

Four network-B settings, `alpha` and `beta` in {0.5, 2}, 20,000 updates each.
`r5select` first validates all four runs in full: the generated config
(network B, seed 0, the registered alpha and beta, coordinates on), 20,000
completed updates in checkpoint, trace and results, native file hashes, the
announced commit and code hashes recorded by the regression, the revision-4
source plan, all 22,032 conditions, and raw and clamped float64 coordinates
for every condition in evaluation order. It then re-aggregates the rows over
the accepted population and requires the saved means to match. Selection uses
the re-aggregated means and writes `r5_selection.json`.

- `decision: incomplete` (exit `FAILED`): a candidate is missing or does not
  validate. No selection is made and no confirmation config is written; the
  batch is incomplete and the remaining candidates are never selected among.
  Report to B.
- `decision: stop`: revision 5 ends. Do not run 10.3. Return results (10.4).
- `decision: continue`: it writes the two confirmation configs.

### 10.3 Confirmation, seeds 1 and 2 (40 to 60 minutes)

```bash
bash scripts/b_edit/run_parallel.sh ~/edit_runs_r5 ~/edit_runs_r5/configs/confirm_*.json
python scripts/b_edit/stage.py r5summary --runs ~/edit_runs --r5 ~/edit_runs_r5
```

`r5summary` validates the three runs of the selected setting as `r5select`
does and aggregates them over the same accepted population; an invalid run
makes the confirmation batch incomplete. The summary gives seen-val means only. The registered confirmation (paired
bootstrap against comparator 4) is C's.

### 10.4 Return results

The metadata archive holds every config, log, `results.json`, `val_rows.json`,
checkpoint, `regression.json`, `r5_selection.json` and the summary. Coordinates
of the selected setting's three runs go in separate archives below 1.8 GB each.

```bash
cd ~ && tar -czf edit_runs_r5_meta.tar.gz --exclude='*/coordinates' edit_runs_r5
mkdir -p ~/r5_release && mv edit_runs_r5_meta.tar.gz ~/r5_release/
SEL=$(python -c "import json; s=json.load(open('edit_runs_r5/r5_selection.json'))['selected']; print('' if s is None else 'B_a%g_b%g' % (s['alpha'], s['beta']))")
if [ -n "$SEL" ]; then
  for d in edit_runs_r5/screen/${SEL}_seed0 edit_runs_r5/confirm/${SEL}_seed1 edit_runs_r5/confirm/${SEL}_seed2; do
    ls $d/updates_20000/coordinates/*.npz | sort > /tmp/list
    split -n l/2 -d /tmp/list /tmp/part_
    for p in /tmp/part_0*; do tar -cf ~/r5_release/coord_$(basename $d)_$(basename $p).tar -T $p; done
    rm /tmp/part_0*
  done
fi
cp ~/edit_runs_r5/logs/*.log ~/r5_release/ 2>/dev/null; cd ~/r5_release && sha256sum * > SHA256SUMS && cat SHA256SUMS
```

Publish `~/r5_release/*` as a pre-release `a-edit-r5-aws-v1-<date>` on
`yongyi2002/selection-repair`, targeting the commit used, and send the link and
the `SHA256SUMS` hash to B and C. Stop the instance. Coordinates of the
unselected screening settings stay on the volume until C's replay is done.
