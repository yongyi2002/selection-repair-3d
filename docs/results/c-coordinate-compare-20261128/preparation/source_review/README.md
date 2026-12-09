# C static review of B's coordinate re-export

Reviewed source: `6f49c94:scripts/b_edit/export_coordinates.py` and runbook section 9, against training source `1a6454542c22208984288db32b73d6579edff4f5` and C replay source `d44c496:src/srepair/edit/c_editor_replay.py`.

Scope: Git/text reads only. This review did not launch AWS, execute a forward pass or solver, train a model, or open original-test/new-held-out arrays. It does not certify a delivered coordinate package: the parent task's release discovery had not yet found the announced release when this review began.

## Finding

The re-export's numerical evaluation loop is equivalent to the original saved-metric evaluation, apart from capturing coordinates and omitting forward timing. No change to numerical source is required for C to compare the eventual export, provided C independently enforces the complete input, condition and package checks below. The script's summary flags alone are insufficient as a complete admission receipt.

`git diff --name-only 1a6454542c22208984288db32b73d6579edff4f5 6f49c94` contains exactly the runbook and the new export script. All inspected numerical and data-source files, including the frozen solver and DINO projection dependencies, have identical source SHA-256 values. Git object IDs, resolved commits and full source-blob SHA-256 values are recorded in `source_blob_sha256.json`.

## Numerical and schema equivalence

- Both implementations call the unchanged `open_split(cfg, 'val')`, which selects only manifest rows with `split == 'val'` and `seen == true`, and uses the frozen full-train PCA/scale and the three B02 repair runs. Neither evaluation path opens the training or held-out split.
- The order is sorted object IDs, valid target IDs from the reference audit, repair seeds `(0, 1, 2)`, then 16 drags. No point reordering, resampling or coordinate alignment is introduced.
- A uses the original 75 input columns; B uses 78, with original-cache displacement divided by each drag length. Both convert model output from float32 to float64, multiply by drag length, and add the original float64 points.
- Both preserve pre-clamp positions and set exactly `pred[controls] = xyz[controls] + drag` before calling the same `evaluate_drag`, with the pre-clamp positions passed as `raw_predicted_positions`.
- The new NPZ coordinate arrays have the same axes and float64 semantics as C's retained arrays. Incoming files additionally contain `editing_seed` and `drag_indices`; C's original files do not. C must obtain its editing seed from the checkpoint key and its drag index from the registered axis rather than demand identical NPZ field sets.
- Compare conditions by `(checkpoint identity, object_id, target_id, repair_seed, drag_index)`, not by an assumption that rows arrived in the same order. The common-invalid target remains excluded for every checkpoint and method.

## What the export already checks

1. The selected decision is `continue` and all six run paths are derived from `selection.json`.
2. The runtime numerical code hash map equals each run's training audit. Each checkpoint hash equals its archived `results.json` entry. The checkpoint's embedded config and update count must equal `config.json` and the selected update count, and `load_state_dict` uses strict loading.
3. Crucially, in production mode the archived `runs/soft_val_meta.json` **must exist and have exactly the same file hash** as the retained cache's `soft_meta.json`. Every listed cache file for the selected object IDs is rehashed. Any mismatch or missing archived metadata stops the script. The equality is not merely informational: line 288 explicitly rejects a missing/false metadata-equality flag.
4. The output directory must be new. All generated files are indexed by SHA-256, and the receipt records code, checkpoints, configs, archived metric files, constraints, selected input identities and environment information.

The `--remap`, `--keys` and `--val-limit` options make a run a smoke run, which bypasses the production cache-equality gate. C must reject any delivered production reference with `smoke: true` or nonempty remap/limit.

## Checks C must add independently

These are limitations in the self-contained receipt, rather than evidence that the announced run is wrong.

1. **Exact expected coverage.** The script does not hard-code 55 original seen-val objects, 459 common-valid targets, 3 repair seeds and 16 drags. It also builds the archived metric lookup with a dict comprehension, which would hide duplicate keys. Require 22,032 unique rows in both archived and re-exported metrics per checkpoint, exact registered key sets, 132,192 total conditions, and 330 distinct coordinate files. Require both `covers_all_archived_rows` and `all_metrics_bitwise_identical` when describing full exact metric replay; the second flag does not imply the first.
2. **Bind receipts to the accepted original archive.** Check the six selected checkpoint hashes, all six configs, archived `val_rows.json`, `selection.json`, `results.json` and `soft_val_meta.json` against C's already accepted training package. Comparing a checkpoint only to the adjacent `results.json` is not an independent provenance check. Check each run's network/seed/lr/update count against A/B seed 0/1/2 at lr 0.0003 and 20,000 updates.
3. **Complete input binding.** The export records some input hashes from the first config only; repair probability directories are named but their per-object probability bodies are not hashed by this script. C must bind all six input configurations and the actual original seen-val object/target/point-order identities to its accepted plan. Check reference files, PCA and scale, DINO input arrays, visibility, repair probabilities and the original manifest against already frozen inputs. The unchanged `open_split` checks PCA/scale consistency but is not a full package revalidation.
4. **Original soft-cache coverage.** Match `soft_val_meta.json` itself to the copy in C's accepted AWS package; require exactly the expected 1,377 valid target/repair NPZ entries, not merely zero mismatches among whatever entries a metadata file happens to list. The original cache is a required input. A locally recomputed cache is not a substitute for its provenance, even if later numerical agreement is close.
5. **Finite values and key uniqueness.** Reject nonfinite arrays/metrics, duplicate target/repair rows, unexpected fields affecting condition identity, duplicate metric keys, missing or extra objects, inconsistent point counts, wrong dtypes and inconsistent drag/control values. Validate the control-point clamp itself against the bound original points and drags.
6. **Meaning of “bitwise”.** The script implements metric equality as Python numeric `value != old_value`, not an IEEE-754 byte comparison. This is exact scalar numeric equality; it does not distinguish signed zero. C should use that precise label, independently recompute maximum/RMS numerical metric differences, and reserve byte identity for verified file/array bytes. Saved coordinate values were not available historically, so exact metric equality does not prove historical coordinate identity.
7. **Host identity.** `same_host_signature_as_training` compares platform, machine architecture and Python version only. It does not prove the EC2 instance ID/type, EBS identity, CPU model, exact package environment or original cache survival. Use A's retained-instance execution log/environment snapshot and hashes for those claims. Do not infer them from the boolean.

## Coordinate-comparison contract

Before consuming the release, record the verification code and any numerical acceptance tolerance. Do not choose a tolerance after observing coordinate differences. Independently verify archive checksums, safely extract files, and verify the internal file index before reading coordinate arrays.

For every registered condition compare the re-exported and already retained C arrays before and after clamping. Report full-array maximum absolute and RMS component differences, maximum pointwise Euclidean difference, and their drag-length-normalized versions, both globally and by checkpoint. Include counts, worst-case condition identities, point-order hashes, constraint equality and post-clamp control checks. Do not estimate the maximum or RMS from a sample. Compare decoded arrays, not NPZ file SHA values: different container bytes alone are not numerical disagreement.

Keep the original C replay receipt unchanged. Publish a separate supplement for the new comparison and distinguish:

- original archived AWS metric rows;
- **coordinates re-exported from fixed checkpoints** on the retained AWS instance;
- C's already retained independent replay coordinates.

Even a perfect comparison cannot recreate coordinates that were not saved during training. It establishes pointwise agreement with a new fixed-checkpoint re-export, while preserving the documented historical omission. Differences must be reported without rerunning, retuning, selecting another checkpoint or opening the new held-out set.

## Current dependency

There is no static numerical-loop blocker found. Runtime coordinate validation remains pending delivery of the actual release, external checksums, execution log, complete receipt and arrays. Until those artifacts pass C's checks, this source review is preparation, not completion of the coordinate replay gate.
