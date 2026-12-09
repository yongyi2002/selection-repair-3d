# Point-SAM actual-backend synthetic test rehearsal

The official 311,042,348-parameter Point-SAM checkpoint was strictly loaded and run on two marked copies of previously inspected seen-validation objects. The new explicit test CLI completed both the synthetic seen and synthetic unseen groups, using the original RGB, camera, visibility and click assets. No sealed-test object arrays were opened.

C then evaluated both protocols with frozen per-method thresholds and all stretch/bend × soft/hard edit cells. Each protocol contains both groups and all three methods (raw, smooth16, Point-SAM text-mask adaptation / click output). Three isolated shared-log entries are explicitly synthetic. No training, threshold search, or PCA fitting occurred.

Point-SAM wall time including CLI startup: 6.958 seconds. Model-reported inference time: 5.080 seconds. Text targets: 10; click targets: 17.

The original B/C rehearsal, frozen model source, source assets, production test log and official weights remain unchanged. The 1.244 GB checkpoint is referenced by path/hash, not duplicated. The synthetic manifest was relocated byte-for-byte and verified by the new Point-SAM manifest gate. Commands, stdout, source hashes and input-copy hashes are retained.

**Scope:** This verifies the infrastructure and real backend, not generalization. Both source objects are seen-validation objects; the unseen label is artificial. The 20-resample evaluation is a smoke check and its values must not enter a production results table. CPU-portable operations are not claimed numerically identical to the official CUDA backend; pretraining object overlap remains unresolved.
