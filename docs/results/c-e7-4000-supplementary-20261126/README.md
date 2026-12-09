# Supplementary AWS 4000-update E7 controls

**All nine fresh training runs, artifact checks and actual checkpoint replays are complete. This is supplementary development evidence, separate from B's 8000-update current click main/E7 batch.**

One new c6i.xlarge CPU instance trained p025/p050/p100 × seeds 0/1/2, each 4000 updates, with the historical pinned AMI/software and subset-specific train-only PCA/scaling. The newly trained p100 is a same-instance control and does not replace either historical E6 or the later B 8000 batch. The 100-step timing benchmark never contributes to the scientific table.

| Training objects | Category-macro IoU | 95% object interval |
|---:|---:|---:|
|74|51.96%|48.51–55.33%|
|145|52.16%|48.49–55.82%|
|290|54.40%|50.47–58.10%|

[Independent audit](REPORT.md) · [All seed results](per_run.csv) · [All paired contrasts](paired.csv) · [Execution/source/transfer receipt](EXECUTION_RECEIPT.json). Statistics use saved original probabilities and 5000 category-stratified object draws after averaging seeds within object. The 290-minus 145 difference is +2.24 percentage points [1.44,3.04]; 145-minus 74 has an interval crossing zero. These are reused-validation development intervals and do not establish training saturation.

All nine frozen checkpoints were reloaded with the exact 79-model snapshot at `ee1638756dc7bae136bf6bd6da8747ca31848389`. All 495 replayed arrays were numerically close but none were byte-identical across the Linux/Mac environments; maximum absolute probability difference 3.49e-6, frozen-threshold mask differences 0 and every target IoU/precision/recall difference 0. Original weights, saved probabilities and source remain unchanged. No final-test arrays were read.

The result archive's 45,378,018 bytes and SHA-256 matched the CloudShell copy. The instance was observed stopped at 07:43:45 UTC and rechecked stopped after authentication recovery; the failed browser download attempts never restarted compute. Local transfer completed through a short-lived private artifact link, not a public bucket. Temporary signing capabilities are absent from all published artifacts.

![Complete fixed-budget curve](click_learning_curve.png)

[Vector PDF](click_learning_curve.pdf).

[The development release](https://github.com/yongyi2002/selection-repair/releases/tag/c-yunxiang-e7-4000-20261126) provides the nine-model ZIP, clean audit ZIP, original-layout raw archive, immutable prelaunch plan and checksums. The raw archive retains the excluded timing benchmark as archival evidence; the formal model ZIP excludes it.
