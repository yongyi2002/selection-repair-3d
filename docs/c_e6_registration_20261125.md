# Provisional C/E6 registration — 2026-11-25

## Current execution authorization

The earlier execution hold below is historical. The user subsequently authorized
training in their own AWS account and explicitly approved completing all 18 runs
with total incremental cost at most USD 5, extending the earlier 2.5-hour total
allowance. No Xinyi resources are used. Execution is explicitly CPU on
`c6i.xlarge` in `us-east-2`, because the checked GPU quotas were zero. Scientific
settings remain unchanged. See [the own-account execution record](c_e6_own_aws_execution_20261125.md).

## Question and scope

Compare the unchanged B small repair network with the README-default PointNet++ repair backbone under the same input, source, supervision, sampling schedule and 4000 optimizer updates. This is an architecture comparison, not a parameter-matched or compute-matched claim. All results here are development/seen-validation results; the final project freeze remains November 28. No test arrays are included in the execution payload.

## Frozen arms and execution order

Scientific scope includes both click and text: 18 new PointNet++ models trained from random initialization. Each protocol has seed 0: b_dino, a_no_dino, sim; then the same three arms for seed 1; then seed 2. The initial click-only nine-run registration remains preserved. At registration, paid execution was paused; the later own-account authorization is recorded above. B supplies the corresponding small-model references; C does not replace training with a pretrained Point-SAM checkpoint.

| Arm | B reference | Training prompts | DINO | New backbone parameters |
|---|---|---|---|---:|
| b_dino | E2/{protocol}/b_dino | real raw | PCA64, global train-only scale | 178689 |
| a_no_dino | E2/{protocol}/a_no_dino | real raw | none | 172545 |
| sim | E3/{protocol}/sim | v2.1 simulated | none | 172545 |

Text data gate satisfied on 2026-11-25: the user relayed Xinyi's explicit confirmation that there is no approved V3 and that the full V2 prompts plus simulator v2.1 remain frozen. The confirmation names calibration SHA-256 629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471 and verified_hashes.json SHA-256 c0a286042e0a509fe9498177048e9c2395593e9219e31415150301ab1061b685. This is a relayed team confirmation, not a message sent by this agent. It satisfies the text-data scope gate only; it does not authorize borrowing Xinyi's account/instance or incurring charges. The exact confirmation is recorded in the new 18-run plan's text_v2_confirmation field.

## Configuration inheritance

Each run starts from its own B config.json. Permitted changes for a full run are backbone=pointnet2, explicit execution device, output/data paths, and replacing an implicit PCA fit with B's byte-identical saved full-train PCA. Steps remain 4000; batch size 4, Adam learning rate 0.001, zero weight decay, BCE plus soft Dice with weights 1 and 1, 2048 points, 4 threads, direct head and parameter_matched=false. PointNet++ uses centroids [256,64], radii [0.2,0.4] and 32 neighborhood samples. No B model implementation is modified.

Each process restarts from its declared seed. B's object-balanced, then target-uniform sampler and separate source/augmentation RNGs are unchanged. Runtime audits must retain sample_schedule_sha256, updates, source counts, source/validation input hashes and split IDs. Matching these fields is necessary for a paired comparison; numerical backend differences remain disclosed.

## Data and PCA provenance

Use all 290 seen training and 55 seen validation objects from the fixed 500-object manifest. The payload contains only these 345 object folders: geometry, targets, raw and v2.1 simulated click/text prompts, visibility, and original 384-D DINO features. The training loader projects DINO to 64 dimensions using B's original PCA and divides every PC by the population standard deviation of PC1 over visible training points. This single scale is 10.693102285014964; neither PCA nor scale uses validation/test points.

- Full manifest SHA-256: `70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b`
- Dataset status SHA-256: `376837d32d3db2856e585446ca2248a2bcde33116c5b55e93960e2b8f13821e4`
- Calibration SHA-256: `629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471`
- Original B PCA SHA-256: `4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913`
- B model-code source commit: `79dfa29c3fe0a70264bc7b2e05655af07e53d8be`
- Per-source-file hashes are checked against `docs/c_integration_provenance.json`; all payload files are frozen in `PAYLOAD_MANIFEST.json` before cloud execution.

## Threshold and evaluation protocol

After each 4000-step run, retain float32 validation probabilities and select the output threshold on identity seen validation only from [0.1,0.2,0.3,0.4,0.5,0.6,0.7], maximizing category-macro IoU. On exact ties B prefers the threshold closest to 0.5, then the smaller value. Evaluation always uses real prompts, including for the sim training arm. Report the threshold-selected and common-0.5 comparisons separately; do not select architectures or thresholds from test performance. Preserve per-object results and all three seeds rather than selecting the best seed.

## Runtime and failure protocol

The first job starts with a separate 100-step PointNet++ timing run for its first registered configuration: text b_dino seed 0 in the combined 18-run plan (click b_dino in the historical click-only plan). This benchmark uses all admitted train/val data and is discarded as a training initialization. Every full model starts fresh. Benchmark logging is every 25 steps; full runs inherit B's 1000-step log interval. Extrapolate training time plus measured setup/validation cost, multiply by 1.5, and reserve 120 seconds for shutdown/export. Admit one complete 4000-step run at a time, not the sum of all 18. Never reduce steps to fit the budget.

An explicit CPU execution is valid and recorded as CPU. CUDA requests fail if CUDA is unavailable; no silent fallback is allowed. Keep completed checkpoints, scores, full subprocess logs and an ordered unfinished_runs list if time expires. Further jobs use the remaining registered arm/seed identities, without changing their configuration. A benchmark-only job cannot be reported as completion of the 18-run study.


## Historical execution hold and updated plan

The 18-run CUDA plan was prepared locally without --run at outputs/c_e6_click_text_registration_20261125/plan.json. It contains one fresh 100-step benchmark and 18 fresh 4000-step runs. The unchanged runner canonicalizes protocol order to text then click, so this combined plan executes text's three arms then click's three arms within each seed. If the approved borrowing window prioritizes click, use the existing per-protocol job option; all configurations and fixed per-protocol seed/arm identities remain unchanged.

No model code, source data, PCA or training budget changed. No AWS API call, connection to Xinyi's instance, environment mutation or training was performed for this update. The already verified 819 MiB payload remains unchanged; this registration update and the new plan are separate metadata/code-patch delivery items. A proposed borrowed-GPU procedure and an explicitly unapproved cost cap are recorded in docs/c_e6_gpu_execution_proposal_20261125.md. Environment checks and a real 100-step GPU measurement must precede any claim about GPU completion time.

## B reference configuration hashes

| Reference | config.json SHA-256 |
|---|---|
| E2/text/b_dino/seed0 | `5af94d412803281f1e5918acf9ab94c00d35e0518d68946428ea76aa251c2705` |
| E2/text/a_no_dino/seed0 | `b5d1ba55dcf722e66e563c22722298a2af5125e6c27d0fbecbd1e1d55c4127ff` |
| E3/text/sim/seed0 | `e1e3d76c4bc415f11e3d6e0028cf5667551c0af576a7b8e1d9fa77b75b6e0a95` |
| E2/text/b_dino/seed1 | `d7a8aac6981766cc66674a2308d8670c71ef8d76868e1171a7971a818ef79060` |
| E2/text/a_no_dino/seed1 | `055d41f28b781153ebc72a9ae680ef0853e83b2c8f3ef9888b5a5215bd1b9bde` |
| E3/text/sim/seed1 | `744640a452cc5792c7e9cea75ecb29a13832faae3cd51f8a69b23742f95472f6` |
| E2/text/b_dino/seed2 | `44578c372516ea3b908b500ec395421fbe55a53e3edeccec2414ee07e88f2fdb` |
| E2/text/a_no_dino/seed2 | `f290afa53e6fad79ac6130a5879876315d7f20ec519ee641945e4a775fb9e861` |
| E3/text/sim/seed2 | `925d4ca5ae79ea501f209f2bfbc558a9b8466d46b11b429e23edb8a4fb8e77b4` |
| E2/click/b_dino/seed0 | `38c4b7f6813c4a6d1b49c9417146f7525c7c919b615f2fc2e3706133bea3dd1e` |
| E2/click/a_no_dino/seed0 | `0eb48e48e009b1bede81aa99f83936ef0a1b7dcc26dbdc7c8750275b83b7770d` |
| E3/click/sim/seed0 | `0079ec1534c21d2394b45bf8a918eeb40363e4ec8877cab8364447789e8257d7` |
| E2/click/b_dino/seed1 | `6686eeba06410d75a2f9d60546afbddccda4ce8deb72629261599f96cf147fc3` |
| E2/click/a_no_dino/seed1 | `0a9ae2e6d54753c68383617471e904894517009d6aecef7ffd7212ddd1ce963b` |
| E3/click/sim/seed1 | `160446a10331c3255de465722a2699d500f77e71529fdf9985ba67b7d74d922b` |
| E2/click/b_dino/seed2 | `ac55cfb6d46162105ce823d18d900f76e9c9ce4f867bd4fdb5221face608f5ca` |
| E2/click/a_no_dino/seed2 | `40ed652de972ddf8527139622e2af2d8fe8166e4fd40f7520a6bba964a957f0c` |
| E3/click/sim/seed2 | `3111b4d1121eba1dcea7b7ac4bc4521a67cf0991c1abb6230996815003b43a31` |
