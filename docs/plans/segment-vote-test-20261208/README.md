# Segment-vote supplementary test registration (user-directed execution)

Status: **confirmed by direct user instruction**, 2026-12-08. The user said
"别演练了直接跑啊！" (skip rehearsal and run directly). This supersedes the
proposal's A/B confirmation and AWS rehearsal prerequisites for this batch.
No A/B human confirmation or AWS rehearsal is claimed. The prior full local
seen-val replay remains recorded. The fixed methods, inputs, thresholds,
statistics, unique logging and failure rules are unchanged. A hash-bound
`USER_DIRECT_RELEASE.json` carries the exact instruction and execution commit.

## New computation to be performed on AWS

This is an actual new baseline evaluation, not a substitution of validation
numbers. On the original 155 test objects (55 seen-category / 100 unseen-category):

1. Generate 155 geometric partitions using the frozen normal/curvature rule.
2. Generate 155 GT-instance partitions, labelled **oracle diagnostic reference**.
3. Vote from the raw prompt and visible points for each protocol and partition.
4. Save 620 new float32 probability arrays (four configurations × 155 objects)
   with point/target-order sidecars.
5. Apply the already chosen output thresholds and score 3,644 new method-target
   records: two methods × (674 text targets + 1,148 click targets).
6. Produce seen/unseen category-macro IoU, precision, recall and the registered
   paired differences. There is no training or new parameter selection.

Only the **existing comparison methods** reuse their original scored records:
Raw, Smooth16, Point-SAM and the three text/click main-model seeds. Reuse of
those old records does not replace any new segmentation, vote or scoring.

## Frozen configurations

Numerical method source: B's `6e4a675ae9b4f97ea03d1c1c43348d5e96e1739d`.
`src/srepair/baselines/segment_vote.py` is unchanged.

| Configuration | Text threshold | Click threshold | GT used in generating predictions |
| --- | ---: | ---: | --- |
| `segvote` | 0.5 | 0.3 | no |
| `segvote_oracle` | 0.6 | 0.4 | instance partition only; diagnostic |

Geometric constants: 16-NN including self, normal-angle limit 10 degrees,
surface variation at most 0.1 at both edge endpoints, and merge threshold
8 points. Normals are unoriented; adjacency uses absolute normal dot products.
Both chosen values are boundaries of their original train-selection grids;
neither grid is expanded. Train selected the geometric parameters; seen-val
selected the output thresholds. Test does not select any setting.

## Inputs and saved comparisons

`REGISTRATION.json` binds explicit IDs and eight file hashes per object. It
does not discover objects by opening every metadata file. The files are points,
metadata, real text/click scores, text/click visibility, and text/click GT masks.
No simulated prompt, image, DINO feature, mesh, model checkpoint or test result
is an input to geometric partitioning. GT is read for scoring and for the
separately identified oracle partition, after geometric predictions are formed.

- Original manifest SHA-256: `70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b`.
- V2.1 verified-hash index: `c0a286042e0a509fe9498177048e9c2395593e9219e31415150301ab1061b685`.
- Existing comparison records: `frozen-references.json.gz`, with file hash bound
  in the plan. They were extracted from the completed frozen run; the extraction
  receipt records original source hashes and native-main parity. Deterministic
  comparison methods are not copied into three artificial seeds.
- Original selection-test tag remains `freeze-2026-11-28` at `07b031e...`.
  It will not be moved or relabelled. A new supplementary execution tag is proposed:
  `supplement-segvote-2026-12-08-v1`.

## C verification already completed

- Original six synthetic method tests and 12 controlled-runner tests pass.
- Explicit-ID replay uses all 55 seen-val objects, 239 text / 460 click targets.
- Raw, smoothing, geometric vote and oracle vote reproduce every saved B overall
  and category mean exactly; all 55 partition counts match.
- C exported 220 unthresholded float32 probability files. Their hashes are
  registered for the complete AWS validation rehearsal. This is parity with C's
  independently reconstructed cache; B's original probability files were not
  available, so original-B bytewise probability parity is not claimed.
- Tests reject an unconfirmed plan, missing/mismatched release, dirty checkout,
  changed source/point identities, wrong runtime, reused batch paths and mismatched
  seed/target sets. Failed work is preserved and is not retried automatically.
- No real test arrays have been decoded by this registration/rehearsal work.

## AWS execution and release sequence

The baseline is CPU-only; there is no reason to rent a GPU. The proposed target
is the user's AWS CloudShell in `us-east-2`, with Python 3.12, NumPy 1.26.4,
SciPy 1.15.3, and one thread for OMP/MKL/OpenBLAS/NumExpr. The final runtime
identity, account, free space and clean HEAD must be saved in preflight.

CloudShell itself has no additional compute charge; other resources and data
transfer follow AWS pricing. This plan creates no EC2, GPU, S3 or IAM resource.
See [AWS pricing](https://aws.amazon.com/cloudshell/pricing/) and
[storage limits](https://docs.aws.amazon.com/cloudshell/latest/userguide/limits.html).
If the environment or storage is unsuitable, stop and amend the plan before test;
do not silently choose another host. Scientific prediction work was about two
seconds on the local CPU for 55 validation objects; allow roughly 5–15 minutes
for the AWS batch including environment/data checks, bootstrap and packaging.
This is an estimate, not an AWS timing measurement. The outer wall-clock limit
is 30 minutes; failed or interrupted batches are retained, never auto-restarted.

1. Record the direct instruction and this procedure amendment before test.
2. Commit the confirmed plan and fixed adapter, create the new supplementary tag,
   and bind the exact commit/plan hash in USER_DIRECT_RELEASE.json.
3. Transfer the exact clean source checkout and registered test inputs to AWS.
   Skip AWS seen-val rehearsal, as explicitly instructed. Perform only identity,
   environment and file-hash checks before the real computation.
4. Run the single actual test batch at `test-user-direct-v1`. A fresh fsynced
   `started` record precedes any test file read by the scientific runner.
5. Deliver outputs, logs and hashes; audit saved results without another
   prediction call. Record that the AWS rehearsal was skipped by user request.

## Statistical and reporting contract

Metrics use `>=` the fixed threshold. Average targets within an object, learned
seeds within that object, objects within category, and categories equally. Seen
and unseen groups are separate. Pair within object/category for 5,000 bootstrap
draws, seed `20261125`, 95% percentile intervals. Seeds and individual targets
are not independent bootstrap units. Per-category means are descriptive.

Paired contrasts: geometric-minus-Raw, geometric-minus-Smooth16,
main-minus-geometric, oracle-minus-geometric and oracle-minus-main. Point-SAM
remains a mean comparison only. No new comparison is selected after results.

This is a **post-hoc supplementary test added after the original test results
were known, in response to teacher feedback**. It does not turn into an original
preregistered experiment by receiving a new tag. The geometric rule is one
specific segmentation baseline, and does not represent every 3D segmenter.
The oracle uses GT granularity and is not a deployable method or strict upper
bound. Existing seen-val text Lamp already illustrates why the latter wording
matters: oracle 40.67%, geometric 43.70%, repair 42.87%.
