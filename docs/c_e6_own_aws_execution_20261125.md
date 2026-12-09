# E6 own-account execution — completed 25 November 2026 (New York)

## Outcome and authorization

All 18 registered PointNet++ models completed exactly 4,000 optimizer updates
from random initialization. Both result archives were downloaded and checked
locally. The strict inventory verified 18 checkpoints and 990 validation arrays.
An independent NumPy pass recomputed all seven threshold candidates for these
models and the 18 B references, including tie-breaking and target/object/category
aggregation. No final-test arrays were evaluated. At the initial
execution-report stage only B checkpoints had been replayed. The subsequent
[36-checkpoint replay](results/c-e6-20261125/followup/CHECKPOINT_REPLAY.md)
now covers E6 as well, with measured cross-environment differences.

The user authorized all 18 runs in their own AWS account, extended the prior
2.5-hour allowance and retained an aggregate incremental USD 5 limit. After
complete local backup, the user separately approved deletion of the two jobs'
instances, volumes and temporary buckets. No teammate account, key or budget
was used.

## Execution and cost

Both jobs used sequential `c6i.xlarge` CPU instances (four vCPUs, 8 GiB) in
`us-east-2`. Checked G/VT GPU quotas were zero; CPU execution was disclosed.
AWS Pricing API returned USD 0.17 per instance-hour. These are CPU results, not
GPU speed evidence. PyTorch was 2.5.1+cpu, NumPy 1.26.4 and SciPy 1.14.1.

| Job | EC2 instance | Full models | Launch UTC | Stop request UTC | Observed stopped UTC |
|---|---|---:|---|---|---|
| 1 | i-06796a978a07f48dc | 13 | Nov 25 23:34:22 | Nov 26 01:23:05 | Nov 26 01:25:23 |
| 2 | i-08cbce89eee1f562b | 5 | Nov 26 01:28:11 | Nov 26 02:13:29 | Nov 26 02:14:30 |

Launch-to-observed-stopped durations give a conservative compute estimate of
USD 0.31456 + 0.13125 = **USD 0.44581**. Full-run process timers sum to 148.09
minutes, with median 476.19 seconds; they exclude some job setup, separate
benchmarks, export and shutdown work. The first 100-step timing extrapolation
was approximately four hours, longer than the observed full runs.

The two conservative admission estimates total **USD 3.00781**, including
24-hour storage reserves and USD 2 of other-cost allowances, below the authorized
USD 5 ceiling. This is an engineering estimate, not a posted AWS bill or service
billing cap. Final billing is not yet available. Compute estimates exclude
actual storage, public IPv4, transfer and request charges, which were covered
by the admission reserve.

## Resource cleanup

After the user's explicit deletion approval, the cleanup checked both instances'
Project/JobId tags, stopped states, sole encrypted 30 GiB root volumes, automatic
volume deletion settings, bucket tags and completed exports. It then terminated
only these two instances and deleted only their two temporary S3 buckets.
At **2026-11-26 02:20:42 UTC**, both EC2 states were confirmed `terminated`, both
volume lookups returned `InvalidVolume.NotFound`, and both bucket checks returned
404. No resources from these two jobs remain to accrue ongoing compute, EBS or
S3 storage charges. Other user instances and buckets were not modified.
CloudShell's small controller/audit files remain; the two complete archives,
model ZIP, predictions and reports are retained locally.

## Fixed configuration and bounded continuation

The study covers text/click × real/raw/DINO, real/raw/no-DINO and
simulator-v2.1/raw/no-DINO × seeds 0/1/2. Each full model uses 2,048 points,
batch 4, 4,000 updates, the registered PointNet++ defaults and direct head.
B's original PCA SHA-256 is
`4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913`.
No data splits, scientific settings or B model code were changed in response to
scores. The 819 MiB payload contains 290 train and 55 validation objects, with
no test arrays or B checkpoints. Payload SHA-256:
`fe45805a180920457d12a00f4674e4bcf83547c27cbb0df405990636ef38e89e`.

Each instance retained an immutable 150-minute deadline and 7,200-second
training-stage allowance. Job 1 completed 13 runs and refused the next when it
could not fit its measured reserve. The runner's budget exit was wrapped as
`RuntimeError` by its worker; this was a scheduling stop, not failed training.
All 13 products passed audit before continuation. Job 2 ran the exact five-run
complement under a USD 3.49 remaining-budget gate and exited normally.
No completed model was repeated or continued from a partial checkpoint.

A separate 100-step benchmark preceded Job 1 and each of the five continuation
blocks: six discarded timing jobs in total. Their weights and scores are not
part of the 18-model study or model ZIP. CloudShell renewed scoped private S3
transfer URLs while supervised. No new IAM access, public bucket or inbound
security-group rule was introduced. Signed URLs and credentials are excluded
from exported artifacts and reports.

## Evidence

| Archive | Bytes | SHA-256 |
|---|---:|---|
| Job 1 | 47,770,440 | d9c657b95993eaaef7d3a7c70d3fe85d5592fb88f13933c549248bc9917f3b6d |
| Job 2 | 35,585,505 | 88ab2dbaa6c22feff6155c71874be1d7873fd663754f693eb5f73f71aa26edee |

Both single-object S3 ETags matched local MD5, and both objects had AES256
server-side encryption. Safe extraction rejected links and path traversal.
`outputs/c_own_aws_execution_20261125/` retains completion records, cleanup
receipt and original archives. `outputs/c_e6_review_20261125/` contains strict
`summary.json`, independent `comparison.json` and readable tables. The new
English report is in `outputs/c_delivery_e6_complete_20261125/`.

Results remain development validation evidence, not a team-wide freeze,
unseen-category claim or parameter-matched architecture experiment.
