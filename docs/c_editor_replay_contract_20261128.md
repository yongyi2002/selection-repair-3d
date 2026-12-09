# C: seen-val editing-checkpoint replay and paired development analysis

This is the independent verification stage of confirmed revision 4. It never
trains a network or evaluates original-test/new-held-out data. The supplied AWS
archive is `a-edit-networks-aws-v1-20261128`, SHA-256
`56144385588dfb979b93d6c47f517ced4f621b83641359fc7acc4e1debcabb38`;
its declared training source is `1a6454542c22208984288db32b73d6579edff4f5`.

## Fixed replay population and numerical checks

- Both selected networks, three editing seeds each, learning rate 0.0003 and
  20,000 updates; three frozen B02 repair inputs crossed with every checkpoint.
- Exactly the original 55 seen-val IDs, 459 common-valid targets and 16 drags:
  22,032 rows per checkpoint. IDs, validity and every input byte are bound to
  C's previously accepted lambda-selection plan; counts alone are insufficient.
- Strict checkpoint state loading; separate 75/78-column feature assembly is
  checked bitwise against the frozen native helper for every input batch.
- Independent batched regional metric arithmetic is checked against the frozen
  `evaluate_drag` for the first drag of every target/repair/checkpoint. The
  predeclared absolute tolerance for this formula check is 1e-12. Twelve
  synthetic metric/aggregation/bootstrap tests pass before real replay.
- For comparison with archived AWS per-drag metrics, absolute tolerance 1e-5
  is fixed before checkpoint forward passes. Maximum and RMS discrepancies are
  reported separately for every metric and checkpoint; exceedances are not
  hidden by averaging, retuning or relaxing the tolerance.
- The local environment pins PyTorch 2.5.1, NumPy 1.26.4 and SciPy 1.15.3,
  matching the AWS numerical package versions. macOS ARM/Python 3.12 differs
  from AWS x86/Linux/Python 3.10, so bitwise cross-host equivalence is not
  assumed. Numerical threading and actual versions are recorded.

Network A replay can proceed while a separate seen-val-only process reconstructs
the fixed comparator-4 cache for B, with lambda_h=100, lambda_a=1 and exactly 20
iterations. This is not another lambda search. Original supplied arrays are
never overwritten. A sandbox OpenMP shared-memory startup failure, before any
output, is preserved; recovery permits shared memory without changing inputs,
source, parameters or package versions.

## Original-coordinate comparison gap

The frozen training entry exported checkpoint states and per-drag metric rows,
but not original predicted coordinate arrays before/after control clamping.
The delivered archive also excludes comparator-4 cache bodies. Consequently,
actual checkpoint forward replay and all-row AWS metric comparisons are
possible, while pointwise maximum/RMS error against the original AWS coordinate
arrays is unavailable unless A/B supply those arrays. C records this as missing,
not zero and not a passed strict-original-coordinate admission condition.

C retains newly generated float64 raw/clamped coordinates and hashes per object
and checkpoint for subsequent inspection. A same-host repeat of the first
predeclared input batch is only a diagnostic; it is not an original-AWS-array
comparison. This distinction cannot be erased by a successful metric match.
Any team clarification of the missing-reference requirement must be recorded
before a new-held-out evaluation; this wrapper does not authorize one.

## Paired development statistics

All drags, targets and the crossed seed conditions are averaged within an
object before category-macro aggregation. Paired bootstrap uses 5,000 PCG64
seed-0 draws, resampling objects within category; seeds/drags are fixed
conditions, not independent subjects. B minus comparator 4 is primary; A minus
comparator 4 is secondary; A versus B is descriptive.

The four quality guards are target error, far-background displacement,
absolute completion deviation and local distortion. The analysis registration
is written before reading saved rows, with disclosure that A had already
reported the overall development means. Saved-row statistics and checkpoint
replay are distinct evidence. Development confidence intervals do not establish
held-out success, and worse guards do not create a new post-hoc screening rule.
The registered primary-only seed-0 stop rule remains unchanged.
