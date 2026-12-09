# C follow-up: source, checkpoint replay and downstream editing

This supplement addresses B's review of the original E6 release. Text remains
the primary protocol. PointNet++ is a click-model candidate for the 28 November
team freeze; it has not been promoted to the final main method. All results
use the same 55 seen-validation objects. No final-test arrays were evaluated.

## Source and branch provenance

The integration branch starts from B's `33981dc`, retains the exact original
C snapshot `1dd6aba3f54706c608a24605620b1c34a9d8373f` as a merge parent, and
includes the published result commit `b2f7469`. This preserves both histories
without rewriting the original training/delivery snapshot or merging into main.
The snapshot includes post-training audit/report work; it is not asserted to
be the whole-tree training-start commit.

[The source audit](SOURCE_AUDIT.md) compares all 36 runs' 19 Python-file hashes
with B's `79dfa29`, and checks all 21 tracked model-directory files (including
README/config) against the integrated source. Model implementation is unchanged.
Generated Python bytecode caches are identified separately from source files.

## Actual checkpoint inference replay

All 36 checkpoints were deserialized with `torch.load(weights_only=True)` and
strictly loaded into the original architectures. A new forward pass generated
1,980 probability arrays. Original PCA, feature scale, point/target order and
each run's selected threshold were retained.

- B's 18 checkpoints: all 990 probability files are byte-identical.
- PointNet++: maximum absolute probability difference is `1.9073486328125e-6`.
- One point changes its thresholded classification in text / no-DINO / seed 2.
  That run's category-macro IoU changes by `-9.30281334021732e-7` in fractional
  units, or `-0.0000930281` percentage points. Its precision changes by
  `-0.000117721` percentage points; recall is unchanged. Other runs' frozen-mask
  metrics are unchanged.

Replay used arm64 macOS CPU, Python 3.12.14, PyTorch 2.15.0, NumPy 2.3.5 and
SciPy 1.18.1, with four threads. E6 training used Linux x86 CPU and PyTorch
2.5.1+cpu. We retain the measured differences rather than claiming cross-platform
bitwise equivalence. This reproduces inference, not the entire training process.

[Full replay audit](CHECKPOINT_REPLAY.md) · [36-run metric/error table](checkpoint_replay_runs.csv)
· [Machine-readable totals](checkpoint_replay_audit.json).

## Fixed-protocol E5 extension

The original E5 already covered the small network and baselines. This extension
adds the six real+DINO PointNet++ runs under exactly the same stretch/bend
operators and success criteria. Hard weights retain each run's original
validation-IoU threshold; soft weights use unchanged probabilities. E5 is not
used to refit thresholds. The extension was performed after inspecting E6
validation results and is development evidence.

The [continuous-metric and tolerance-sensitivity supplement](../e5-sensitivity/README.md)
now leads the E5 interpretation. It reports all five methods, both operators,
and hard/soft selections, with category-stratified paired object intervals.
This reporting emphasis and the sensitivity analysis were added after seeing
validation results; they do not retrospectively change the original endpoint.

For hard click selections, PointNet++ increases completion and reduces target
NRMSE and background RMS under both operators. All six corresponding paired
intervals exclude zero in the favorable direction. These measured continuous
editing benefits coexist with low strict-success rates. In text, evidence is
more limited: hard-bend background RMS decreases, while the other five hard
continuous-metric differences have intervals crossing zero.

The original strict success rates remain reported below as a secondary view:

| Hard selection | B small success (%) | PointNet++ success (%) |
|---|---:|---:|
| Text, stretch | 4.274 | 1.798 |
| Text, bend | 4.274 | 1.854 |
| Click, stretch | 6.675 | 5.815 |
| Click, bend | 8.165 | 7.734 |

All eight original PointNet++ minus small-network success intervals contain
zero. This does not establish equivalence or negate the continuous benefits.
Background is the most frequently failed condition, and low pass rates limit
the binary endpoint's sensitivity in this regime. We do not establish that a
floor effect alone caused the interval widths. The strict tolerance remains
0.002 times height; all five exploratory tolerances are shown without selecting
a replacement. These point-displacement metrics do not validate mesh topology,
connectivity or perceptual editing quality.

All 1,398 ground-truth controls match the original E5. The 8,388 prediction-driven
records retain empty selections as failures. Statistics average seeds within
objects before category-stratified resampling. Intervals condition on selected
settings and are not multiplicity-adjusted. Low success rates are not hidden by
the higher segmentation IoU.

[Complete E5 comparisons and limitations](E5_POINTNET2.md) · [Metrics CSV](e5_metrics.csv)
· [Final consistency audit](e5_final_audit.json).

## Required interpretation corrections

Three no-DINO PointNet++ click runs select the grid's lower boundary, 0.1:
simulated seeds 0/1 and real seed 1. Recall is 86.18–88.85%, precision
54.03–56.88%. This is consistent with coverage-heavy predictions. It establishes
only the best tested candidate; thresholds below 0.1 were not tried. The grid
remains 0.1–0.7.

The text precision difference of -6.58 pp and recall difference of +15.21 pp
compares PointNet++ with the small network, **both simulated/no-DINO**. It is
not the real-versus-simulated contrast. Excluding Mug, the small network's DINO
effect is -0.726 pp text and +0.360 pp click, agreeing with B's narrowed claim.
These are sensitivity diagnostics; the full category-macro metric stays primary.

PointNet++ click IoU 54.66% exceeds Point-SAM's observed 52.24% mean. The paired
PointNet++–Point-SAM interval has not been computed, and the small-network
comparison's interval cannot be reused. Pretraining exposure and input-interface
differences remain limitations. Q2's unseen-category claim still awaits the
sealed final test, after the configuration freeze.

[Detailed interpretation checks](INTERPRETATION.md) · [Independent code review](PEER_REVIEW.md).

## Reproduction and artifact policy

Use the updated integration branch for the follow-up scripts. The original
release tag and its four assets remain unchanged historical evidence. A new
`c_yunxiang_followup_20261125.zip` and SHA-256 sidecar contain full replay
predictions, per-target differences, E5 records, source audit and this supplement.
The supplement's manifest binds every included file. Original datasets and B
checkpoints are not redistributed. See the [reproduction guide](../REPRODUCE.md)
and [asset index](../ASSETS.json).
