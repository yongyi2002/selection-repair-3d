# E5 continuous outcomes and background-tolerance sensitivity

**Post-hoc seen-validation analysis. The original tau=0.002 results and source files are unchanged.**

This analysis recomputes target/object/category statistics from saved per-target edit records; it does not rerun geometry, inference, or training. All five methods, both protocols, both operators and both weight modes are retained. Completion is interpreted relative to 1 (closer to 1 is preferable); target NRMSE and normalized background RMS are lower-is-better.

Continuous metrics retain empty selections, exclude only geometrically invalid cases with undefined metrics, and report those counts. Sensitivity success requires a valid, nonempty selection, completion in [0.8,1.2], target NRMSE <=0.5, and background RMS <=tau times object height. Invalid and empty selections always fail. The background grid is fixed at 0.002, 0.005, 0.01, 0.02, 0.05; no best tau is selected and none replaces the original rule.

Original tau success was checked for all 41940 stored target records (including deterministic-baseline copies); the baseline arrays are then collapsed to one deterministic run. All saved continuous means/intervals and PointNet++ minus small-network paired intervals were independently reproduced.

Targets are averaged within each object and seed, then the three model seeds are averaged per object. Objects are resampled within each fixed category for 5,000 paired bootstrap draws, with categories weighted equally. The intervals do not incorporate training-seed uncertainty or repeated validation-selection uncertainty; seed SD is separate. Deterministic baselines have one run, not three fake seeds.

## Continuous outcomes: all methods

| Protocol | Edit | Weights | Method | Completion [95% CI] | Target NRMSE [95% CI] | Background RMS / height [95% CI] |
|---|---|---|---|---|---|---|
| text | stretch | soft | raw | 0.582031 [0.527513, 0.633838] | 0.539510 [0.488189, 0.592561] | 0.049757 [0.044268, 0.055162] |
| text | stretch | soft | smooth16 | 0.662976 [0.618456, 0.702903] | 0.391591 [0.350713, 0.435975] | 0.053201 [0.047702, 0.058490] |
| text | stretch | soft | pointsam_mask | 0.559812 [0.525093, 0.596356] | 0.460950 [0.425191, 0.494773] | 0.048092 [0.042600, 0.053185] |
| text | stretch | soft | repair_main | 0.535256 [0.490837, 0.576356] | 0.515723 [0.476901, 0.557032] | 0.033018 [0.029424, 0.036510] |
| text | stretch | soft | repair_pointnet2 | 0.549881 [0.508182, 0.588000] | 0.493269 [0.456729, 0.532560] | 0.033115 [0.029263, 0.036821] |
| text | stretch | hard | raw | 0.589881 [0.528091, 0.648066] | 0.570912 [0.515155, 0.629041] | 0.052271 [0.046308, 0.058223] |
| text | stretch | hard | smooth16 | 0.700902 [0.649237, 0.747779] | 0.424732 [0.374154, 0.478343] | 0.060113 [0.053418, 0.066557] |
| text | stretch | hard | pointsam_mask | 0.617364 [0.559553, 0.675418] | 0.492274 [0.433098, 0.549046] | 0.058505 [0.051016, 0.065662] |
| text | stretch | hard | repair_main | 0.699691 [0.652572, 0.743677] | 0.442322 [0.397619, 0.488451] | 0.054068 [0.048434, 0.059478] |
| text | stretch | hard | repair_pointnet2 | 0.700782 [0.651824, 0.745417] | 0.422872 [0.376220, 0.472047] | 0.051399 [0.045429, 0.057183] |
| text | bend | soft | raw | 0.592313 [0.538640, 0.642000] | 0.526454 [0.475099, 0.579120] | 0.082887 [0.072960, 0.092766] |
| text | bend | soft | smooth16 | 0.665712 [0.622311, 0.705639] | 0.385273 [0.344732, 0.429478] | 0.088214 [0.078565, 0.097676] |
| text | bend | soft | pointsam_mask | 0.558711 [0.523431, 0.595692] | 0.461351 [0.424852, 0.495770] | 0.077095 [0.067688, 0.086390] |
| text | bend | soft | repair_main | 0.537641 [0.493656, 0.578165] | 0.512369 [0.473085, 0.554086] | 0.054331 [0.047926, 0.060769] |
| text | bend | soft | repair_pointnet2 | 0.552864 [0.510659, 0.591178] | 0.489048 [0.451542, 0.528653] | 0.054277 [0.047252, 0.061373] |
| text | bend | hard | raw | 0.600794 [0.540944, 0.656958] | 0.558072 [0.501741, 0.615942] | 0.086831 [0.076178, 0.097701] |
| text | bend | hard | smooth16 | 0.706747 [0.656381, 0.752642] | 0.415411 [0.365021, 0.468477] | 0.099758 [0.088010, 0.111441] |
| text | bend | hard | pointsam_mask | 0.615201 [0.557983, 0.674429] | 0.492198 [0.433148, 0.549363] | 0.093685 [0.080589, 0.106756] |
| text | bend | hard | repair_main | 0.704516 [0.658777, 0.748396] | 0.436561 [0.391434, 0.483370] | 0.089020 [0.078989, 0.099013] |
| text | bend | hard | repair_pointnet2 | 0.704481 [0.656467, 0.749546] | 0.416804 [0.370233, 0.465716] | 0.083979 [0.073360, 0.094798] |
| click | stretch | soft | raw | 0.403160 [0.382329, 0.423883] | 0.754520 [0.739661, 0.769072] | 0.018444 [0.014198, 0.023194] |
| click | stretch | soft | smooth16 | 0.702146 [0.669665, 0.733906] | 0.418823 [0.383168, 0.454372] | 0.035267 [0.028806, 0.042494] |
| click | stretch | soft | pointsam_mask | 0.833269 [0.808302, 0.857591] | 0.224268 [0.193955, 0.252890] | 0.033229 [0.027622, 0.038971] |
| click | stretch | soft | repair_main | 0.636223 [0.601277, 0.671239] | 0.457122 [0.425834, 0.488907] | 0.023189 [0.020174, 0.025856] |
| click | stretch | soft | repair_pointnet2 | 0.722548 [0.686432, 0.758566] | 0.361452 [0.326887, 0.396429] | 0.021159 [0.018217, 0.024676] |
| click | stretch | hard | raw | 0.425985 [0.404734, 0.447493] | 0.746327 [0.730940, 0.761164] | 0.020552 [0.016233, 0.025365] |
| click | stretch | hard | smooth16 | 0.785449 [0.755207, 0.813871] | 0.375519 [0.341038, 0.410925] | 0.039127 [0.032469, 0.046700] |
| click | stretch | hard | pointsam_mask | 0.808376 [0.773151, 0.843508] | 0.335122 [0.288520, 0.377354] | 0.029376 [0.023067, 0.036044] |
| click | stretch | hard | repair_main | 0.721069 [0.685187, 0.757062] | 0.434007 [0.397162, 0.470275] | 0.032497 [0.027873, 0.036675] |
| click | stretch | hard | repair_pointnet2 | 0.770114 [0.730780, 0.809169] | 0.366366 [0.325684, 0.407383] | 0.025651 [0.021946, 0.030093] |
| click | bend | soft | raw | 0.410425 [0.389430, 0.431751] | 0.748298 [0.733308, 0.763267] | 0.029990 [0.022424, 0.038384] |
| click | bend | soft | smooth16 | 0.704729 [0.672012, 0.736507] | 0.412546 [0.376077, 0.448930] | 0.058508 [0.046575, 0.071694] |
| click | bend | soft | pointsam_mask | 0.829863 [0.804379, 0.855023] | 0.225701 [0.194635, 0.255411] | 0.051337 [0.042751, 0.060284] |
| click | bend | soft | repair_main | 0.637741 [0.603355, 0.672341] | 0.453135 [0.421778, 0.484649] | 0.036150 [0.031374, 0.040674] |
| click | bend | soft | repair_pointnet2 | 0.721890 [0.685571, 0.757608] | 0.360068 [0.324928, 0.395497] | 0.032122 [0.027800, 0.037111] |
| click | bend | hard | raw | 0.434742 [0.413282, 0.456883] | 0.739348 [0.723661, 0.754722] | 0.033347 [0.025647, 0.042023] |
| click | bend | hard | smooth16 | 0.792674 [0.762081, 0.821164] | 0.365921 [0.331162, 0.402165] | 0.064837 [0.052462, 0.078585] |
| click | bend | hard | pointsam_mask | 0.802127 [0.766005, 0.838609] | 0.338904 [0.291246, 0.382505] | 0.044181 [0.034779, 0.054152] |
| click | bend | hard | repair_main | 0.724445 [0.688368, 0.759888] | 0.428388 [0.391973, 0.464127] | 0.050367 [0.043059, 0.057528] |
| click | bend | hard | repair_pointnet2 | 0.768892 [0.728858, 0.808281] | 0.365186 [0.323813, 0.407196] | 0.038904 [0.033530, 0.045149] |

## Paired continuous differences: PointNet++ minus small

| Protocol | Edit | Weights | Metric | Difference | Paired 95% CI |
|---|---|---|---|---:|---|
| text | stretch | soft | completion | +0.014624 | [+0.001810, +0.027794] |
| text | stretch | soft | target_nrmse | -0.022454 | [-0.037305, -0.008236] |
| text | stretch | soft | non_target_rms_over_height | +0.000098 | [-0.001612, +0.001697] |
| text | stretch | hard | completion | +0.001091 | [-0.015923, +0.017006] |
| text | stretch | hard | target_nrmse | -0.019450 | [-0.041252, +0.002142] |
| text | stretch | hard | non_target_rms_over_height | -0.002669 | [-0.005422, +0.000126] |
| text | bend | soft | completion | +0.015223 | [+0.002829, +0.027815] |
| text | bend | soft | target_nrmse | -0.023321 | [-0.037433, -0.009738] |
| text | bend | soft | non_target_rms_over_height | -0.000054 | [-0.003046, +0.002770] |
| text | bend | hard | completion | -0.000036 | [-0.017114, +0.015758] |
| text | bend | hard | target_nrmse | -0.019757 | [-0.040704, +0.001425] |
| text | bend | hard | non_target_rms_over_height | -0.005040 | [-0.009660, -0.000232] |
| click | stretch | soft | completion | +0.086325 | [+0.063495, +0.109733] |
| click | stretch | soft | target_nrmse | -0.095670 | [-0.121867, -0.069728] |
| click | stretch | soft | non_target_rms_over_height | -0.002030 | [-0.004515, +0.000532] |
| click | stretch | hard | completion | +0.049045 | [+0.023018, +0.074267] |
| click | stretch | hard | target_nrmse | -0.067642 | [-0.097186, -0.038161] |
| click | stretch | hard | non_target_rms_over_height | -0.006846 | [-0.010043, -0.003546] |
| click | bend | soft | completion | +0.084149 | [+0.061065, +0.107751] |
| click | bend | soft | target_nrmse | -0.093067 | [-0.119354, -0.067048] |
| click | bend | soft | non_target_rms_over_height | -0.004028 | [-0.007225, -0.000696] |
| click | bend | hard | completion | +0.044446 | [+0.018008, +0.069925] |
| click | bend | hard | target_nrmse | -0.063203 | [-0.093452, -0.032983] |
| click | bend | hard | non_target_rms_over_height | -0.011464 | [-0.015883, -0.006625] |

An interval containing zero does not establish equality or equivalence. Nonzero continuous differences are retained even when the original joint-success difference is inconclusive. Low joint-success rates alone do not establish that a floor effect explains an interval containing zero. Background and target-criterion failure rates describe distinct restrictions; they must be inspected together.

## Full sensitivity data and scope

- `continuous.csv`: 120 method/metric rows with means, object intervals and seed SD.
- `sensitivity.csv`: 200 success-rate rows, all five taus, with intervals, background-failure rates, joint target-criterion pass rates, empty/invalid rates.
- `paired.csv`: 24 continuous differences and 40 success-curve differences; positive success differences favor PointNet++, while negative error differences favor it.
- `summary.json`: the same flat tables, full object/category/seed statistics, source-file hashes and exact protocol scope.

Increasing tau makes the background constraint easier by definition; an increasing success curve is not improved model behavior. The joint target-criterion pass rate is an upper bound on success regardless of background tolerance. Intervals are pointwise and unadjusted for the many reported comparisons. Results concern these fixed 55 validation objects/categories, not final-test generalization, mesh connectivity, perceptual quality, or parameter/compute-matched architecture effects. Point-SAM retains its previously documented input-interface and external-pretraining limitations.
