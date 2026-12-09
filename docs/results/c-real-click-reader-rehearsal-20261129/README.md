# Completed real-click editing-reader rehearsal

C completed the dedicated read-only adapter and the entire original seen-val rehearsal. The adapter and rehearsal source were committed at `37113e2` before numeric execution and remained hash-identical throughout. No frozen model, feature arithmetic, PCA projection, graph, solver or metric source was edited. This is **not** release of held-out C4 solving or final editing evaluation.

## Completed evidence

- Ten synthetic contract tests pass: the complete no-simulator schema reaches 75/78-column features and references; unapproved held-out access, wrong/invented protocol fields, invalid probabilities/GT/visibility, nonfinite points, bad controls and zero drags are rejected.
- All 55 original seen-val objects / 459 common-valid targets match the accepted original population. Old/new consumed object arrays and **44,064** native feature matrices are bitwise equal. The new reader never requests `sim_prompt_click.npy` and does not alter input files or relabel a split.
- All six frozen revision-4 checkpoints were loaded and replayed over every repair seed and drag: **132,192** rows. Every archived-AWS metric comparison passes its existing 1e-5 tolerance. Maximum metric difference versus the retained old **C replay** is **0**.
- All **330** network raw/clamped coordinate file pairs were compared to the retained original C replay outputs, with exact target/repair labels and original point order. Maximum drag-normalized point L2 difference is **0** (registered tolerance 1e-5). Coordinates were saved during the original forwards, not recovered by another export forward.
- C1–C3 complete all **51,408** conditions; maximum difference from every corresponding historical scalar metric is **0**. Actual returned geometric coordinates are retained with their point identity and file hashes. Historical C1–C3 coordinate arrays were not saved, so historical pointwise comparison is **unavailable**, not zero. Numerics are the unchanged public comparator functions on bitwise-identical original inputs.
- C4 scores **22,032** conditions from the original accepted 1,377 cache bodies. Every body hash and exact hard control was checked. Its category-macro metrics agree with the original result within 1e-12. There was **no C4 recomputation**.

## Failure records and runtime binding

The first geometry launch omitted explicit `VECLIB_MAXIMUM_THREADS=1` and was rejected by the existing environment gate before worker execution. The second had all thread settings but failed OpenMP shared-memory initialization under the sandbox. Both logs and failed output directories remain preserved; no completed coordinate file was produced. The third successful launch kept source, data, numerical parameters and six workers, changing only permission for shared-memory access.

The successful geometry environment is Python 3.12.14, Torch 2.5.1, NumPy 1.26.4, SciPy 1.15.3 on local macOS ARM64; all four numerical-library environment thread settings are 1 and each geometric worker uses one Torch thread. Network replay uses two Torch threads with its separately recorded launch environment. The full records and log hashes are in ENVIRONMENT_AND_FAILURES.json and the registration notes. A held-out execution must bind and match the successful per-path environment, shared-memory access and thread counts; any host/library/thread change needs rehearsal and registration before release.

Successful geometry elapsed 1010.9 seconds; six-checkpoint replay elapsed 1633.2 seconds. They overlapped. These timings describe this development rehearsal, not held-out duration or end-to-end interactive speed.

## New-held-out boundary and next registrations

The completed B02 v3 probability delivery is separately accepted at `37113e2`: 60 objects, three repair seeds, 498 prediction rows per seed, all 180 arrays and 184 indexed hashes checked. Its archive, receipt and manifest hashes are bound in the prefilled second-layer draft. A's reference archive/index and all 556 reference file bytes were authenticated without decoding coordinate values; the audit metadata gives 496 common-valid targets. All 60 delivered metadata schemas and 496 reference NPZ required-field/shape/dtype headers match the reader contract. Those are structural checks, not semantic scores or new-held-out forwards.

Before held-out C4 generation: register accepted inputs, fixed lambda `(100,1)`, actual cache-execution code, matching environment and new output/log paths, then obtain its explicit release. After the actual cache is complete and accepted, bind its body manifest to the final second-layer registration for C1–C4 plus the six revision-4 checkpoints, fixed metrics/statistics and one new final batch log; obtain a separate explicit final release. Revision 5 remains excluded. No new training, tuning, selection or original-test run occurred here.

The reader is implemented and development-rehearsed; a production cache/final batch launcher still needs its own reviewed, hash-bound registration gates. The seen-val-only legacy drivers are not relabeled as held-out commands. Shared `decisions.md` was not edited by C.

See the full input/field inventory in `docs/plans/c-read-adapter-20261129/INPUT_CONTRACT.md`, the first-layer acceptance, RESULT.json, coordinate comparisons, registrations, original logs and included audit sources. Large coordinate/cache/input arrays are retained outside Git; this report publishes their receipts and hashes, not their bodies.
