# Independent C review of B single-object inference wrapper

Status: validation-only review. No final test access, new scientific training, whole-split inference, GT loading or model/source changes.

## Result

- Four wrapper unit tests pass, including batch equivalence for four model/representation combinations on temporary synthetic fixtures, no-GT loading, invalid input rejection and test-split refusal. The fixtures train tiny random models for two updates; no project model is trained.
- Two original seed-0 main checkpoints were loaded: text small/DINO/4000 and click PointNet++/DINO/8000. The existing training-only PCA and feature scale are hash checked by the wrapper.
- The same seen-validation chair `22be1a9e8b774af2b2ef1845ace1a81c` was admitted by metadata before any of its input arrays were read. All five text targets and all eight click targets were supplied in their original order. Every output probability, frozen-threshold hard mask, and serialized NPY is byte-identical to the original batch export; maximum probability difference is zero.
- No GT mask file is consumed. The wrapper constructs a minimal cached ObjectStore and invokes the original feature/inference functions. Geometry, point order, prompt representation/visibility, DINO projection/scaling and target batching match the frozen implementation.

## Timing scope

One warmup followed by three repeats on cached input arrays, CPU, four threads. Medians on this host:

| Protocol | Prepare | Feature assembly and model |
|---|---:|---:|
| Text | 3.48 ms | 2.89 ms |
| Click | 3.92 ms | 56.20 ms |

These are one-object diagnostics, not an end-to-end realtime benchmark. They exclude model initialization, file loading, rendering, 2D segmentation, DINO feature extraction and 2D-to-3D lifting. `seconds.model` includes original feature construction and result transfer, not just neural-network arithmetic. Passing only a single target changes batching and may introduce floating-point rounding; the wrapper documents this limit.

## Nonblocking wording note

`load_cached_object` is documented as a val helper but actually rejects only metadata with `split=test`; train or missing split metadata is not rejected. This review independently gated `split=val` and `seen=true`. The existing test-refusal guard works. A later demo-only follow-up can restrict the helper to val or clarify the wording.

Exact source, checkpoint, PCA, input and prediction hashes and all four timing attempts are in `verification.json`. `audit_one_val.py` is the executed local check; it never calls the whole-split CLI.
