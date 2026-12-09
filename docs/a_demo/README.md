# A demo development handoff — 2026-11-26

The delivery is based on final integration commit `1f04db4`, which includes
B's `ca5b32b` val-only wrapper. It uses that upstream wrapper unchanged.
The source under `src/srepair/model/` and all frozen configurations, registries,
formal decisions and evaluation modules remain unchanged by this delivery.
This branch is for review and selective integration; it does not create, move,
or claim to be the official `freeze-2026-11-28` tag.

## Implementation

`../../scripts/a_demo/README.md` describes the local server and path configuration.
No machine-specific paths, model weights, datasets or credentials are committed.
The demo uses the six predetermined seen-val objects and registered seed 0.
The first target of every object was retained for exploratory replay, including
failures. The presentation walkthrough explicitly identifies the later choice
of illustrative successful/failing examples as presentation selection.

## Descriptive findings, not formal test results

| Six fixed cases | Mean IoU | Hard-stretch background RMS / height |
| --- | ---: | ---: |
| Fresh SAM prompt (click threshold 0.1) | 26.09% | 1.34% |
| Frozen repair | 53.56% | 1.98% |
| Local prompt rewrite + repair | 53.83% | 1.91% |
| Signed-click SAM + repair | 55.34% | 1.87% |

The raw row above supersedes the historical 0.5-threshold raw row. See
`raw_threshold_review/results.json` for all six corrected cases. Raw text uses
0.5 and raw click uses 0.1, matching the registered baseline thresholds; this
six-case live replay still differs in sample selection and aggregation from
the formal baseline evaluation. Repair thresholds and all soft metrics are
unchanged. The older `quality_check`, `correction_check`, and
`sam_correction_check` files are retained as historical evidence; raw and
signed-SAM hard metrics in those files use 0.5 and are not registered-baseline
results. They must not be quoted as the corrected raw comparison.

Original replay clicks were GT-assisted benchmark coordinates. Correction
locations were also GT-assisted simulated clicks, at most one extra click,
restricted to the original view. They are not actual human usability results.
All protocols and per-case continuous editing metrics are included in the
three subdirectories. These exploratory studies were conducted sequentially
and their registration files state their post-hoc development context.

Repair improved completeness on several examples while sometimes increasing
background displacement. Additional correction had mixed effects, with most
signed-SAM improvement concentrated in one Sofa example. Bookcase failed.
No reliable arbitrary-object or multi-round editing claim follows. No test
arrays were used, and none of these arms should be added to the formal test.

## Validation and known limitations

The exact integrated wrapper was rechecked on six objects and both registered
seed-0 protocols: all target probabilities matched archived predictions bitwise.
Synthetic train/test/missing/null split metadata was rejected before array reads.
Portable-server checks are recorded alongside this document. One packaging
smoke test exposed missing creation of the log parent directory; this was fixed
before the successful rerun. Scientific inputs or thresholds were not changed.

Old exploratory server logs contain a generic user-created-click label, and one
record captured a transient on-disk source hash rather than loaded code. See
`quality_check/provenance_notes.json`; original records were preserved. The
portable server records client-declared origin explicitly and captures its own
source hash once at startup.

Large point arrays, images and raw replay probability bundles are not in Git.
The original local evidence directory is `outputs/demo_integration`; reports
here preserve registrations, per-case metrics and provenance. Formal test
execution remains the responsibility of C from the final immutable tag.

## Optional mesh integration (2026-11-27)

B's prototype a2b4d92 is integrated with the corrected raw thresholds in both
point and mesh panels. Three.js r128 is served locally with its license.
All six fixed meshes match metadata hashes and recorded sampled faces;
maximum measured point-to-face distance is below 1e-7. See mesh_validation.json.
Chair uses Euclidean nearest-point fallback for 7,244 of 39,190 welded vertices;
Sofa uses it for 3 vertices. Position welding can join touching source parts.
These are visualization limitations, not guarantees of part connectivity.
Shared edges are deduplicated before shortest paths. Eight original safety
and mesh tests plus one edge-length regression pass (nine total).
