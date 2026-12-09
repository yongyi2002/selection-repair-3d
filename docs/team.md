# Internal: ownership

| Member | Directories | Responsibilities |
|---|---|---|
| A | src/srepair/preprocess/, data/ | data, granularity, rendering, visibility, lifting for both protocols, protocol-matched simulator, DINOv2; E7 |
| B | src/srepair/model/ | four prompt representations, repair and control networks, PointNet++ adapter, migrating the earlier small network; E1, E2, E3, cross experiments |
| C | src/srepair/eval/, src/srepair/baselines/ | evaluation and statistics, run log, Point-SAM and non-learned baselines; E4, E5, running E6 |

Rules:
1. Each member edits only their own directories.
2. Changes to `src/srepair/io/schema.py` or `configs/` must be announced to the group and recorded in docs/decisions.md.
3. B and C can develop against `tests/make_fake_object.py` before real data is ready.

The day-by-day schedule is in docs/spec_v2.txt, section 12.
