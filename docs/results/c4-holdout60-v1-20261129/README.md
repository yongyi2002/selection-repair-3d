# Completed held-out C4 cache: one released batch

C completed the separately released C4-only generation from a clean exact
`87b90dfea2ec9f880e9b5f65cd713da72e32da76` checkout. The sole batch is
`started` at 2026-11-29 06:35:47.482202 UTC and `finished` at
06:47:45.788175 UTC (local 01:35:47–01:47:45), elapsed **718.306 seconds**.
There was no failed generation or retry. The prior failed B02 scenes were not
modified, and original test data/results/tags remain untouched.

## Cache generation and saved-output checks

- **60 objects; 496 shared-valid targets; three repair seeds; 16 drags;
  1,488 NPZ position files and 23,808 conditions.** The two invalid targets
  remain excluded identically for all methods.
- Every cache is finite float64 absolute `positions[16,2048,3]` in original
  point order, with exact hard controls. Per-object constraint receipts bind
  the point-file SHA, original target indexes, drags and control IDs.
- Fixed lambda `(100,1)`, 20 requested iterations, original 8-NN graph and
  unchanged soft-ARAP energy. Inputs are original delivered float32 points
  promoted to float64 and accepted continuous B02 v3 probabilities. No
  threshold, clipping, fitting or parameter choice was introduced.
- Reference NPZ numeric access was restricted to `drags` and
  `control_indices`; teacher-position arrays were not accessed or used.
  Whole reference files were authenticated as opaque bytes.
- A separate saved-output checker verified **all 1,551 indexed payload hashes**,
  rechecked **859 admitted input hashes**, all 1,488 finite float64 cache
  arrays, point/target/seed/drag identities and exact hard controls. It imported
  no model, solver or scorer and did not rerun generation.
- The unique log, preflight, source hashes, resolved plan, environment and clean
  execution checkout all agree. Shared memory and the registered six-worker,
  one-thread-per-worker environment passed preflight and stayed as registered.

## Exact hashes for final registration

| Artifact | SHA-256 |
|---|---|
| Cache file manifest | `0ee3083bc988a6cf607ba7968f2dc4d1ae165ecbd8865ca861dc387a2739c368` |
| Generator receipt | `e5e55469d555d6f0c63c33b27857c951670a46ee805278d8208502c1fd2b2acf` |
| Preflight | `4f8bc8a065329612c9f2fc0c29f7e49010578fe663ded88d7380efa55ea1a99a` |
| Unique batch log | `3a537f78a695f10f62292b01dcd135ec304551aef6d711022cef4d69f6b01d0c` |
| Resolved released plan | `344a693882ec9226b8a7ebc0ab07209f0e41c248a929601af829ab001fe49df9` |

Large cache bodies are delivered through the Release
[c4-cache-holdout-v1-20261129](https://github.com/yongyi2002/selection-repair/releases/tag/c4-cache-holdout-v1-20261129); the archive SHA-256 is
`32f0577c0ddd63c99317092eeea96518e27cb461a41498c86f421211d6e5a896`
(1,122,119,805 bytes). **All 13 GitHub asset digests and sizes match the local delivery list.**
The Release tag resolves to exact execution commit `87b90df`; see
`UPLOAD_VERIFICATION.json`. Git stores receipts/manifests/checker source, not the
position bodies. The full seen-val precursor comparison was 1,377/1,377 exact
files against C's accepted reconstructed cache. Original AWS cache bodies
were unavailable; this is not a claim of original-AWS byte reproduction.

## Stage boundary

**This is the official one-time held-out cache generation, not final editing
evaluation. No method scores, semantic examples, confidence intervals, model
forward, training, tuning or method selection were computed.** The output check
is structural/constraint/byte validation, not quality scoring.

Next: A/B review the delivered cache evidence; bind these actual cache hashes
and the exact bodies to the separate final-evaluation registration, together
with evaluation code and its rehearsal, C1–C4, six frozen revision-4 checkpoints,
fixed population/metrics/statistics/coordinate outputs and a new unique log.
Only a separate explicit release permits that final batch. Revision 5 stays
excluded. The final batch must reuse these bodies for both C4 and network B's
residual input, without silently recomputing the cache.
