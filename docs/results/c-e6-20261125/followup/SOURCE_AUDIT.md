# C/E6 model-source audit

**Historical source snapshot (2026-11-25).** References to the current tree below mean that audited 4000-update snapshot. B later added exact-resume support at b08cbd0; the integrated branch now preserves B `9cba6b6` files. See [current source bases](../../c-test-preparation-20261126/SOURCE_BASES.md). Original E6 outputs and release assets are unchanged.


**PASS: all 36 run source records match B’s fixed model code.**

- 18 PointNet++ runs and 18 B small-network references, each with 4,000 updates.
- 19 Python files per run × 36 runs = 684 exact SHA-256 comparisons.
- The whole model directory contains 21 tracked files: the same 19 Python files, plus `README.md` and `example_config.json`.
- B correction 33981dc, integration HEAD and the current Git index match the reference; all 21 working-tree source/documentation files have identical bytes and executable modes, with no source additions or deletions.
- Runtime Python bytecode caches are separate from those 21 files: 15 were observed and are explicitly listed/hashed in JSON. They were not loaded or deleted; other untracked additions are rejected.

Reference commit: `79dfa29c3fe0a70264bc7b2e05655af07e53d8be`.

Integration HEAD at audit time: `c844e969c26541b0638d57068f7de8d5762a2336`.

`pointnet2.py` SHA-256: `1894b7406d619f85df2dede1d69085e3eb6f6651f991451141412633e9992bce`.

## Original history preserved

| Role | Exact commit | Ancestor of integration HEAD |
|---|---|---|
| b_reference | `79dfa29c3fe0a70264bc7b2e05655af07e53d8be` | Yes |
| b_latest_correction | `33981dc23966c8699da837ffc5f9f03278e7fb1e` | Yes |
| original_c_implementation | `1dd6aba3f54706c608a24605620b1c34a9d8373f` | Yes |
| published_c_results | `b2f7469bee2eee445718aaabee142d9ace6f4a62` | Yes |

These checks preserve the original implementation commit identity, rather than relying only on equivalent file contents.

## Scope

- Per-run values are saved audit declarations, checked against immutable Git file bytes; this check alone does not attest the historical process that executed them.
- The two non-Python files are checked in Git/index/current working tree, not retrospectively in run audit dictionaries.
- No model code was imported, checkpoints loaded, inference/training performed, test arrays opened or network accessed.

The JSON includes every run ID and audit-file hash, all 21 reference file hashes, exact commit identities and the comparison/script hashes.

## Reproduction

Run from the original working repository; use a new output directory:

```bash
python3 scripts/audit_c_e6_model_source.py \
  --publication /path/to/selection-repair-publication-20261125 \
  --comparison outputs/c_e6_review_20261125/comparison.json \
  --output outputs/c_source_audit_recheck
```

The comparison contains absolute paths to existing run artifacts. They must be available when repeating this audit. No Git write command or network access is used.
