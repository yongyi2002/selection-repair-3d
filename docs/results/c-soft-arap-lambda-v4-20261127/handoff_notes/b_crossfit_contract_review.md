# B cross-fit / C soft-ARAP handoff: static contract review

Reviewed 2026-11-28 UTC by C's independent helper. This is a source and published-JSON review, not acceptance of the external probability/checkpoint archive and not another experiment.

## Scope and source identity

- B branch: `yongyi/b-edit-extension`, commit `ad9711caf6e407b51677ffe03b15220e2c4be161`.
- C implementation: `e7f2bbe6ef2991765a9066c547e6e921e60968a2` on `yunxiang/c-edit-v4-20261127`.
- B's branch was fetched only to its remote-tracking ref. The running C worktree, source, selection plan and accepted reference inputs were not changed. No partial candidate results were read.
- B's model directory has no diff from the immutable original freeze. All 19 model-source fingerprints recorded by each of the five published fold summaries match the branch's frozen source bytes.
- Confirmed revision-4 authority remains `e8d0b5a` on B's model-experiments branch; the cross-fit README cites it explicitly. The cross-fit branch is based on the original freeze, so its inherited `decisions.md` alone is not the extension's complete protocol record.

## Independent metadata checks: PASS

The checked Git blobs are `folds.json`, `oof_index.json`, `crossfit_check.json`, `crossfit.py` and `check_crossfit.py`; no NPY/NPZ values were opened.

| Check | Result |
| --- | --- |
| Unique objects / target rows | 290 / 2,484 |
| Number of folds | 5 |
| Fit / held-out IDs per fold | 232 / 58; disjoint, complementary and globally complete |
| Fold assignment | Recomputed from ascending categories, SHA-256-sorted IDs and the continuous modulo-5 counter; every ID matches |
| Category balance | Published counts match recomputation; maximum inter-fold difference is one |
| Subset SHA-256 values | Recomputed for every fit and held-out list; all match |
| OOF index | Every object occurs in exactly its registered held-out fold and has the expected fold-relative output path |
| Shapes and metadata | All declared arrays have 2,048 columns and the declared number of instance-target rows |
| Fold source and exactness summaries | All five model-source tables match; all five recorded val-export differences are zero |

Bound metadata identities:

- Folds: `dd06ea7885ffedd1f554c1f044f1f3efb589e71c7c93c9c506b5c3a14f4dbaa6`.
- OOF index: `116b4e73b7846c0f0b4afc47c287fe03fbb7724e425de407a00a98768daef9e4`.
- Cross-fit source: `995db7cc43362af2bdb7f3c77c12966a66b32f372229c28fa0691842d2f2ca94`.

Source inspection confirms that only `train_ids`, `pca` and `output` may differ from the supplied B02 seed-0 base configuration. The normal configuration is PointNet++, raw real click prompts, PCA64, Adam 1e-3, batch 4 and 8,000 updates. `pca=None` invokes the unchanged subset-aware trainer's PCA/scale fitting. The inference loader checks checkpoint/PCA/subset/scale consistency before producing held-out probabilities. Fold output thresholds are recorded but are not applied to editing inputs.

The optional `--steps` argument is explicitly a smoke-test override; final artifact acceptance should still inspect each archived checkpoint's actual configuration and reject non-8,000-step smoke artifacts. This review has not loaded the external fold checkpoints or verified probability-file bytes. The published 51-MB archive's claimed hash is therefore not independently accepted here.

## Required C-to-B lambda delivery

1. Deliver the complete immutable selection `FREEZE.json`, its file SHA-256, the source commit, selection plan SHA and both independent completed-result audit receipts. Do not send a tentative pair from a partial run. The current selection plan is `230ab9e9f7d15aa391b26a026533faeb830254a802c19785a59bef3ce02d7caf`.
2. Reuse one global `(lambda_h, lambda_a)` for both the primary soft-ARAP comparator and Network B's residual inputs. Selection pools all three frozen B02 repair seeds on the original 55 seen-val objects; it does not fit separate pairs by target, category, drag, seed or fold. Cross-fitting remains seed 0 per fold. The three original B02 seeds are the distinct evaluation inputs, not three cross-fit models per fold.
3. Use unthresholded probabilities in exact `meta.json/instance_targets` row order and `points.npy` column order. The train index has 2,484 target rows, while the teacher's common validity mask excludes one train target, leaving 2,483 valid targets. Apply the accepted teacher `audit.json` validity mask consistently; do not discard a method-specific failure.
4. Preserve C's coefficient convention: `0.5 * sum` over symmetric oriented ARAP edge residuals plus the two lambda-weighted position penalties, giving the global matrix `L + diag(lambda_h*p + lambda_a*(1-p))`. Replacing this energy by another common ARAP normalization changes the effective selected weights.
5. Call `prepare_graph(points)` once per point cloud, then `prepare_soft_arap(graph, probabilities, controls, lambda_h, lambda_a)`. Its `.solve(drag).positions` is an **absolute float64 coordinate array**. The residual-network baseline displacement is `positions - points.astype(float64)` exactly once. Do not treat positions as displacement or translate them a second time.
6. Preserve the symmetric 8-NN graph, fixed 20 iterations, exact hard controls and original-pose initialization for each drag. LU may be reused for 16 drags; rotations must restart. Prepared contexts are sequential and are not thread-safe.
7. Fold-specific PCA/scale belongs only to the upstream probability generation. Network A/B use the unified frozen full-train editor PCA required by revision 4, not the fold PCA as editor features. Input construction and any final control clamp must use the registered geometry/point order and control definitions.
8. Continue to wait for the fresh held-out ID/de-duplication freeze before editing-network training. C's completed lambda selection will unblock input construction; it will not establish learned editor quality. Later C verification must genuinely load each supplied editing checkpoint on seen-val and compare outputs, rather than merely rescore saved predictions.

## Interpretation limits

No blocking interface mismatch was found in the inspected source or published metadata. B reports OOF category-macro train IoU 54.66 versus 61.89 for the frozen in-sample model at the same fixed 0.4 threshold; this review does not independently rerun those scores. The comparison is descriptive training-data evidence supporting cross-fitting, not a new held-out result or a forecast of editing-network performance. No original test, new held-out geometry, model training, model inference or solver execution was performed for this review.
