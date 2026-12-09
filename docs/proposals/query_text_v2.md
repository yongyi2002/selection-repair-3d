# Proposal: text query table v2

Status: frozen on 2026-11-24 after team confirmation. The frozen table is `configs/query_text_v2.json` (SHA-256 `2ff1d6107379dd741ed85941314983eb303019dcb1796388a74ab07cd7c2da05`). This document and the draft CSV are kept as the review record.

## Scope

This proposal freezes only one thing: the mapping from each annotation name to the text query sent to the detector. Nothing else is decided here.

- Not covered: the model upgrade (Grounding-DINO base, SAM ViT-H), the resulting rerun of click prompts, the text-policy threshold check, and the simulator. These are recorded separately in `docs/decisions.md`.
- GT is not changed. Set targets, instance targets, splits, renders, visibility and DINO features stay as in data v1.

## Why

In data v1, most text queries are raw annotation names, and only 9 names were mapped to everyday words (for example `surface panel` to `tabletop`). Some annotation names are hard for an open-vocabulary detector to read. This table replaces a name only when an everyday wording refers to exactly the same part.

This may reduce prompts that point at the wrong part. It is not evidence that scores will improve. A small check on 5 seen-train Bookcase objects (17 renamed targets, v1 models) moved mean IoU by about +0.9 points, with both gains and losses. One loss came from a rename that widened the target (`bottom panel` to `base`), which this revision removes.

## Rules

1. A new query must name the same part. It must not widen, narrow or replace the target. Grammatical number may change (`shelf` to `shelves`).
2. When an equivalent everyday wording is not certain, the original query is kept.
3. Seen categories: names may be checked against previews of seen-train objects only. Val and test previews are not used.
4. Unseen categories (Bed, Guitar, test only): names are decided from annotation terms and annotation paths only. No previews, no metrics. When unsure, the original is kept.
5. Queries are not tuned on val or test results.
6. Within one object, two set targets never share a query text. Distinct text does not guarantee distinct detections (for example Guitar `knob base` and `knob dial`); such pairs are listed as a known limitation.
7. Sets whose instances come from different parents (for example Bed `hard surface` covers headboard and footboard in some objects) and hidden parts (drawer back, bottom and side panels) are kept unchanged and reported separately. They are not split or removed, so v1 and v2 differ only in query text.

After review, the table is frozen as `configs/query_text_v2.json` (category, annotation name, query, note), referenced with its hash from `configs/protocol.yaml`, and recorded in `docs/decisions.md`. It is not edited after the rerun starts.

## Columns in `query_text_v2_draft.csv`

| Column | Meaning |
|---|---|
| `category` | object category |
| `annotation_name` | leaf name in the annotation; defines the same-name set target |
| `current_query` | query used in data v1 (the text policy appends the category at run time) |
| `proposed_query` | proposed v2 query; equals `current_query` when nothing changes |
| `action` | `keep` or `rename` |
| `semantics_check` | why the row is safe, see below |
| `n_targets` | number of set targets with this name over all 500 objects |
| `annotation_parent_paths` | most common parent paths in the annotation |
| `note` | reason or open question |

`semantics_check` values:

| Value | Rows | Meaning |
|---|---|---|
| `same` | 29 | query unchanged; already everyday wording or already mapped in v1 |
| `plural_only` | 16 | only grammatical number changes |
| `equivalent` | 28 | everyday wording for the same part |
| `kept_original` | 49 | no certainly equivalent wording; original kept |

In total 44 of 122 names get a new query, covering 489 of 2,190 set targets.

Eight seen-category names needed previews. Each was checked on 4 seen-train objects with the exact target points drawn on the render, then reviewed again independently by a teammate on 32 cases across 26 seen-train objects. Three got a new query (`door frame` to `doors`, `armrest vertical rod` to `armrest supports`, `back frame vertical rod` to `backrest posts`). Five keep the original:

- Chair `back horizontal rod`, Chair `back vertical rod`, Chair `support rod`: the same name covers different parts in different objects.
- Table `support rod`: in some objects the target also includes ground-contact base loops, so `leg stretchers` would describe only part of it.
- Table `table frame`: in some objects the target is a broad rear panel under the desktop, which is not clearly an apron.

The checked object IDs and reasons are in `query_review_train_previews.json`.

With these queries, no object has two set targets with the same normalized query text (checked over all 500 objects using metadata only).

## How to review

1. Read every `rename` row and check that the new query names exactly the same part. Flag any row that widens or narrows the target.
2. For the 8 rows checked on previews, re-check the decision if in doubt, using seen-train objects only (`query_review_train_previews.json` lists the ones used).
3. Do not open val or test objects for this review.
4. Once the team confirms, the table is converted to `configs/query_text_v2.json` and frozen as described under Rules.
