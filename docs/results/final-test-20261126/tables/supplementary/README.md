# Supplementary descriptive weighting and Mug context

These views use completed frozen per-object/per-category JSON statistics only.
They do not recompute GT scores, load probability values, infer, bootstrap,
select a model, change a threshold, or replace the primary category-macro metric.

- E4 object macro: targets and the fixed training seeds are already averaged
  within each object by the frozen statistics; this view averages objects equally.
- Q2 object macro: the same object population is used for DINO and no-DINO.
- Seen Q2 excluding Mug: existing means of the other five categories receive
  equal weight. This subgroup summary is descriptive, not a new confidence test.

No new CI is computed, and the primary category-macro CI is **not** reused for
these differently weighted means. All CSV values are fractions, not percentages.
Point-SAM comparisons remain mean ordering only; object weighting reverses the
seen-click main/Point-SAM ordering relative to the primary category macro.
The primary unseen text DINO loss and uncertain unseen-click DINO gain remain
unchanged; excluding Mug is not used to replace or optimize those results.
