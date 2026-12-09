# Identity E4/E5 batch statistics

**Synthetic smoke only; not final-test evidence.**

Completed 8 declared method/seed tasks; 20 bootstrap samples.

| Protocol | Group | Method | Seeds after collapse | IoU | 95% object CI |
|---|---|---|---:|---:|---|
| text | seen | raw | 1 | 0.353017 | [0.35301727951899187, 0.35301727951899187] |
| text | seen | smooth16 | 1 | 0.329888 | [0.3298880902799166, 0.3298880902799166] |
| text | seen | pointsam_mask | 1 | 0.265259 | [0.26525886878549965, 0.26525886878549965] |
| text | seen | main | 1 | 0.347727 | [0.34772679036831644, 0.34772679036831644] |
| text | unseen | raw | 1 | 0.261658 | [0.26165787444188976, 0.26165787444188976] |
| text | unseen | smooth16 | 1 | 0.286564 | [0.2865638612333952, 0.2865638612333952] |
| text | unseen | pointsam_mask | 1 | 0.259587 | [0.2595866308053216, 0.2595866308053216] |
| text | unseen | main | 1 | 0.278171 | [0.27817097574418226, 0.27817097574418226] |
| click | seen | raw | 1 | 0.277458 | [0.2774582255613769, 0.2774582255613769] |
| click | seen | smooth16 | 1 | 0.308208 | [0.30820782777867184, 0.30820782777867184] |
| click | seen | pointsam_mask | 1 | 0.624989 | [0.6249893283992303, 0.6249893283992303] |
| click | seen | main | 1 | 0.365514 | [0.36551364597414654, 0.36551364597414654] |
| click | unseen | raw | 1 | 0.310472 | [0.31047203016403724, 0.31047203016403724] |
| click | unseen | smooth16 | 1 | 0.461802 | [0.46180247168536237, 0.46180247168536237] |
| click | unseen | pointsam_mask | 1 | 0.458918 | [0.45891804991552326, 0.45891804991552326] |
| click | unseen | main | 1 | 0.448046 | [0.44804615173746903, 0.44804615173746903] |

- Synthetic seen/unseen labels are artificial; these numbers must never enter a production test table.
- Only the supplied identity E4/E5 methods/seeds are covered; this does not rehearse all E1 transforms or the full 78/81-configuration registry.
- Per-target JSON and sidecar provenance are verified; original input/prediction arrays are not reopened or independently rescored here.
- Target means are formed per object, training seeds averaged before within-category object bootstrap, then categories weighted equally.
- Deterministic baseline repetitions are verified equal and folded to one run; seed uncertainty is reported separately from object CIs.
- Point-SAM pretraining object overlap remains unresolved; E5 metrics do not establish mesh topology or physical quality.
