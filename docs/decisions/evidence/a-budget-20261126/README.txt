A training-budget evidence and E7 handoff — 2026-11-26

Exploratory click PointNet++ + DINO comparison, seeds 0/1/2, 4000 versus 8000 updates, on one local CPU environment using unchanged B unified training code. All runs start from initialization. Historical scripts and configuration paths document the original local execution and require path adaptation elsewhere. Audit files bind the actual model code and input files. No test arrays were read.

Mean category-macro validation IoU: 53.952% -> 55.768% (+1.816 percentage points). Paired category-stratified object-bootstrap interval after seed averaging: [+0.872, +2.802] percentage points. All three fixed-0.5 comparisons also improve. Seed-0 evidence preceded the registration of seeds 1/2; this is exploratory repeated-validation evidence, not a new preregistered confirmatory test. Cross-machine runs must not be counted as independent seeds.

The team subsequently approved an 8000-step click PointNet++ configuration revision despite the earlier decision rule favoring 4000. B owns the definitive decisions.md and seed registry update and will run all 15 formal configurations from scratch on B's machine. These A runs remain supporting evidence; they are not substitutes for B's formal runs. Text and the original matched-4000-step E6 stay unchanged.

A owns E7 subset design and verification; B executes E7 training. The enclosed E7 handoff hashes bind unchanged nested 74/145/290-object subsets and their PCA files. Binary PCA/checkpoint/prediction assets belong in the associated Release, not Git. No formal seed registry or model implementation is changed here.
