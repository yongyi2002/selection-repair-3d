# C: click 8000-update checkpoint audit and E4/E5 update

**Seen-validation development results. No final test was run.** The team changed the click PointNet++ main candidate from 4000 to 8000 updates after additional validation evidence. Under the earlier stopping rule, 4000 would have remained frozen. Saturation at 8000 has not been tested. Text and the original matched-4000 E6 study remain unchanged.

- [Independent 15-checkpoint audit](CHECKPOINT_AUDIT.md): 825 original/replayed probability arrays were byte-identical; probability, frozen-mask and metric differences were zero. Original hashes, point/target ordering and all seven threshold candidates were independently verified. Missing optional train_state.pt does not prevent forward replay and was not unpickled.
- [Updated click E4/E5 tables and paired intervals](E4_E5_REPORT.md). Existing thresholds, edit operators and the original strict success criterion are preserved.
- [Interpretation and limitations](INTERPRETATION.md): higher mean IoU does not imply uniformly safer editing. The mean advantage over Point-SAM has a paired interval crossing zero. All five background tolerances remain displayed as post-hoc sensitivity analysis.
- [Checkpoint inventory for team registration](checkpoint_inventory.csv). This inventory does not authorize test access or choose the final 11/28 registry.

The matched 8000-update comparison gives main+DINO 55.29%, real/no-DINO 50.48%, and sim/no-DINO 48.55% category-macro IoU. DINO minus no-DINO is +4.82 percentage points, paired 95% object CI [3.12, 6.48]; removing Mug still yields +5.29 [3.75, 6.84]. These are conditional development intervals after validation selection.

B supplied the 15 randomly initialized runs at b08cbd0. C independently reloaded the frozen weights and rescored the saved probabilities; C did not retrain those runs. A owns the E7 design/summary. [Download original models and clean audit/E4/E5 evidence](https://github.com/yongyi2002/selection-repair/releases/tag/c-yunxiang-click8000-20261126). All five remote asset sizes and SHA-256 digests were verified after upload; the release targets verification commit `35335ee5397c8df4b46e423a057d4700f41e8bea`.

## Figures

![Validation segmentation](e4_segmentation.png)

![Continuous edit outcomes](e5_continuous.png)

![All post-hoc background tolerances](e5_background_tolerance.png)

Validation: **290 integrated unit tests passed** in the isolated branch that includes B's exact-resume implementation; no training resume was used. Original source and product hashes remain bound to the supplied runs.
