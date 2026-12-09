# Independent verification of C baseline thresholds

Read-only verification on 55 seen-validation objects. No test arrays, new training, new inference, source changes, or threshold-grid extension were involved. The accompanying JSON records exact seven-point scores, probability statistics, source paths and hashes.

| Method | Text threshold | Click threshold |
|---|---:|---:|
| Raw prompt | 0.5 | 0.1 |
| Visible 16-neighbor smoothing | 0.5 | 0.3 |
| Point-SAM mask/click adaptation | 0.5 | 0.7 |

All six selections are unique maxima within the original grid of 0.1 through 0.7. The three text outputs are **not binary**: among 489,472 target-point scores each, raw, smoothing and Point-SAM respectively contain 381,039, 471,838 and 489,472 values strictly between zero and one. Their exact distinct-score counts are 275,205, 387,771 and 484,360. Thus the shared threshold 0.5 is not a tie-break artifact.

Point-SAM click IoU rises strictly over the grid: 42.5341%, 45.7775%, 47.8582%, 49.5418%, 50.8578%, 51.6471%, and 52.2438%. Its selected 0.7 is the **upper boundary**, while raw click selects the lower boundary 0.1. These are the best tested candidates; no inference about untested thresholds is warranted. Point-SAM text's advantage of 0.5 over 0.4 is only 0.07951 percentage points, although it is not an exact tie.

Independent NumPy GT rescoring reproduces all six seven-point curves to a maximum absolute difference of 1.11e-16. All original recorded input hashes, 330 prediction-array hashes and 330 sidecars were checked. Raw exports match the original prompts, and all 110 Point-SAM native exports are byte-identical to the calibration copies.

The evidence documents existing validation choices; it does not freeze the final test registry. Keep the original thresholds and report selection on the same validation population as a limitation.

