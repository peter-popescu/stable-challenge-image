Scores in %. Parentheses show treatment minus its named control. ± is sample SD of paired seed differences. R9 crop and photometric controls use tuned R9/200; degradation uses tuned R18/400 GAP. On eight fixed corruptions, clean-trained GAP probes go from 49.80% to 73.43% (+23.63 pp).

| Category | Comparison | LOO | Evidence |
| --- | --- | --- | --- |
| Optimization | LR + SIGReg tuning | 68.44 → 71.69 (+3.24 ± 1.31 pp) | 3 paired seeds |
| Crops | Smaller local crops | 72.40 → 68.40 (-4.00 pp) | 1 seed |
| Crops | Six local views | 72.40 → 71.07 (-1.33 pp) | 1 seed, view mix |
| Crops | Two full-resolution views | 72.40 → 60.00 (-12.40 pp) | 1 seed, recipe |
| Photometric | Remove photometric aug. | 72.40 → 51.33 (-21.07 pp) | 1 seed |
| Architecture | R9 → compact R18 | 72.40 → 73.47 (+1.07 pp) | 1 seed, recipe |
| Duration | R18 200 → 400 epochs | 73.47 → 74.27 (+0.80 pp) | 1 seed, schedules |
| Frozen pooling | R18 GAP → multiscale | 74.27 → 76.13 (+1.87 pp) | same encoder |
| Degradation | Train with degradations | 74.27 → 74.00 (-0.27 pp) | 1 seed, clean |
