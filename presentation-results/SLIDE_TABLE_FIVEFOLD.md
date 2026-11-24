Scores in %. Parentheses show treatment minus its named control. ± is sample SD of paired seed differences. R9 crop and photometric controls use tuned R9/200; degradation uses tuned R18/400 GAP. On eight fixed corruptions, clean-trained GAP probes go from 49.80% to 73.43% (+23.63 pp).

| Category | Comparison | Fivefold | Evidence |
| --- | --- | --- | --- |
| Optimization | LR + SIGReg tuning | 69.47 → 72.27 (+2.80 ± 0.58 pp) | 3 paired seeds |
| Crops | Smaller local crops | 73.07 → 68.53 (-4.53 pp) | 1 seed |
| Crops | Six local views | 73.07 → 72.67 (-0.40 pp) | 1 seed, view mix |
| Crops | Two full-resolution views | 73.07 → 59.47 (-13.60 pp) | 1 seed, recipe |
| Photometric | Remove photometric aug. | 73.07 → 52.27 (-20.80 pp) | 1 seed |
| Architecture | R9 → compact R18 | 73.07 → 72.93 (-0.13 pp) | 1 seed, recipe |
| Duration | R18 200 → 400 epochs | 72.93 → 74.40 (+1.47 pp) | 1 seed, schedules |
| Frozen pooling | R18 GAP → multiscale | 74.40 → 76.27 (+1.87 pp) | same encoder |
| Degradation | Train with degradations | 74.40 → 73.87 (-0.53 pp) | 1 seed, clean |
