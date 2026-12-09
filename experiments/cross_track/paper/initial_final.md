Initial → final (signed difference). Scores are percentages and differences are percentage points except RGB R². Missing or unavailable pairs are marked with a dash.

| Task | Readout / layer | SwAV | DINO | LeJEPA | MAE+SIGReg |
| --- | --- | --- | --- | --- | --- |
| CIFAR-100 | native | 40.62 → 49.46 (+8.84) | — | 41.65 → 46.01 (+4.36) | 28.29 → 31.83 (+3.54) |
| DTD | native | 38.19 → 44.86 (+6.67) | — | 37.94 → 41.54 (+3.60) | 31.81 → 39.57 (+7.77) |
| CIFAR-100 | common | — | — | 34.15 → 34.96 (+0.81) | 28.29 → 31.83 (+3.54) |
| DTD | common | — | — | 37.82 → 34.49 (-3.33) | 31.81 → 39.57 (+7.77) |
| Pet mIoU | mid | — | — | 51.75 → 50.59 (-1.16) | 44.52 → 51.55 (+7.03) |
| Pet mIoU | final | — | — | 51.66 → 47.99 (-3.68) | 46.88 → 54.06 (+7.18) |
| CLEVR count | common | — | — | 33.75 → 33.80 (+0.05) | 32.90 → 36.05 (+3.15) |
| CLEVR distance | common | — | — | 51.55 → 48.50 (-3.05) | 36.65 → 39.25 (+2.60) |
| Rotation PCK@8 | final | — | — | 86.94 → 78.12 (-8.82) | 36.17 → 19.78 (-16.39) |
| Photometric PCK@8 | final | — | — | 76.90 → 78.82 (+1.92) | 97.84 → 97.38 (-0.46) |
| Translation + photo PCK@8 | final | — | — | 79.29 → 82.15 (+2.87) | 96.21 → 45.78 (-50.43) |
| RGB accessibility | common | — | — | 0.925 → 0.900 (-0.025) | 0.938 → 0.866 (-0.072) |
| Official LOO | native | 64.67 → 80.40 (+15.73) | — | 68.40 → 77.73 (+9.33) | 54.13 → 79.60 (+25.47) |
| Fixed corruptions | native | — | — | 50.57 → 76.92 (+26.35) | 32.13 → 55.97 (+23.83) |
