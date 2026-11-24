# LeJEPA presentation results

Use [training_epochs.png](figures/training_epochs.png) above the [nine-row local LOO table](SLIDE_TABLE.md) on the right. Put the view → shared encoder → projector → alignment/SIGReg diagram and export callout on the left. The [slide text and speaker notes](SLIDE_NOTES.md) fit the layout described for SwAV and DINO. The cohort comparison is limited to LeJEPA, including standalone Patrick-recipe controls.

The verified local ResNet-18/400 multiscale candidate is a clean example of the readout effect (76.13% LOO, 76.27% five-fold, 16.66 MiB). The progression backup also shows the retained epoch-800 multiscale export from the 1600-epoch schedule (77.07% LOO, 76.93% five-fold, 16.66 MiB). Its identity as the actually submitted ResNet-18 requires confirmation.

## Files

| Use | Files |
| --- | --- |
| Main slide | [LOO table](SLIDE_TABLE.md) · [TSV](SLIDE_TABLE.tsv) · [training graph](figures/training_epochs.png) · [notes](SLIDE_NOTES.md) |
| Five-fold alternative | [Table](SLIDE_TABLE_FIVEFOLD.md) · [TSV](SLIDE_TABLE_FIVEFOLD.tsv) |
| Appendix | [Matched comparisons](APPENDIX_TABLE.md) · [resource-time curve](figures/training_time.png) · [optimizer-step curve](figures/training_steps.png) |
| Backup plots | [Progression and leaderboard](figures/progression_leaderboard.png) · [downstream profile](figures/downstream_tradeoffs.png) · [class energies](figures/class_energy.png) |
| Paper preparation | [Master CSV](ALL_EXPERIMENTS.csv) · [Markdown catalog](ALL_EXPERIMENTS.md) · [source inventory](SOURCE_INVENTORY.md) |
| Leaderboard updates | [Editable CSV](leaderboard.csv) |

Every plot has SVG, PDF, and 350 dpi PNG versions. From the repository root, run `.venv/bin/python presentation-results/plot.py` to regenerate figures from the included [data](data). Run `.venv/bin/python presentation-results/collect.py` to refresh the result tables and plot inputs from repository and NBU metadata. The editable leaderboard CSV survives refreshes.

## Reading the catalog

CSV scores, mAP, and mIoU are fractions. Leaderboard CSV scores are percentages. A blank field or a dash indicates missing evidence. The catalog key is run, completed checkpoint epoch and evaluation readout. Continuations share the original screen's first 100 epochs. Planned epochs refer to the cosine schedule. Archive sidecars and original hashes preserve checkpoint lineage through storage migrations. An export's hash identifies a particular file, even when several ONNX files expose the same checkpoint and readout. Fold SD describes probe folds. Slide error bars describe independent training seeds.

The development probe uses 750 images and the saved ridge protocols. These images were seen without labels in SSL. Five-fold and analytic LOO measurements are distinct estimates. The downstream figure uses the same challenge five-shot and retrieval protocols, DTD mean over official splits 1–3, CIFAR-100 official test, and final-map Oxford-IIIT Pet mIoU. Pet probes use spatial maps shared across global readouts. Logged training time is cumulative where recorded and differs by hardware and timing scope. ViT AMP step histories count attempted updates.

## Leaderboard evidence needed

Provide the submitted ONNX file path or its SHA-256 for each historical result, the exact run/checkpoint/readout if the link is ambiguous, the submission date, evaluation date or evaluation ID, and official score. The three user-reported historical IDs and scores are prefilled. In particular, confirm which ResNet-18 export was evaluated and whether stronger jitter, ensembles, ViT, or degradation exports have evaluations to add. Mark byte-matched rows `verified` in the CSV. The progression figure connects leaderboard and development values only when the recorded SHA-256 matches a known local evaluation export identity for the same run, checkpoint, and readout.
