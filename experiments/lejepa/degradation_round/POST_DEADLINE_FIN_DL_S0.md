# Post-deadline comparison with fin-dl-s0

Slurm job **324683** completed on December 7, 2026 in 5:06:16 with exit
code 0. The student reached 100 epochs and 5,800 updates. This run is a research
comparison separate from the official December 4 submission. The job output
directory is `experiment_outputs/post-deadline-fin-dl-s0/`.

The handoff manifest and per-run handoff agree. The five artifact hashes match,
and the log covers all 1,200 epochs. The new `encoder.pt` has SHA-256
`438c89b692c5ecf159c1bcc23fdd4600c9ab3fefedf08c646970e751d39841e6`.
The batch job gates training on a strict checkpoint load, the declared
ViT-Tiny/8 architecture and parameter count, and agreement with the native
ONNX on eight challenge images. Distillation uses the original teacher adapter
to compute L2-normalized 192-dimensional final patch-token means with CLS
excluded, one clean view per row in the original 7,500-row parquet order.

The job loads the same 400-epoch student checkpoint as the original high-weight
run (SHA-256
`b1f77e1ea48295b8c7f6684f02d24d49dfb183d576c54de166974a6a9602e7d0`).
Training uses seed 42, 100 epochs, batch size 128, FP32, AdamW with weight decay
0.0001, a five-epoch warmup and cosine decay from a peak of 0.0003. The two
96-pixel global views, two 48-pixel local views, 0.30 degradation probability,
LeJEPA loss and cosine matching loss follow the archived resolved configuration.
The coefficient is the full archived value, 0.14136949240852378. Eight
diagnostic batches measure the loss and last-stage gradient ratios before
training. A clean GAP probe runs at epochs 50 and 100. Recovery checkpoints
roll every 25 epochs.

At the endpoint the job recomputes the original student, continuation control,
old high-weight student and submitted flip comparison on the same 750
development images. It uses the same stage 3 and 4 mean/max pooling, clean
LOO, fixed five-fold assignments and eight corruptions scored with the
clean-trained fold probes. The new student is scored with one view and with
raw original/flip averaging. The two resulting ONNX exports run through the
official validator and numerical parity checks.

The new teacher's native ONNX matched the checkpoint readout on eight
development images with a maximum absolute error of 9.54e-7. The new student
improved over the continuation control with single-view pooling. The old teacher
still led under both readouts. With raw flip averaging, the new teacher trailed
the submitted model by 1.47 percentage points in clean LOO, 1.60 points in
five-fold accuracy, and 1.23 points in mean corruption accuracy. The new student
matched its teacher more closely during training, reaching mean cosine
similarity of 0.9532 at epoch 100 versus 0.9188 in the original run.

The [completed report](../../../experiment_outputs/post-deadline-fin-dl-s0/REPORT.md)
contains all local accuracies, matching diagnostics and export hashes. Both
new exports passed all six official checks and numerical parity. The
machine-readable records are
`scores.json`, `initial-diagnostics.json`, `training-diagnostics.json` and
`exports.json`. The job log is `experiment_outputs/post-fin-dl-s0-324683.log`.

The [paper evidence snapshot](evidence/post-deadline-fin-dl-s0) preserves the score matrix, diagnostics and export manifests in Git.
