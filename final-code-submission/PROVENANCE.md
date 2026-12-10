# Submission requirements and provenance

## Official submission instructions

The [challenge guide at the checked upstream revision](https://github.com/galilai-group/stable-challenge-image/blob/a3132c7b802ea1f62877bcd97c8271fc0f03dc14/CHALLENGE.md#final-code-submission) asks teams to submit the code corresponding to their final submission through the [final code submission form](https://forms.gle/B7eqz8aJDgr6K3i66). The form redirected to a Google sign-in requirement (HTTP 401) from the available environment. The public instructions give no code-archive layout, trained-weight requirement, or code-upload size limit. This ZIP contains the corresponding source, original configurations and dependency lock, reproduction commands, challenge validator with its sample data, and compact verification records. Keep the exact final ONNX available separately in case the form requests it. Form-only requirements remain unverified.

The separate [leaderboard uploader](https://galilai-group.github.io/stable-challenge-image/) accepts a single self-contained ONNX up to 20 MiB and validates the 96×96 input and 1024-feature output. The ZIP is for the final code form. It contains no ONNX binaries, weight checkpoints, full training parquet, target cache, or downstream data.

## Run lineage

| Stage | Archived source commit | Artifact |
| --- | --- | --- |
| Degradation-trained student | `b84accb4db9acded1cfb128dab5c4b563a7dac12` | Slurm 217570, `retained-epoch-399-step-23200.ckpt` |
| Patrick’s teacher | `edfc81ef40f1d1a74c382281e087a23202b8736e` per November handoff | `hyb-w03-e1600/encoder.pt`, seed 0, 1,600 epochs |
| Teacher caching and gradient calibration | December 1 job 255374 | `teacher-targets.npy` and adjacent JSON, 7,500 normalized targets in source row order |
| High-weight continuation | `3ea48cfd0cc2d2ca2567991453f999d933abea07` | Slurm 255377, `epoch=99-step=5800.ckpt` |
| Last-two-stage mean/max and raw flip | `8e032f41d5e84fad8ec88961d9a1668cfd5e5c1b` | Slurm 291839, `flip-raw.onnx` |

The archived distillation metadata identifies the archived baseline checkpoint by SHA-256 as its initialization. The baseline and distillation source snapshots match for the backbone, method factory, data adapter, augmentation policy, degradation and native readout. The export sidecar identifies the archived distillation checkpoint by SHA-256. Its TTA source digest matches `tta.py` at the listed export commit. The retained ONNX matches both the per-export sidecar and the final TTA manifest. Archived parity found a maximum absolute error of 8.59e-6 between its embeddings and cached scoring embeddings on eight development images.

The package uses the archived training implementations with configurable paths, standalone imports and a checkpoint-to-ONNX command scoped to the selected readout. The teacher trainer now takes the handed-off JSON configuration and saves the encoder in the same format as the handoff as part of its normal endpoint. The input pipeline, training losses, initialization order, scheduling, and readouts follow the archived recipes. The student uses the original pinned stable-pretraining 0.1.8 release. The teacher uses the same upstream MAE, PatchMasking, MaskedEncoder, MAEDecoder, MAELoss and SlicedEppsPulley implementations through that dependency. Its timm encoder and decoder use the original constructor defaults and parameter initialization, with no preload. The installed stable-pretraining release identifies source commit `3b7706dc83c2f4c16d2bed4b64e6f29273c197c8`. [stable-pretraining source](https://github.com/galilai-group/stable-pretraining/tree/3b7706dc83c2f4c16d2bed4b64e6f29273c197c8)

The November handoff identifies `edfc81e` and includes the teacher’s effective arguments, encoder, ONNX and per-epoch log. The recorded log reaches epoch 1,600. The later December 1 tip `fc7168b31e1f5c989272d001be6301a01bebdb8d` adds degraded views, local crops and export readouts after the November run. The archived teacher is `hyb-w03-e1600`. Its recorded recipe has no local views or degradation. The `fin-dl-s0` model is outside this pipeline. There is enough information to rerun the teacher training procedure. Establishing bitwise teacher retraining would require a run-time package freeze, exact GPU and CUDA environment, and any original resume history or RNG state. The handoff records the source checkout and the branch lock but does not independently attest the exact worktree or environment at launch.

## SHA-256 of original artifacts

| Artifact | SHA-256 |
| --- | --- |
| Retained final `flip-raw.onnx` | `cd419ee72623706e1c93e06d72394cd89414c7ed4ca12f5be4b029ebd70ce9d1` |
| 100-epoch distilled checkpoint | `e13b580a32d362250e84c3ff3afd3f1c53af9bea008f29149f5638a090ac4ecf` |
| Original 400-epoch R18 checkpoint | `b1f77e1ea48295b8c7f6684f02d24d49dfb183d576c54de166974a6a9602e7d0` |
| Teacher `encoder.pt` | `9f7810853db05de32b2f8e8660c93a522e6f46c445f7f104ee52357622a42553` |
| Teacher `model.onnx` | `0560428d6f88c9ded5a4e6cd25d2e868d15b9318cccda35eaf44ed827ea42077` |
| Teacher `args.json` | `2a6323fd7c9ea79d14145cef72851ca1bbfc9941f6a453c8865758ca252205b3` |
| Teacher `log.jsonl` | `a4cf5a5b168175b3835b09d92dd8459f86f8c079c70693ccd7293ecfaaa020c7` |
| Teacher handoff manifest | `cf26246f6c74e23d74b4415ad692d98dd5b838f0941e59bb06c57a6b6fca8327` |
| Teacher target array | `5f32ba0df15ff91fb0d501781043c3df3ecb17483a73b169ae5905e8c5a4a2e0` |
| Official training parquet | `a5da94e1e90b6c62ce325706c8e9046bb3bd94231a621754d6eb76952fe367e4` |

## Public leaderboard identifier

The [published leaderboard JSON](https://galilai-group.github.io/stable-challenge-image/leaderboard.json) identifies participant `b85015f252a3f917`, score `0.7217`, status `succeeded` and time `2026-12-04T18:09:34.287Z`. The row has `submission_id` `0e7689716b7e6289f3f9c1916b81e9f0d6f1b0365466b4036bb573b78599aa2e`. Its schema has no raw-file digest field. The frontend reads this ID from the published row and labels it “Submission” in the failed-row log dialog. The successful table displays a stable participant ID. [Pinned leaderboard data](https://github.com/galilai-group/stable-challenge-image/blob/a3132c7b802ea1f62877bcd97c8271fc0f03dc14/docs/leaderboard.json) · [Leaderboard source](https://github.com/galilai-group/stable-challenge-image/blob/a3132c7b802ea1f62877bcd97c8271fc0f03dc14/docs/leaderboard.js)

The public submit page generates a random request UUID and calls `startUpload` with that UUID, file size and origin. The response supplies a submission ID **before the browser transfers the ONNX bytes**. The browser sends file bytes to the resumable upload URL and calls `completeUpload` with the session’s ID. The confirmation displays the ID returned by that final call. There is no browser-side file digest in this flow. This establishes the session ID as a pre-upload record identifier. The publicly visible frontend does not establish whether the server returns that same ID at completion or associates a separate identifier with the evaluated row. The public repository publishes static leaderboard snapshots and frontend code but exposes no generation script or server-side ID derivation. [Public submit frontend](https://script.google.com/macros/s/AKfycbz-LjlcVuaQ0fbjhPGhYtDi4XxTItsGMrmSXUkP4X59IkPv6WF-sJ-P3dHDJtJlBTb5/exec?challenge=stable-challenge-image) · [Upstream file tree](https://github.com/galilai-group/stable-challenge-image/tree/a3132c7b802ea1f62877bcd97c8271fc0f03dc14)

The submission ID differs from the retained ONNX digest. Earlier comparisons in the project’s `presentation-results/LEADERBOARD_AUDIT.md` and `leaderboard.csv` have the same limitation. The historical CSV’s `onnx_sha256` heading alone does not establish those IDs as hashes of raw bytes. The evaluated row matches the team’s participant, time and reported upload. No accessible upload receipt or organizer-provided uploaded-byte digest was found. There is no demonstrated byte-for-byte link to the server copy, and the different identifiers do not establish different weights. A receipt or server metadata binding this row to a raw-file digest would resolve the comparison.

## Isolated export verification

The official validator passed all six checks on both the retained ONNX and a fresh export from the archived distillation checkpoint. The re-export has identical ONNX nodes and input/output signatures. Seventeen of the 40 serialized initializers differ by at most 1.19e-7, so the re-export has a different SHA-256. The three official sample images agreed within 1.91e-6 maximum absolute embedding error. The retained file is the reference for the archived byte digest.

The archived teacher loaded strictly with the packaged adapter and its output agreed with Patrick's teacher ONNX within 1.01e-6 on the sample images. The original cache passed digest, shape, dtype and unit-norm checks. The student and distillation checkpoints matched the packaged training configurations and expected steps, and both loaded with strict state checks. These checks used the existing challenge environment and archived checkpoints.
