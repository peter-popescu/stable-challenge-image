# Leaderboard export reconciliation

Matched the six supplied identifiers to public leaderboard history by exact `submission_id`. All six records belong to participant `b85015f252a3f917`. The leaderboard publishes the score and submission timestamp. Its submission ID identifies a leaderboard record, and the schema has no ONNX byte-digest field. The CSV records those IDs separately from artifact SHA-256. [Archived public rows](evidence/leaderboard-history.json) · [Leaderboard provenance](../final-code-submission/PROVENANCE.md)

| Reported submission | Local association | Evidence |
| --- | --- | --- |
| Original R9 | Seed 42, epoch 200, max2 | Run label and 68.40% LOO. Saved evaluation ONNX hashes to `277477934745…`. |
| Tuned R9 | Seed 42, epoch 200, max2 | 73.07% five-fold and 72.40% LOO. Saved evaluation ONNX hashes to `06e30bacb2ca…`. |
| R9/400 | Seed 43, epoch 400, max2 | 76.00% five-fold and 73.47% LOO. Saved evaluation ONNX hashes to `28ed69c1d569…`. The original and signature-compliant frozen export variants are also recorded in the CSV. |
| Strong jitter R9 | Seed 42, epoch 200, max2 | 72.80% five-fold and 72.13% LOO. The prepared and evaluated local exports both hash to `6eb03d72f752…`. |
| R18/400 | Seed 42, independent 400-epoch schedule, final-stage mean/max/std | 75.73% five-fold and 76.13% LOO. Final two-stage mean/max pooling also yields 76.13% LOO, with 76.27% five-fold. The final-statistics ONNX hashes to `ff849ba5e9b5…`. |
| R18 epoch 800 | Epoch reported. Local candidate is from the seed-42 1600-epoch schedule. | The submitted pooling and development metrics are unresolved. |

## Epoch-800 local and leaderboard results

Public submission `d2366083ce329160baad2b11fd490d6e542ed0b7d72a7a8125adc6d2d342520f` succeeded with **65.63%**. It was submitted on November 21, 2026 at 18:29:45 UTC. The published row contains only the leaderboard metric. [November 22 leaderboard snapshot](https://github.com/galilai-group/stable-challenge-image/blob/708e38600cd1f418f85f30c0adadd85884f3b60e/docs/leaderboard.json)

The retained local checkpoint is epoch 800 of the seed-42 1,600-epoch run. The fixed 750-image development sweep gives **76.93% five-fold** and **77.07% LOO** for the last-two-stage mean/max readout. The same checkpoint under GAP gives **76.53% five-fold** and **75.60% LOO**. The rehashed checkpoint and last-two-stage export match the archived records. The export SHA-256 is `bec385055c316f34ca3348fa3fbd707db5d232fe215b0d0c68b01b52906cfe9e`. [Local sweep and artifact provenance](evidence/resnet18-epoch800-local.json)

The upload time and epoch label support the association to the historical run. An upload receipt naming the exported file, an organizer-side digest, or a retained exact upload would establish the readout and corresponding local scores. Keep the local candidate scores and the published leaderboard score labeled by their respective evidence.
