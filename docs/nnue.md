# Training a WDL model

Run from the repository root with the capture and promotion dependencies installed in
`data/tablebase/`. Use `--tables FILE` to select another archive. A short end-to-end
test takes one material class through training, encoding and verification.

```sh
mise run train-nnue --table KBBvK --steps 150
tb=target/release/tablebase-3
$tb generate --table KBBvK --model scratch/nnue/KBBvK.model --tables scratch/nnue/test.wdl
$tb verify --table KBBvK --tables scratch/nnue/test.wdl
$tb inspect --tables scratch/nnue/test.wdl
```

For a full run, use `mise run train-nnue --table KQPvKQ`. The defaults are
145,000 steps, batches of 1,024 and seed 712. Change them with `--steps`,
`--batch-size` and `--seed`. The seed controls initialization and sampling.
GPU reductions can vary between runs. The existing KQPvKQ model predates
the Burn trainer. Retraining can produce different weights.

The mise task enables the optional Cargo feature `training`. Burn runs the
forward pass, backpropagation and Adam updates on WGPU (Metal on macOS).
The CLI prints the adapter name. Rust generates labels and sparse features
on the CPU. The last tenth of training, capped at 10,000 steps, simulates
integer inference with straight-through rounding.

- Four- and five-piece classes use a fresh solve. The CPU evaluates the
  quantized network on every legal slot, fits offsets and learns Huffman
  codes for exceptions. Compare the reported WDL payload with the WDL
  column of `inspect`. DTZ storage is separate.
- `--weights-only` skips calibration. Three-piece and supported partial
  six-piece classes always use this mode. They sample up to 65,536 known
  positions from at most one million random legal positions, skipping unknown results.
  Their experimental `.weights` files cannot be used with `generate --model`.

Each run replaces `scratch/nnue/NAME.model` or `scratch/nnue/NAME.weights`.
Use `--out FILE` to keep multiple runs. A model contains no WDL answers.
Generation solves the class again and stores every correction in the archive.
It fails if a correction list or the 32 MiB stream exceeds the codec's limits.
Only KQPvKQ uses NNUE by default. Training leaves installed archives unchanged.
