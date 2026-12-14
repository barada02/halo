# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal
- Team lead: @barada02
- Branch of the public fork that holds the final code: work

## What changed and why

**The problem.** Nemotron-H's Mamba2 (SSD) scan ran as a per-group torch chunk scan in fp32. fla's faster
`chunk_simple_gla` could not help on Hopper: under the image's Triton 3.6, fla refuses its gated backward kernel
`chunk_bwd_dqkwg` (fla #640: SM90 miscompiles the transpose of a dot result), and Halo falls back to a slow torch
version of it.

**The change.**

- `halo/models/families/nemotron_h.py` maps the scan onto `chunk_simple_gla`: `q = C`, `k = B` per head,
  `v = dt x`, `g = A dt`, plus `D x`. Packed documents are passed as `cu_seqlens`.
- `halo/kernels/ssd_dqkwg.py` is a new Triton `chunk_bwd_dqkwg` for Hopper. It builds the transposed score gradient
  as its own dot, so it never transposes a dot result. It is registered as an fla backend ahead of Halo's torch one.
- `HALO_NEMOTRON_FLA_SCAN=0` restores the old scan.

**Why it is faster.** On H200 the torch fallback was 59-81% of fla's backward. The new kernel is 6.3-6.4x faster
than that fallback, with fla's own error. One Mamba2 layer (forward and backward) runs 1.82x (1k) to 3.03x (32k)
faster than the old scan.

**Accuracy.** fla's fp32 dots run at TF32. Every point of the reference row passes the kit's loss checks. In the loss
gate at 8k, mean loss over steps 2-25 differed by 0.0003% (the limit is 0.5%).

## Result

Tokens per second per GPU on `nemotron-3.5-lightning-sft-ep8`, 8x H200, ep8, seed 42, 3 launches a side, 25 steps
each. Headline at seq 8k, batch 1: 7,242.4 without the change, 9,866.6 with it.

| Point | Base | With the change |
|---|---:|---:|
| seq 1k, batch 1 | 2,396.9 | 2,612.2 |
| seq 1k, batch 32 | 8,056.8 | 11,298.9 |
| seq 2k, batch 1 | 4,637.2 | 5,304.6 |
| seq 2k, batch 20 | 8,246.7 | 11,558.8 |
| seq 4k, batch 1 | 6,395.4 | 8,428.9 |
| seq 4k, batch 11 | 8,092.1 | 11,314.5 |
| seq 8k, batch 1 | 7,242.4 | 9,866.6 |
| seq 8k, batch 6 | 7,957.4 | 11,196.7 |
| seq 16k, batch 1 | 7,512.0 | 10,452.9 |
| seq 16k, batch 3 | 7,730.8 | 10,925.4 |
| seq 32k, batch 1 | 7,275.3 | 10,093.6 |

- No point is slower, and every point passed the kit's checks.
- Each length ran as its own `compare.py run` job, base and head in the same job, at head `bd0e38a0`. The submitted
  head differs from it in `halo/` only by formatting, docstrings and a warning's text.
- Results: `competition/results`.

**LoRA row, on Modal.** The submitted head was also measured on `nemotron-3.5-lightning-sft-lora-ep8`. A GPU fault on
that machine stopped the run after six points, so it has no result block. Seq 8k, batch 1 went from 7,256.2 to
9,785.7, and the max-batch points at 2k and 4k gained 1.38x. Recordings: `competition/results/lora-row-modal`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1 --out /tmp/halo-measure/nemotron-8192x1
```

8 GPUs, measured on H200, about 4 minutes.

## What it builds on

fla (flash-linear-attention, MIT) v0.6.0: `chunk_simple_gla` runs the scan, and `halo/kernels/ssd_dqkwg.py` is
derived from its `fla/ops/common/chunk_o.py`. fla issue #640 and PR #826 found the SM90 miscompile the kernel works
around.

## Limits

- fla's fp32 dots run at TF32: outputs differ from the old fp32 scan by about 1e-3 (relative L2), gradients by
  2e-3 to 4e-3. Every point passes the kit's loss checks; `HALO_NEMOTRON_FLA_SCAN=0` restores the old scan.
- On the LoRA row, seq 1k and 2k at batch 1 were 4.6% and 6.8% slower: frozen weights leave the GPU too little work
  there to hide fixed per-step costs. From 2k at max batch up, LoRA gains match SFT.
- Measured only on H200. 64k and 128k were not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @barada02, 2026-12-14
