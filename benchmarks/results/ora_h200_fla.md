# Ora action-chunk latency on H200 (FLA, no causal-conv1d)

Measured on local `feat/ora_opt`, implementation `08a4779` over `feat/ora` at `06eee13`. One NVIDIA H200, BF16 `lerobot/ora` checkpoint (revision `87ae7cc37d794217d0adb68b8ecb7efb89f1ac18`), PyTorch 2.15.0+cu132, Transformers 5.22.2, flash-linear-attention 0.6.2. The GPU also held an idle serving model; the driver checked for active playground clients before each chunk. Qwen dispatched both Gated DeltaNet kernels to FLA and both convolution calls to their Transformers PyTorch references. The `causal_conv1d` module was absent.

| Inference mode | Median (ms) | p90 (ms) | Speedup vs. eager |
|---|---:|---:|---:|
| Eager | 254.56 | 256.42 | 1.00× |
| CUDA graph replay | 107.11 | 107.77 | 2.38× |
| Compile single-token decoder | 167.22 | 168.77 | 1.52× |
| Compile decoder + replay | 100.73 | 102.75 | 2.53× |
| Compile decoder MLPs | 281.48 | 282.35 | 0.90× |
| Compile MLPs + replay | 107.49 | 108.69 | 2.37× |

An independent eager run was measured before the matrix (245.92 ms median, 248.85 ms p90). The table uses eager on the optimized branch as its baseline; all six rows used fresh policy copies of the same loaded checkpoint.

Each sample is synchronized wall time from decoded RGB arrays and state, through preprocessing, vision encoding, `OraPolicy.predict_action_chunk`, sampling five action tokens, closing the turn, decoding the codec and copying the 5 × 20 output to the CPU. Batch size one. Checkpoint loading, JPEG decoding, network, the simulator and command execution are outside the timer. This is latency per *chunk*, not per action row.

All modes replayed the same recorded bottle-in-bin observation (three 450 × 600 RGB cameras), prompt and state, using the ABC release sampling settings (text temperature 0 / top-k 10; action temperature 0.05 / top-k 25). Each episode reset the policy, processor and seed (1000). One 5-chunk warmup episode was excluded. Each of three fresh 12-chunk episodes contributed chunks 4–12: 27 samples per mode, no reasoning or hold turns in the measured window. Every replay mode executed 162 warm replays (six per chunk) and no warm captures. Explicit replay is independent of Inductor automatic CUDA graphs, which were disabled.

First use costs are reported separately. Chunk 2 is the first optimized action chunk in the warmup episode. Chunk 3 is the first capture for replay modes. This was one sequential experiment; task-local Triton/Inductor disk caches may be populated by earlier modes, so these are observed first-use latencies rather than universal cold-start estimates.

| Inference mode | First optimized chunk 2 (ms) | Chunk 3 (ms) |
|---|---:|---:|
| Eager | 250.2 | 251.7 |
| CUDA graph replay | 250.3 | 612.6 |
| Compile single-token decoder | 141922.7 | 171.5 |
| Compile decoder + replay | 138636.7 | 528.6 |
| Compile decoder MLPs | 1563.7 | 282.4 |
| Compile MLPs + replay | 437.9 | 385.6 |

Correctness check: separate from timing, each candidate decoder call was paired with eager from an independently cloned live cache, using the same embeddings, positions and mask. The checks covered original inputs and shifted camera frames with perturbed state. The action-choice comparison used the same RNG state and action vocabulary for both outputs; it is a numerical check, not a simulator success metric.

| Inference mode | Bit-identical full logits | Same eligible action choice | Max absolute logit difference |
|---|---:|---:|---:|
| CUDA graph replay | 17/18 | 18/18 | 0.0625 |
| Compile single-token decoder | 8/18 | 18/18 | 0.25 |
| Compile decoder + replay | 11/18 | 18/18 | 0.125 |
| Compile decoder MLPs | 18/18 | 18/18 | 0 |
| Compile MLPs + replay | 17/18 | 18/18 | 0.0625 |

To reproduce one row in a CUDA environment with FLA, MessagePack and the Ora extra installed:

```sh
python benchmarks/ora_action_latency.py --checkpoint /path/to/lerobot-ora \
  --observation /path/to/abc-observation.msgpack --output decoder-graph.jsonl \
  --compile decoder --cuda-graph
```

Omit both flags for eager, or vary `--compile {none,mlp,decoder}` and `--cuda-graph` independently. The raw JSONL records include elapsed time, action IDs, output hashes and replay/compile counters for each chunk. The capture SHA-256 is `abdc760b43aff6731071a4fd8c810603ff215cf8305a7289b772bf970bdee660`.
