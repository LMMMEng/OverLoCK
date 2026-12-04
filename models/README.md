# OverLoCK Models

## Implementations

There are two implementations of OverLoCK:

- **`overlock.py`**: the original implementation, all results in the paper are produced with it.
- **`contmix.py`**: the plug-and-play version of the ContMix token mixer from OverLoCK.
- **`overlock_fast.py`**: an AI-assisted implementation accelerated with Triton, providing faster inference with numerically equivalent outputs.
- **`contmix_fast.py`**: the fast implementation of the ContMix token mixer, whose forward and backward run on Triton so that the block remains trainable.

>💡 Please run `pip install triton==2.3.1` before using the fast implementations.

## Speed Evaluations

All numbers are measured on a single H100 GPU. For every table cell, the original and the fast implementation run alternately on the same model weights and the same input, and the cell is the median of three timed runs; it reports the inference latency of the original implementation divided by the latency of the fast one.

### OverLoCK-Fast:

> Input Size: 3×224×224

- FP32

| Model | bs=1 | bs=2 | bs=4 | bs=8 | bs=16 | bs=32 | bs=64 | bs=128 |
|---|---|---|---|---|---|---|---|---|
| OverLoCK-XT (Non-Reparam) | 2.27× | 2.12× | 2.14× | 2.12× | 2.12× | 2.32× | 2.59× | 2.45× |
| OverLoCK-XT (Reparam) | 1.74× | 1.81× | 1.80× | 1.81× | 1.84× | 1.77× | 1.81× | 1.65× |
| OverLoCK-T (Non-Reparam) | 2.34× | 2.20× | 2.21× | 2.19× | 2.27× | 2.60× | 2.59× | 2.52× |
| OverLoCK-T (Reparam) | 2.10× | 1.84× | 1.86× | 1.84× | 1.86× | 1.94× | 1.74× | 1.65× |
| OverLoCK-S (Non-Reparam) | 2.36× | 2.24× | 2.22× | 2.20× | 2.36× | 2.41× | 2.34× | 2.30× |
| OverLoCK-S (Reparam) | 1.72× | 1.85× | 1.86× | 1.84× | 1.94× | 1.87× | 1.62× | 1.55× |
| OverLoCK-B (Non-Reparam) | 2.22× | 2.20× | 2.20× | 2.30× | 2.55× | 2.45× | 2.46× | 2.43× |
| OverLoCK-B (Reparam) | 1.66× | 1.79× | 1.82× | 1.95× | 2.07× | 1.82× | 1.61× | 1.56× |

- AMP (FP32 + FP16)

| Model | bs=1 | bs=2 | bs=4 | bs=8 | bs=16 | bs=32 | bs=64 | bs=128 |
|---|---|---|---|---|---|---|---|---|
| OverLoCK-XT (Non-Reparam) | 2.34× | 2.33× | 2.40× | 2.37× | 2.38× | 2.32× | 2.80× | 2.65× |
| OverLoCK-XT (Reparam) | 1.67× | 1.97× | 1.97× | 2.03× | 1.99× | 1.79× | 2.05× | 1.76× |
| OverLoCK-T (Non-Reparam) | 2.62× | 2.44× | 2.51× | 2.52× | 2.51× | 2.64× | 2.90× | 2.79× |
| OverLoCK-T (Reparam) | 1.74× | 2.00× | 2.07× | 2.01× | 2.04× | 1.94× | 2.00× | 1.78× |
| OverLoCK-S (Non-Reparam) | 2.44× | 2.53× | 2.52× | 2.47× | 2.54× | 2.71× | 2.54× | 2.46× |
| OverLoCK-S (Reparam) | 1.74× | 2.03× | 2.06× | 2.02× | 2.07× | 1.96× | 1.74× | 1.64× |
| OverLoCK-B (Non-Reparam) | 2.46× | 2.48× | 2.49× | 2.48× | 2.72× | 2.78× | 2.65× | 2.58× |
| OverLoCK-B (Reparam) | 1.76× | 2.01× | 2.07× | 2.02× | 2.15× | 2.04× | 1.72× | 1.62× |

### ContMix-Fast:

> Input Size: 64×32×32

- FP32

| Model | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| ContMix (Non-Reparam) | 1.61× | 1.26× | 1.26× | 1.37× |
| ContMix (Reparam) | 1.83× | 1.30× | 1.26× | 1.51× |

- AMP (FP32 + FP16)

| Model | bs=1 | bs=8 | bs=32 | bs=128 |
|---|---|---|---|---|
| ContMix (Non-Reparam) | 1.90× | 1.92× | 1.93× | 2.28× |
| ContMix (Reparam) | 1.66× | 1.68× | 1.67× | 1.87× |
