# Low-SNR Signal Detection: LSTM Reproduction, TCN, and Attention Comparison

This project reproduces and extends **Lacy et al. (2024)**, *"Machine learning for low signal-to-noise ratio detection."* The goal is to evaluate whether deep learning models can detect very weak signals directly from raw, noisy 1-second sensor time-series data without traditional filtering or preprocessing.

## What This Project Achieves

1. **Exact Synthetic Dataset Reproduction:** Generates 20,000 independent 1-second windows (100 time points each) per noise level across 9 noise levels (180,000 sequences total), matching the paper's signal-to-noise ratios from `+1.96 dB` down to `-32.02 dB`.
2. **LSTM Reproduction & Optimization Fix:** Reproduces the paper's `LSTM(128) -> Dropout(0.5) -> Dense(64, ReLU) -> Dense(2)` architecture in PyTorch. With orthogonal recurrent initialization, a positive forget-gate bias (`2.0`), and a proper training schedule (`lr=1e-3`, `batch_size=256`, `epochs=30`), the model matches Table 1 within `±1.00%` from `+1.96 dB` to `-28.92 dB` and reaches **`57.43%`** at `-32.02 dB` (compared to `50.15%` reported in the paper).
3. **Architecture Comparison (TCN and TCN + Attention):** Evaluates a causal **Temporal Convolutional Network (TCN)** (`29,890` parameters) and **TCN + Temporal Attention** (`30,979` parameters) against the reproduced LSTM and the theoretical **Matched Filter (MF)** ceiling.

---

## Full Results Comparison

All models trained on CUDA for 30 epochs (`batch_size=256`, `lr=1e-3`, `seed=42`, stratified 80/20 split).

| `sigma_N` | Paper SNR (dB) | Paper LSTM (%) | Our LSTM (%) | TCN (%) | TCN AUC | TCN+Attn (%) | TCN+Attn AUC | MF Ceiling (%) | TCN Time (s) | TCN+Attn Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 1.96 | 100.00 | 100.00 | 100.00 | 1.0000 | 100.00 | 1.0000 | 100.00 | 19.7 | 20.4 |
| 0.5 | -6.00 | 100.00 | 100.00 | 100.00 | 1.0000 | 100.00 | 1.0000 | 100.00 | 19.4 | 20.1 |
| 1.0 | -12.02 | 97.97 | 98.00 | 98.00 | 0.9974 | 97.95 | 0.9980 | 98.15 | 18.8 | 20.0 |
| 2.0 | -18.04 | 85.10 | 84.10 | 83.88 | 0.9204 | 83.38 | 0.9270 | 84.45 | 19.1 | 20.2 |
| 3.0 | -21.56 | 75.15 | 74.62 | 74.78 | 0.8249 | 74.55 | 0.8286 | 75.65 | 19.1 | 20.0 |
| 4.0 | -24.06 | 69.38 | 69.97 | 68.38 | 0.7605 | 69.88 | 0.7722 | 70.45 | 19.0 | 20.1 |
| 5.0 | -26.00 | 65.35 | 64.75 | 64.88 | 0.7083 | 64.05 | 0.7166 | 66.20 | 19.0 | 20.1 |
| 7.0 | -28.92 | 59.30 | 59.77 | 59.25 | 0.6279 | 59.77 | 0.6459 | 61.90 | 19.1 | 20.1 |
| 10.0 | -32.02 | 50.15 | 57.43 | 57.17 | 0.6041 | 56.73 | 0.6039 | 59.80 | 19.0 | 20.1 |

### Key Takeaways

* **Performance at `-32.02 dB`:** The paper reported `50.15%` (random chance) at `sigma_N = 10.0`. Proper forget-gate bias initialization and training allowed the same LSTM to reach **`57.43%`**, showing the paper's drop was an optimization limit rather than a fundamental limit of the LSTM.
* **Parameter Efficiency:** The causal TCN (`29,890` parameters) and TCN + Attention (`30,979` parameters) match the LSTM's accuracy across all noise levels with roughly **2.5x fewer parameters**.
* **Effect of Attention:** While accuracy at a fixed `0.5` probability threshold stays close to plain TCN, adding temporal attention consistently raises ranking quality (**AUROC**) between `sigma_N = 1.0` and `7.0` (largest gain at `sigma_N = 7.0`: `0.6279` to `0.6459`).

---

## Why None of the Models Beat the Matched Filter (MF)

The **Matched Filter** is a mathematical template matcher with no learned parameters. It computes the dot product between each noisy test waveform and the exact clean Gaussian pulse template, then applies a midpoint threshold.

On this specific dataset, **no neural network (LSTM, TCN, Attention, or Transformer) can beat the Matched Filter on average**. According to the Neyman–Pearson lemma, when three conditions hold simultaneously, the Matched Filter is mathematically proven to be the optimal detector:

1. The exact **shape** of the signal is known (Gaussian pulse, fixed width and amplitude).
2. The exact **arrival time** is known (always centered at `t = 0.5 s`).
3. The background is pure **white Gaussian noise**.

Once a deep learning model approaches the Matched Filter curve (`59.80%` at `sigma_N = 10.0`), the remaining gap to `100%` is information that the noise has mathematically erased—not a flaw in the architecture.
