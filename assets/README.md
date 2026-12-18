# Assets Figure Notes

This directory holds the method figures for the RePRA paper.

## 1. `3.png` / `3.pdf` — RePRA overall architecture

Paper reference: overall framework of RePRA.

Three modules from left to right:

1. Residual-Pursuit Retrieval: Pearson coarse screening followed by residual pursuit to remove redundant candidates.
2. Dual Time-Frequency Cross-Attention: time-domain cross-attention and frequency-domain cross-attention over the rFFT spectrum.
3. Adaptive Gated Fusion: a gating mechanism injects frequency-domain context into the time-domain backbone, followed by the prediction head.

## 2. `2.png` / `2.pdf` — Fixed top-K retrieval vs. residual-pursuit retrieval

Paper reference: comparison of candidate sample morphologies and reconstruction residuals.

- Left panel: fixed top-K retrieval ranked by Pearson correlation, where candidates overlap heavily.
- Right panel: candidates selected by RePRA residual-pursuit retrieval, annotated with marginal energy gain and remaining reconstruction residual.

## 3. `4.png` / `4.pdf` — Zero-shot evaluation protocol timeline

Paper reference: timeline of the zero-shot evaluation protocol.

- First 70%: historical retrieval repository.
- Middle 10%: validation set.
- Last 20%: test set.
- No gradient updates during evaluation; retrieval is restricted to the historical repository.
