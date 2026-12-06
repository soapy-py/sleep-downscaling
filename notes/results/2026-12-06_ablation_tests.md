# Ablation tests: recovery after removing the two critical weights (6 Dec 2026)

Notebook: `03_ablation_tests` (Colab, T4). Qwen2.5-0.5B, float32. Training: 300 steps on
wikitext-2 train, AdamW lr 1e-5 (unless noted), batch 8 x 256 (micro-batches of 2), weight
decay 0, data-order seed 0. ONE SEED ONLY. Loss on the same 50 held-out passages per domain.
Channel = first-token value of residual channel 62 after layer 3, mean of 20 wikitext passages.
The code for these runs lived in a Colab cell that was later replaced and is not in this repo.
The distillation and training helpers were rewritten in `notebook_03_cells/c02_workshop_setup.py`.

## Damage before training

| Damage | Wiki | General | Code | Biomed | Channel 62 |
|---|---|---|---|---|---|
| none | 2.9457 | 2.5155 | 0.9500 | 2.1680 | 1687.5 |
| the two weights (down_proj [62,813] L2, [62,2247] L3) | 9.8640 | 9.9246 | 10.0237 | 9.9755 | 194.9 |
| the two whole neurons (down_proj column 813 L2, column 2247 L3) | 3.1718 | 2.6160 | 1.0821 | 2.2635 | 215.9 |
| everything L2 and L3 MLPs write to channel 62 (row 62) | 12.6195 | 13.4532 | 14.4151 | 13.1399 | 3.7 |

Removing the whole neuron leaves channel 62 about as low as removing the single weight
(216 vs 195) but costs far less (3.17 vs 9.86).

## After 300 steps

| Run | Wiki | General | Code | Biomed | Ch 62 | w2 / w3 at end |
|---|---|---|---|---|---|---|
| undamaged | 2.6452 | 2.7054 | 1.0072 | 2.3260 | 1509.0 | -0.449 / -0.519 |
| two weights zeroed | 2.6733 | 3.0451 | 2.4463 | 2.6313 | 223.4 | -0.00022 / -0.00037 |
| two neurons removed | 2.6488 | 2.7384 | 1.0634 | 2.3462 | 377.9 | -0.00077 / -0.0012 |
| two weights zeroed, only L2+L3 down_proj trained, lr 1e-4 | 2.7986 | 2.6435 | 1.1265 | 2.2767 | 321.2 | -0.0089 / -0.0085 |
| same, lr 1e-3 | 2.9577 | 3.1422 | 2.0239 | 2.5870 | 103.7 | -0.0157 / -0.0125 |

## Compression after training (weight-only rounding; wiki / code)

| Model | int8 per-tensor | int4 per-row | int3 per-row |
|---|---|---|---|
| untouched | 3.022 / 1.001 | 3.783 / 1.643 | 12.58 / 10.81 |
| undamaged trained | 2.702 / 1.059 | 3.297 / 1.700 | 12.04 / 10.71 |
| weights zeroed | 2.715 / 2.860 | 3.286 / 5.922 | 12.43 / 14.34 |
| neurons removed | 2.693 / 1.117 | 3.240 / 1.780 | 11.72 / 12.90 |
| freeze lr 1e-4 | 2.917 / 1.257 | 5.221 / 3.324 | 12.85 / 14.81 |
| freeze lr 1e-3 | 3.009 / 2.022 | 3.824 / 4.172 | 12.03 / 13.38 |

A repaired model does not compress better.
