# Workshop runs (11 Dec 2026)

Code: `notebook_03/cells/c02_workshop_setup.py`, `c03_workshop_runs.py`, `c04_final_runs.py`
(notebook `notebook_03/03_ablation_test.ipynb`, outputs included). GPU: L4.
Loss = cross-entropy per token on the same 50 held-out passages per domain as before.
Downstream: ARC-Easy (first 500 test questions, highest mean log-prob per token), LAMBADA (first
1000, exact greedy last word), rep4 = share of repeated 4-grams in 100-token greedy continuations
of 25 Wikipedia and 25 Python prompts. Training: 300 steps on wikitext-2 train, AdamW lr 1e-5,
batch 8 x 256, no weight decay. KD = KL divergence to the untouched model's next-token
distribution (bf16 teacher, no gradients). 1B+ models: embeddings frozen, 8-bit Adam states.
The raw JSON (`workshop.json`) stayed on the Colab runtime; every number below is also printed in
the notebook outputs.

## A. Qwen2.5-0.5B: distillation vs plain training (3 seeds)

| Before training | Wiki | Web | Code | Biomed | Ch 62 | ARC-E | LAMBADA | rep4 wiki | rep4 code |
|---|---|---|---|---|---|---|---|---|---|
| untouched | 2.946 | 2.516 | 0.950 | 2.168 | 1688 | 0.596 | 0.519 | 0.513 | 0.262 |
| two weights zeroed | 9.864 | 9.925 | 10.024 | 9.975 | 195 | 0.288 | 0.000 | 0.908 | 0.926 |

| After 300 steps | Wiki | Web | Code | Biomed | Ch 62 |
|---|---|---|---|---|---|
| zeroed, KD (s0/s1/s2) | 2.950/2.954/2.952 | 2.798/2.817/2.758 | 2.303/2.097/2.052 | 2.413/2.418/2.320 | 125/59/152 |
| zeroed, plain | 2.675/2.683/2.684 | 3.050/3.083/2.998 | 2.487/2.598/2.506 | 2.635/2.651/2.515 | 223/124/153 |
| undamaged, plain s0 | 2.645 | 2.711 | 1.008 | 2.331 | 1578 |
| undamaged, KD s0 | 2.949 | 2.527 | 0.959 | 2.177 | 1679 |

Gap to matching undamaged run (wiki/web/code/biomed): KD 0.003 / 0.26 / 1.19 / 0.21; plain 0.04 / 0.33 / 1.52 / 0.27.
Downstream s0 after training: undamaged 0.604 / 0.462 / rep4 code 0.260; zeroed plain 0.498 / 0.319 / 0.586; zeroed KD 0.496 / 0.392 / 0.718.

## B. OLMo-1B-0724-hf

Layer 1 MLP writes channel 1764 at the first token (mean -263). Top contributor [1764, 1710];
second 7579; 8041 not in top 5. Zeroing [1764,1710] alone: wiki 2.752 -> 9.421. [1764,7579] alone: no change.

| After 300 steps | Wiki | Web | Code | Biomed | Ch 1764 |
|---|---|---|---|---|---|
| zeroed s0/s1/s2 | 2.648/2.645/2.655 | 2.931/2.925/2.857 | 1.400/1.506/1.399 | 2.479/2.452/2.448 | -21/-13/-20 |
| undamaged s0/s1/s2 | 2.631/2.623/2.643 | 2.761/2.727/2.786 | 1.043/1.026/1.038 | 2.529/2.494/(see nb) | -255/-252/- |

Downstream: untouched ARC-E 0.586, LAMBADA 0.603; zeroed (no training) 0.296, 0.000;
after training undamaged 0.608, 0.581; zeroed 0.542, 0.539.

## C. Qwen2.5-0.5B, 2000 steps (seed 0)

| Run | step | Wiki | Web | Code | Biomed | Ch 62 |
|---|---|---|---|---|---|---|
| zeroed, lr 1e-5 | 300 | 2.675 | 3.050 | 2.487 | 2.635 | 223 |
|  | 1000 | 2.643 | 3.143 | 2.325 | 2.752 | 272 |
|  | 2000 | 2.671 | 3.278 | 2.402 | 2.862 | 294 |
| zeroed, lr 3e-5 | 2000 | 2.873 | 3.755 | 2.641 | 3.238 | 273 |
| undamaged, lr 3e-5 | 2000 | 2.909 | 3.885 | 1.780 | 3.385 | 1131 |

Downstream at 2000: zeroed lr 1e-5 ARC-E 0.528, LAMBADA 0.352; zeroed lr 3e-5 0.534, 0.314;
undamaged lr 3e-5 0.538, 0.290. Weights stay below 0.001 in size. lr 3e-5 is too high for this data.

## D. Qwen2.5-1.5B: ten weights writing channel 408 (layers 1 and 2, top 5 each)

Untouched 2.611 / 2.213 / 0.814 / 1.908, channel -6468. Zeroed 2.703 / 2.293 / 0.921 / 1.984, channel -73.

| After 300 steps (s0/s1/s2) | Wiki | Web | Code | Biomed | Ch 408 |
|---|---|---|---|---|---|
| zeroed | 2.333/2.336/2.343 | 2.308/2.313/2.316 | 0.893/0.892/0.892 | 1.992/1.997/1.997 | -122/-116/-121 |
| undamaged | 2.300/2.303/2.312 | 2.279/2.282/2.285 | 0.833/0.834/0.833 | 1.960/1.964/1.964 | -6310/-6334/-6318 |

Downstream: untouched ARC-E 0.714, LAMBADA 0.625; zeroed (no training) 0.744, 0.543;
after training zeroed 0.686, 0.603; undamaged 0.690, 0.608.

## E. Qwen2.5-0.5B, mixed Wikipedia + Python code training (7223 + 7223 chunks; code train = examples 0-15000, eval = 16000+)

| After 300 steps (s0/s1/s2) | Wiki | Web | Code | Biomed | Ch 62 |
|---|---|---|---|---|---|
| zeroed | 2.721/2.743/2.726 | 2.838/2.767/2.780 | 1.256/1.074/1.146 | 2.416/2.354/2.372 | 129/85/121 |
| undamaged | 2.686/2.692/2.678 | 2.620/2.610/2.621 | 0.967/0.968/0.968 | 2.242/2.245/2.239 | 1578/1581/1591 |

Gap: wiki 0.045, web 0.18, code 0.19, biomed 0.14. Downstream s0: zeroed ARC-E 0.534, LAMBADA 0.378;
undamaged 0.622, 0.468. Training on code repairs most of the code gap; the task-score gap stays.
