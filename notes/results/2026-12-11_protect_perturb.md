# Protect and perturb (11 Dec 2026)

Mentor's suggestion: find and freeze the key weights, disturb and retrain the rest.
Code: `notebook_03_cells/c00_protect_perturb.py` (+ `c01_protect_perturb_summary.py`). Qwen2.5-0.5B, L4 GPU, micro-batches of 4, seeds 0-2.

Disturb: every attention/MLP weight not protected becomes 0.9*w + 0.1*std(W)*noise.
Protected (kept exactly, restored after every optimizer step): the largest 0.01% of entries
of each matrix by size (35,688 weights, includes both critical weights), or a random 0.01%.
Then 300 steps on wikitext-2 train, lr 1e-5, batch 8, no weight decay.

## Means of 3 seeds (sd in brackets, wiki only)

| Kept fixed | Step | Wiki | Web | Code | Biomed | Ch 62 |
|---|---|---|---|---|---|---|
| not disturbed | 0 | 2.9457 | 2.5155 | 0.9500 | 2.1680 | 1688 |
|  | 300 | 2.6466 (0.0015) | 2.7114 | 1.0080 | 2.3316 | 1579 |
| nothing | 0 | 3.4418 (0.0061) | 2.9469 | 1.3417 | 2.5658 | 1206 |
|  | 300 | 2.7286 (0.0040) | 2.8820 | 1.2367 | 2.4800 | 910 |
| top 0.01% | 0 | 3.4941 (0.0027) | 3.0002 | 1.3736 | 2.6116 | 1344 |
|  | 300 | 2.7318 (0.0045) | 2.8863 | 1.2441 | 2.4850 | 1094 |
| random 0.01% | 0 | 3.4662 (0.0367) | 2.9726 | 1.3583 | 2.5841 | 1183 |
|  | 300 | 2.7270 (0.0051) | 2.8879 | 1.2325 | 2.4732 | 906 |

Per seed, final wiki: none 2.6445/2.6474/2.6479; perturb_all 2.7335/2.7238/2.7286;
protect_top 2.7376/2.7265/2.7313; protect_rand 2.7234/2.7233/2.7343.

- Which weights are protected makes no difference: all three disturbed runs end at 2.73 on wiki,
  within one sd on every domain.
- All end worse than the undamaged model: +0.08 wiki, +0.17 web, +0.23 code, +0.15 biomed.
- Protecting the top weights does not reduce the initial damage (3.49 vs 3.44 for nothing fixed),
  and channel 62 falls 1688 -> 1344 although both critical weights are kept exactly. Untested
  reading: the kept weights are out of balance with the shrunken rest of their neurons.
- An earlier single-seed T4 run (seed 0) gave the same picture: top 2.730, random 2.725 on wiki.
- The raw JSON was lost when the Colab runtime was recycled; the printed summary is in the notebook.
