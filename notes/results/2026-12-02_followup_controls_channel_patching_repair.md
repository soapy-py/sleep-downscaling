# Follow-up tests: pair controls, channel 62, patching, two-weight repair seeds, 10x learning rate (2 Dec 2026)

Notebook: `02_full_pipeline.ipynb`, cells "FOLLOW-UP TESTS" and "Patching test". Code for both is in `notebook_02_cells/c11_followup.py` and `c12_patch.py`. Qwen2.5-0.5B, float32, T4 GPU. Numbers read from printed output. Raw file on the Colab runtime: `/content/shrink_vs_decay/followup_tests.json`.

Critical weights: layer 2 down_proj [62, 813] = -0.4492, layer 3 down_proj [62, 2247] = -0.5195. Baseline wikitext loss 2.9457.

## Channel 62 with the single weights zeroed (50 passages, first token)

| Zeroed | Loss change [95% CI] | Layer 2 writes | Layer 3 writes | Stream after layer 3 |
|---|---|---|---|---|
| nothing | 0 | 776.7 | 887.5 | 1667 |
| layer-2 weight | +1.4875 [1.3864, 1.6061] | 26.6 | 810.4 | 840 |
| layer-3 weight | +0.0873 [0.0790, 0.0965] | 776.7 | 349.6 | 1129 |
| both | +6.9184 [6.7458, 7.0887] | 26.6 | 158.7 | 188 |

- Layer 3 writes less, not more, when the layer-2 weight is zeroed (887.5 to 810.4).
- This contradicts an earlier capping test (cap layer 2: layer 3 writes 1208 against 889; about 160 weights capped per layer, 10 passages). The compensation claim does not hold under the single-weight intervention. Why capping gives the opposite sign is not known.
- Both weights feed channel 62. One alone leaves 50% (840) or 68% (1129) of the signal. Both leave 11% (188).

## Patching channel 62 after layer 3 (no training, 50 passages)

A forward hook on layer 3's output overwrites channel 62 with values recorded from another run of the same passage. Self-patch check (clean model, its own values): +0.0000.

| Condition | Loss change [95% CI] |
|---|---|
| both zeroed, no patch | +6.9184 [6.7458, 7.0887] |
| both zeroed + clean channel 62, all tokens | +0.6063 [0.5649, 0.6470] |
| both zeroed + clean channel 62, first token only | +0.6175 [0.5763, 0.6578] |
| both zeroed + clean channel 490 (control) | +6.4241 [6.2512, 6.5976] |
| layer-2 weight zeroed, no patch | +1.4875 [1.3864, 1.6061] |
| layer-2 zeroed + clean channel 62, all tokens | +0.6063 [0.5649, 0.6470] |
| layer-2 zeroed + clean channel 62, first token | +0.6133 [0.5725, 0.6537] |
| layer-2 zeroed + clean channel 490 (control) | +1.6138 [1.5065, 1.7325] |
| clean model + channel 62 from "both zeroed", all tokens | +5.8940 [5.7290, 6.0533] |
| clean model + channel 62 from "both zeroed", first token | +5.8785 [5.7151, 6.0366] |
| clean model + channel 62 from "layer-2 zeroed", all tokens | +0.2612 [0.2378, 0.2849] |
| clean model + channel 62 from "layer-2 zeroed", first token | +0.2569 [0.2335, 0.2806] |

- Restoring channel 62 at the first token removes 91% of the two-weight damage (6.92 to 0.62). Corrupting it in a clean model produces 85% of the damage (5.88).
- First token only and all tokens give the same answer, so the effect is at the first token.
- The all-token patch gives the same value (0.6063) for "both" and "layer-2 only". That is expected: the layer-3 weight only touches channel 62 of layer 3's output, so the patch removes its whole effect.
- The remaining +0.61 is the part of the layer-2 weight's effect that does not go through channel 62 after layer 3.
- Not tested: which later layers read channel 62. To check in the literature before citing: "massive activations" at the first token, and the super-weight paper's "super activations".

## Pair controls (no training, 50 passages)

| Pair | Loss change |
|---|---|
| the two critical weights | +6.9184 [6.7458, 7.0887] |
| 2nd largest of each: L2 [62, 4376] = +0.371, L3 [62, 3016] = -0.516 | +0.0538 [0.0470, 0.0610] |
| 3rd to 11th largest of each (9 pairs) | between -0.0004 and +0.0002 |
| 10 random pairs in row 62 of both matrices | max +0.0000 |
| 10 random pairs from the 1000 largest of each matrix | max +0.0001 |

## Training runs on the T4 (300 steps on wikitext, all weights trained)

The first attempt ran out of memory at batch 8. The rerun splits each batch of 8 into 4 pieces of 2 with gradients accumulated (same gradient; checked on a small model to 1e-5; see `c0_helpers_t4_split_batches.py`). Each run took 18 minutes.

Final losses (start values: both zeroed 9.8640 / 9.9246 / 10.0237 / 9.9755; undamaged 2.9457 / 2.5155 / 0.9500 / 2.1680):

| Run | Wikitext | General | Code | Biomedical |
|---|---|---|---|---|
| both zeroed, seed 0 | 2.6887 | 3.1274 | 2.8973 | 2.5980 |
| both zeroed, seed 1 | 2.7002 | 3.1123 | 3.1794 | 2.6172 |
| both zeroed, seed 2 | 2.6927 | 3.1087 | 3.1049 | 2.6548 |
| both zeroed, mean | 2.6939 | 3.1161 | 3.0605 | 2.6233 |
| undamaged, seed 1 | 2.6613 | 2.7096 | 1.0048 | 2.3273 |
| undamaged, seed 2 | 2.6548 | 2.7056 | 1.0092 | 2.3258 |
| both zeroed, seed 0, earlier L4 run | 2.6921 | 3.0716 | 2.8397 | 2.5586 |
| undamaged, seeds 1 and 2, earlier L4 runs | 2.6611, 2.6560 | 2.7120, 2.7090 | 1.006, 1.009 | not logged |

- Undamaged runs agree across the two GPUs within 0.003. The both-zeroed seed 0 differs by 0.003 on wikitext and 0.04 to 0.06 on untrained domains.
- Undamaged 3-seed means used on the poster (seed 0 from L4, seeds 1 and 2 from T4): 2.6532 / 2.7100 / 1.0072 / 2.3310. Gaps for both zeroed: 0.041 / 0.406 / 2.053 / 0.292. Gaps for layer-2 zeroed (L4 runs): 0.019 / 0.095 / 0.189 / 0.075.

Zeroed weights and channel-62 signal during training (stream after layer 3, first token, 5 passages), both zeroed:

| Step | L2 weight (seeds 0, 1, 2) | L3 weight | Signal |
|---|---|---|---|
| 0 | 0 | 0 | 194.1 |
| 25 | -0.00015, -0.00016, -0.00017 | -0.00021, -0.0002, -0.0002 | 113.8, 144.0, 215.0 |
| 100 | -0.0002, -0.0002, -0.00022 | -0.00029, -0.00028, -0.00029 | 50.2, 125.4, 97.4 |
| 200 | -0.0002, -0.0002, -0.00022 | -0.00031, -0.0003, -0.00031 | 120.4, 124.2, 133.3 |
| 300 | -0.0002, -0.0002, -0.00022 | -0.00033, -0.00031, -0.00032 | 119.7, 128.1, 148.2 |

Undamaged runs: weights barely move (-0.44922 to about -0.4491), signal 1683 falling to about 1605.

## 10 times the learning rate (1e-4), seed 0

| Run | Wikitext | General | Code | Biomedical | L2 weight at 300 | L3 weight at 300 | Signal at 300 |
|---|---|---|---|---|---|---|---|
| both zeroed | 9.8640 -> 3.1268 | 3.8278 | 1.9298 | 3.4129 | -0.00088 | -0.00128 | 238.4 |
| undamaged | 2.9457 -> 3.2658 | 4.1855 | 2.6791 | 3.7337 | -0.44718 | -0.52191 | 1574.1 |

- The zeroed weights moved about 0.001 where up to about 0.03 was possible, so they did not regrow.
- This learning rate is too high for this setup: the undamaged model ends worse than it started on wikitext (3.27 against 2.95). So this is a weak regrowth test. One seed.
- The damaged model ends lower than the undamaged one here. One seed at an unstable learning rate; not interpreted.
