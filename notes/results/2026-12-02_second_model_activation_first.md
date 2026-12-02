# Activation-first search, Qwen2.5-1.5B, no training (2 Dec 2026)

Cell: `notebook_02_cells/c14_activation_first.py`. T4, float32, 50 wikitext passages, baseline 2.6108. Raw file (Colab runtime only): `second_model_activation_first.json`.

Method: find the residual channel with the largest first-token value at mid-depth, trace which MLPs write it, rank the weights in that channel's row of down_proj by weight x input activation, zero the top ones.

## The channel

Largest first-token channels after layer 14: 408 (-6748), 520 (+5383), 940 (+4874). Channel 1421 from the size-based scan is not among them.

Channel 408 at the first token:

| Layer | Stream after layer | MLP writes |
|---|---|---|
| 0 | 0.6 | 0.3 |
| 1 | -3044 | -3044 |
| 2 | -6458 | -3414 |
| 3 | -6577 | -118 |
| 4 to 25 | -6644 to -6756 | each under 90 in size |
| 26 | -104 | +6632 |
| 27 | -15 | +88 |

Attention and everything else in each layer write under 3. The MLPs of layers 1 and 2 each write about half of the value, and the MLP of layer 26 removes it. In Qwen2.5-0.5B the two writers are layers 2 and 3 (channel 62, about 780 and 890).

## Which weights carry it

Layer 2, row 408 (total -3414): top five contributions -1072, -777, -736, -548, -283, from weights of size 0.37 to 0.39 (size ranks 18 to 23) times activations of 750 to 2770. The top five sum to about the whole write.

Layer 26, row 408 (total +6632): top five +2568, +2038, +1037, +466, +199, from weights of size 0.52 to 0.57 (size ranks 4 to 8).

The write is spread over about five weights per layer. In the 0.5B model one weight per layer dominates.

## Zeroing

The cell picked the two MLPs with the largest writes: layer 2 (a writer) and layer 26 (the remover). It did not pair layer 1 with layer 2. That test is in `2026-12-02_second_model_layers_1_2.md`.

| Zeroed | Loss change [95% CI] |
|---|---|
| top weight of layer 2 | +0.0325 [0.0256, 0.0395] |
| top weight of layer 26 | +0.0370 [0.0303, 0.0443] |
| both | +0.0328 [0.0269, 0.0396] (0.47 of the sum) |
| top 5 of layer 2 | +0.0516 [0.0414, 0.0618] |
| top 5 of layer 26 | +0.0411 [0.0338, 0.0488] |
| top 5 of both | +0.0499 [0.0402, 0.0592] |

Patching channel 408 at the first token after layer 26, top 5 of both zeroed: no patch +0.0499; clean value put back +0.0263; control channel 409 +0.0499; clean model given the damaged value +0.0379. Both sanity checks +0.0000. This patch is after the model has already removed the value, so it is not comparable to the 0.5B patching test.

## Reading

- Two adjacent early MLPs each write about half of a very large first-token value into one channel, as in the 0.5B model.
- The weights that carry it are found by activation, not by size. Removing one costs +0.03, against +1.49 for the layer-2 weight in the 0.5B model.
- The writer + remover pair is less than additive. Why is not tested.
