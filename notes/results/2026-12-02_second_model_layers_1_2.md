# Qwen2.5-1.5B: zeroing the layer-1 and layer-2 writers of channel 408 together (2 Dec 2026)

Cell: `notebook_02_cells/c15_layers12.py`. T4, float32, 50 wikitext passages, baseline 2.6108. No training. Raw file (Colab runtime only): `second_model_layers_1_2.json`. Last GPU job before the poster.

Channel 408 at the first token, intact model: layer 1 MLP writes -3044, layer 2 MLP writes -3414, stream after layer 2 is -6458.

## Top contributors (weight x input activation), row 408 of down_proj

Layer 1 (total -3044): [408, 5601] = -0.3848, contributes -1657 (size rank 12 in its matrix); [408, 3295] = -0.3789, -782 (rank 16); [408, 3750] = -0.3828, -424 (rank 13); [408, 4581] = +0.4082, -80 (rank 8); [408, 1316] = +0.3477, -23 (rank 33).

Layer 2 (total -3414): [408, 2417] = +0.3867, -1072 (rank 18); [408, 3029] = +0.3828, -777 (rank 19); [408, 5714] = +0.3809, -736 (rank 20); [408, 3716] = -0.3789, -548 (rank 22); [408, 8106] = -0.3750, -283 (rank 23).

## Zeroing

| Zeroed | Loss change [95% CI] | Layer 1 writes | Layer 2 writes | Stream after layer 2 |
|---|---|---|---|---|
| nothing | 0 | -3044.0 | -3414.2 | -6458.4 |
| top weight of layer 1 | +0.0422 [0.0337, 0.0512] | -1387.4 | -3673.0 | -5060.9 |
| top weight of layer 2 | +0.0325 [0.0256, 0.0395] | -3044.0 | -2342.2 | -5386.4 |
| both top weights | +0.0500 [0.0405, 0.0602] | -1387.4 | -2491.3 | -3879.2 |
| top 5 of layer 1 | +0.0523 [0.0405, 0.0643] | -78.5 | -3238.3 | -3317.6 |
| top 5 of layer 2 | +0.0516 [0.0414, 0.0618] | -3044.0 | 2.4 | -3041.9 |
| top 5 of both | +0.0917 [0.0731, 0.1096] | -78.5 | 6.6 | -72.7 |

Both top weights: 0.67 of the sum of the singles. Top 5 of both: 0.88 of the sum. Not super-additive.

## Patching channel 408, first token, output of layer 2 (top 5 of both zeroed)

| Condition | Loss change [95% CI] |
|---|---|
| clean model, own values | +0.0000 |
| zeroed, no patch | +0.0917 [0.0731, 0.1096] |
| zeroed + clean channel 408 | +0.0122 [0.0061, 0.0187] |
| zeroed + clean channel 409 (control) | +0.0917 [0.0731, 0.1096] |
| clean model + damaged channel 408 | +0.0835 [0.0654, 0.0997] |
| clean model again, no patch | +0.0000 |

## Reading

- Ten weights remove 99% of the first-token value of channel 408 and the loss rises by 0.09. In Qwen2.5-0.5B, removing 89% of the corresponding value (channel 62) raised the loss by 6.92. The larger model depends on this value about 75 times less.
- No super-additivity in the larger model.
- The channel is still what the zeroed weights act through: restoring it removes 87% of the damage, corrupting it in the clean model reproduces 91%, and the control channel does nothing.
- Layer 2's response to a weakened layer 1 is mixed: it writes more with the top layer-1 weight zeroed (-3673 against -3414) and less with the top five zeroed (-3238). No compensation claim.
- Not tested: the other large first-token channels in this model (520 and 940). One possible reason the model is less fragile is that the function is spread over several channels. That is a guess.

## Consequence for the write-up

The headline result (two weights, 4.4 times the sum, 6.92 nats) holds in the 0.5B model only. The mechanism (two adjacent early MLPs writing a large first-token value that the damage goes through) is shared with the 1.5B model. The poster and the paper draft both say this.
