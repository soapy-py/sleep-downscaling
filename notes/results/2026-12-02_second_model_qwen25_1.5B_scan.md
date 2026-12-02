# Second-model scan, Qwen2.5-1.5B, no training (2 Dec 2026)

Cell: `notebook_02_cells/c13_second_model.py`. T4, float32. 28 layers, hidden size 1536. Baseline wikitext loss 2.6108 on the same 50 passages. Raw file (Colab runtime only): `second_model_qwen25_1.5B.json`.

Question: does Qwen2.5-1.5B have critical weights like the two in Qwen2.5-0.5B, found the same way (the largest weight in each layer's MLP output matrix)?

## Zeroing the largest weight in each layer's down_proj, one at a time

Every one of the 28 layers: loss change between -0.0002 and +0.0003.

Largest weights: 0.56 to 1.20 in size. 19 of the 28 sit in row 1421 (layers 1, 2, 4 to 20, 22). Others: row 609 (layers 0, 23, 25), 356 (layer 3), 113 (layer 21), 1105 (layer 24), 1361 (layer 26), 1424 (layer 27).

## Pairs among the four most costly layers (10, 17, 18, 19)

| Pair | Both zeroed | Sum of singles | Ratio |
|---|---|---|---|
| 10 + 17 | +0.0005 [0.0000, 0.0010] | +0.0005 | 1.01 |
| 10 + 18 | +0.0006 [-0.0002, 0.0016] | +0.0005 | 1.03 |
| 10 + 19 | +0.0004 [0.0000, 0.0009] | +0.0004 | 1.01 |
| 17 + 18 | +0.0006 [-0.0000, 0.0015] | +0.0006 | 1.02 |
| 17 + 19 | +0.0005 [0.0002, 0.0008] | +0.0005 | 1.01 |
| 18 + 19 | +0.0006 [-0.0000, 0.0014] | +0.0005 | 1.03 |

No pair costs more than the sum.

## Channel 1421

First-token value after layer 18: -818.8 with nothing zeroed, -819.0 / -819.1 / -819.3 with layer 17, layer 18 or both zeroed. Layers 17 and 18 write about 5 each into it. Patching it changes nothing (+0.0006 with or without the clean value).

## Reading

Searching by weight size finds no critical weight and no super-additive pair in this model. That is "not found by size", not "does not exist". See the activation-first search for what a different search finds.

## Limits

One search method (largest weight per layer, down_proj only). 50 wikitext passages. No training on this model.
