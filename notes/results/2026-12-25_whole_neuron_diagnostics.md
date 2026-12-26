# Whole-Neuron Paradox & Attention-Sink Diagnostics (25 Dec 2026)

Notebook: `05_whole_neuron_diagnostics.ipynb` (Colab L4, 22.5 GB).
Raw JSON: `/content/drive/MyDrive/shrink_vs_decay/whole_neuron_diagnostics.json` (plots in `figs_05/`).
Qwen2.5-0.5B: float32, 300 steps WikiText-2, AdamW `lr=1e-5`, `weight_decay=0.0`, batch `8 x 256` (`micro=4`), **3 seeds** on one GPU (L4), with ARC-Easy (500), LAMBADA (1000, SentencePiece-safe full-string diffing), and `rep4` on all 3 seeds.
OLMo-1B (`allenai/OLMo-1B-0724-hf`): step-0 cross-family check in `bfloat16` (eager attention).

## Main Finding: Scale-Invariant RMSNorm Ratio Explains the Whole-Neuron Paradox

The paradox is resolved mechanistically and causally in `Qwen2.5-0.5B`, and replicates at step 0 in `OLMo-1B`:

- **Why single-weight zeroing is catastrophic:** Zeroing `L2[62, 813]` and `L3[62, 2247]` collapses channel 62 (`1687.5 -> 194.9`) while leaving both super-neurons firing massively (`L2_a0 = -1708.5`, `L3_a0 = -1273.4`) and writing large off-channel vectors (`off_L2 = 147.2` and `117.1`, total `other_L2 = 274.4`). Channel 62's share of token-0 L2 energy (`ch_efrac`) collapses from **97.2% -> 33.4%**, rotating the post-RMSNorm token-0 direction (`L4 post_cos = 0.657`, `diff_off = 31.81`; `L12 post_cos = 0.640`).
- **Why whole-neuron zeroing is 30× gentler:** Zeroing columns `813` (L2) and `2247` (L3) drops channel 62 almost identically (`215.9` vs `194.9`), **but also eliminates the neurons' off-channel writes**, shrinking `other_L2` by 6× (`285.0 -> 48.9`). Because RMSNorm is scale-invariant, the residual channel-62 energy fraction stays **94.9%** (vs 97.2% intact) and the post-RMSNorm token-0 direction is nearly untouched (`L4 post_cos = 0.993`, `diff_off = 4.39`; `L12 post_cos = 0.985`). Silencing the neurons at `gate_proj`/`up_proj` (`two_neurons_input`) produces identical results to 4 decimals.

## 1A. Step-0 Core Ablation Battery (Qwen2.5-0.5B)

| Condition | Wiki | Δ Wiki | Code | Ch 62 | Other L2 | `ch_efrac` | ARC-E | LAMBADA | `rep4_code` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` | 2.946 | +0.000 | 0.950 | 1687.5 | 285.0 | 0.972 | 0.596 | 0.519 | 0.262 |
| `two_weights` | 9.864 | +6.918 | 10.024 | 194.9 | 274.4 | 0.334 | 0.288 | 0.000 | 0.926 |
| `two_neurons` | 3.172 | +0.226 | 1.082 | 215.9 | 48.9 | 0.949 | 0.612 | 0.492 | 0.283 |
| `two_neurons_input` | 3.172 | +0.226 | 1.082 | 215.9 | 48.9 | 0.949 | — | — | — |
| `row_62` | 12.620 | +9.674 | 14.415 | 3.7 | 246.8 | 0.000 | 0.278 | 0.000 | 0.824 |
| `keep_ch62_zero_rest` | 3.581 | +0.636 | 1.179 | 1470.0 | 69.1 | 0.998 | — | — | — |
| `single_L2_weight` | 4.433 | +1.488 | 1.796 | 856.4 | 274.4 | 0.907 | — | — | — |
| `single_L2_neuron` | 3.134 | +0.189 | 1.047 | 454.2 | 87.5 | 0.963 | — | — | — |
| `single_L3_weight` | 3.033 | +0.087 | 1.042 | 1149.1 | 285.0 | 0.942 | — | — | — |
| `single_L3_neuron` | 2.990 | +0.044 | 0.997 | 1149.1 | 198.9 | 0.971 | — | — | — |

## 1D. Off-Channel Scaling & Top-k Concentration

- Uniformly scaling `W[!=62, col]` from `α = 1.0 -> 0.0` (with `[62, col] = 0`) smoothly eliminates the damage: Wiki `9.864 -> 8.723 (0.75) -> 6.690 (0.50) -> 4.328 (0.25) -> 3.468 (0.10) -> 3.172 (0.00)` as `L4_diff` drops `31.70 -> 4.19`.
- **Concentrated in top ~10–20 off-channel entries:** Zeroing only the top `k = 10` remaining off-channel weights out of 895 drops Wiki `9.864 -> 4.063` and Code `10.024 -> 1.895`, whereas `rand-10` remains `9.901 ± 0.052`. At `k = 50`: `3.397` vs `9.023 ± 0.415`.

## 1E. Causal 2×2 Token-0 Patching After Layer 3 (Wiki Δ vs Intact, 95% CI)

| Patching Condition | Wiki | Δ Wiki [95% CI] |
|---|---:|---:|
| `two_weights` unpatched | 9.864 | +6.918 [+6.746, +7.089] |
| `two_weights + intact_ch62 (t0)` | 3.563 | +0.617 [+0.576, +0.658] |
| `two_weights + intact_other895 (t0)` | 9.701 | +6.755 [+6.569, +6.935] |
| **`two_weights + two_neurons_other895 (t0)`** *(ch62 stays 195!)* | **3.574** | **+0.628 [+0.588, +0.668]** |
| `two_weights + two_neurons_other895 (all_tok)` | 3.183 | +0.237 [+0.210, +0.265] |
| `two_neurons` unpatched | 3.172 | +0.226 [+0.198, +0.253] |
| **`two_neurons + two_weights_other895 (t0)`** *(ch62 stays 216!)* | **8.740** | **+5.794 [+5.569, +6.004]** |
| `intact + two_neurons_ch62 (t0)` | 8.629 | +5.683 [+5.464, +5.886] |
| **`intact + two_neurons_full (t0)`** | **2.997** | **+0.052 [+0.043, +0.061]** |

Removing the off-channel write at token 0 while keeping `ch62 = 195` removes **90.9%** of the damage (`+6.918 -> +0.628`), identical to restoring `ch62 = 1688` (`+0.617`). Conversely, injecting `two_weights`'s off-channel vector into `two_neurons` reproduces `+5.794` nats.

## Part 2. 3-Seed Repair Comparison on One GPU (L4, 300 steps WikiText)

| Condition | Wiki | Web | Code | Biomed | Ch 62 | ARC-Easy | LAMBADA | `rep4_code` |
|---|---|---|---|---|---|---|---|---|
| `intact` | 2.6466 ± 0.0015 | 2.7114 ± 0.0007 | 1.0080 ± 0.0015 | 2.3316 ± 0.0031 | 1579.4 ± 2.5 | **0.5960 ± 0.0113** | **0.4537 ± 0.0125** | 0.2319 ± 0.0202 |
| `two_weights` | 2.6808 ± 0.0043 | 3.0436 ± 0.0353 | **2.5304 ± 0.0483** | 2.6001 ± 0.0605 | 166.5 ± 41.6 | **0.5040 ± 0.0049** | **0.3137 ± 0.0056** | **0.6511 ± 0.0464** |
| `two_neurons` | 2.6505 ± 0.0015 | 2.7396 ± 0.0025 | **1.0636 ± 0.0029** | 2.3477 ± 0.0010 | 378.3 ± 3.6 | **0.6180 ± 0.0065** | **0.4550 ± 0.0071** | 0.2918 ± 0.0162 |

- Across 3 seeds on one GPU, `two_weights` loses **-9.2 pts ARC-Easy** and **-14.0 pts LAMBADA** with a **+1.522** code gap and **2.8×** code repetition, whereas `two_neurons` suffers **zero capability degradation** (`ARC-E +2.2 pts`, `LAMBADA +0.1 pts`, code gap `+0.056`).

## Attention Sinks & Stopword Shifts: Qwen2.5-0.5B vs OLMo-1B

- **OLMo-1B Step-0 Cross-Family Replication (`L1[1764, 1710] = +0.6328`):**
  - `intact`: Wiki `2.752`, Code `0.922`, `ch1764 = -261.1`, `other_L2 = 37.3`, `sink_L4+ = 0.622`, `sw = 0.320`.
  - `single_weight`: Wiki **`9.426 (+6.674)`**, Code `7.246`, `ch1764 = -6.5`, `other_L2 = 37.3`, **`sink_L4+` collapses `0.622 -> 0.060`**, `sw` surges `0.320 -> 0.481`.
  - `whole_neuron`: Wiki **`3.234 (+0.482)`** (14× gentler!), Code `1.549`, `ch1764 = -6.5` (identical!), **`other_L2` drops `37.3 -> 5.5`**, **`sink_L4+` preserved at `0.435`**, `sw = 0.330`.
  - `row_1764`: Wiki `9.366 (+6.614)`, `ch1764 = -0.8`, `other_L2 = 37.3`, `sink_L4+ = 0.064`, `sw = 0.494`.
  - `keep_ch1764_zero_rest`: Wiki `3.009 (+0.257)`, `ch1764 = -261.1`, `other_L2 = 5.5`, `sink_L4+ = 0.660`, `sw = 0.323`.
- **Architecture nuance in attention-sink direction:** In `OLMo-1B`, the rotated token-0 direction destroys sink attention (`0.622 -> 0.060`), while whole-neuron pruning preserves it (`0.435`). In `Qwen2.5-0.5B`, the rotated token-0 direction *over-attracts* sink attention (`0.450 -> 0.543` Wiki, `0.440 -> 0.518` Code; `row_62` reaches `0.590`) and collapses 50% of Wiki predictions onto `'.\n\n'` while doubling Code stopword mass (`0.156 -> 0.318`). After 300 steps, `two_weights` returns average L4–23 sink mass near intact (`0.440` Wiki, `0.410` Code), showing aggregate sink mass alone does not capture the residual OOD/capability damage.
