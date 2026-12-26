# Project Context: Superficial Repair After Super-Weight Removal (`soapy-py/sleep-downscaling`)

## Core Finding & Narrative
- Target: 4-page ICLR/ICML/NeurIPS workshop paper (Feb 1, 2027) building on CS 2823R report (`report_final.pdf`).
- Main thesis ("Superficial Repair"): After removing critical "super weights" in early MLP `down_proj` layers, standard fine-tuning (300 steps on WikiText-2, AdamW, `lr=1e-5`, batch 8, no weight decay) restores training-domain loss to within 0.02–0.04 of an undamaged model *without* rebuilding the weights or the first-token massive activation, while leaving out-of-domain text (Python code) and downstream tasks (`ARC-Easy`, `LAMBADA`) degraded.

## Confirmed Results So Far
- **Qwen2.5-0.5B (float32):** Two weights in `mlp.down_proj` (Layer 2 `[62, 813]` = -0.449, Layer 3 `[62, 2247]` = -0.520) write into channel 62 (token 0, ~1667). Zeroing both costs +6.92 nats (4.4× sum of singles). Patching healthy channel 62 at token 0 removes 91% of damage (+6.92 -> +0.62); control channel 490 removes 7%.
  - Plain Wikipedia repair (300 steps): Wiki recovers (9.86 -> 2.69 vs 2.65 intact), but channel 62 stays dead (50–215), Python code stays +1.44 to +2.05 worse, ARC-Easy is -11 pts (0.50 vs 0.60), LAMBADA is -14 pts (0.32 vs 0.46).
  - Controls already run: 2,000-step training (weights stay <0.001, channel <=17%), Wikipedia KL distillation (code gap 1.19 vs 1.52, ARC still 0.50), 50/50 Wiki+Code mix (code gap closes to 0.19, but ARC/LAMBADA still -9 pts), protect-and-perturb (negative, 2.73 vs 2.65).
  - **Whole-Neuron Paradox (CRACKED — 3 seeds on L4 + OLMo-1B cross-family replication, `notes/results/2026-12-25_whole_neuron_diagnostics.md`):**
    - Mechanism: **RMSNorm/LayerNorm scale-invariance & off-channel ratio.** Zeroing only the two super weights collapses ch62 (`1687.5 -> 194.9`) while leaving both super-neurons firing (`L2_a0 = -1708.5`, `L3_a0 = -1273.4`) and blasting `other_L2 = 274.4` into the remaining 895 channels (`ch_efrac: 97.2% -> 33.4%`, rotating L4 post-RMSNorm token-0 direction to `cos = 0.657`, `diff_off = 31.81`). Zeroing the two whole neurons drops ch62 similarly (`215.9`) *and* shrinks `other_L2` 6× (`285.0 -> 48.9`), preserving `ch_efrac = 94.9%` and post-RMSNorm direction (`L4 cos = 0.993`, `L12 cos = 0.985`).
    - Causal 2×2 patching after L3: Patching `two_neurons`'s `other_895` into `two_weights` at token 0 (leaving `ch62 = 195` dead) removes 90.9% of damage (`+6.918 -> +0.628`, matching restoring `ch62 = 1688` at `+0.617`). Conversely, injecting `two_weights`'s `other_895` into `two_neurons` reproduces `+5.794` nats. Top-10 off-channel weights carry most of the toxicity (`9.864 -> 4.063` vs `rand-10 = 9.901`).
    - 3-seed Qwen2.5-0.5B repair on one GPU (L4): `intact` ARC-E `0.596 ± 0.011`, LAMBADA `0.454 ± 0.013`, Code `1.008 ± 0.002`; `two_weights` ARC-E `0.504 ± 0.005` (-9.2 pts), LAMBADA `0.314 ± 0.006` (-14.0 pts), Code `2.530 ± 0.048`, `rep4_code = 0.651`; **`two_neurons` ARC-E `0.618 ± 0.007`, LAMBADA `0.455 ± 0.007`, Code `1.064 ± 0.003` (zero capability loss!).**
    - Cross-family replication on **OLMo-1B** (step 0): `single_weight L1[1764,1710]` -> Wiki `+6.674` (`9.426`), `ch1764 = -6.5`, `other_L2 = 37.3`, `sink_L4+` collapses `0.622 -> 0.060`, stopwords `0.320 -> 0.481`; **`whole_neuron L1[:,1710]` -> Wiki `+0.482` (`3.234`, 14× gentler!), `ch1764 = -6.5` (identical), `other_L2` drops `37.3 -> 5.5`, `sink_L4+` survives at `0.435`, stopwords `0.330`!**
    - Sink nuance: In OLMo-1B, single-weight ablation destroys L4+ sink attention (`0.622 -> 0.060`); in Qwen2.5-0.5B it over-attracts sink attention (`0.450 -> 0.543`) and collapses 50% of Wiki predictions onto `'.\n\n'`. Both stem from post-norm directional rotation at token 0.
- **OLMo-1B (0724, bf16 + frozen embeddings + 8-bit AdamW):** Single super weight L1 `[1764, 1710]` -> Wiki 2.75 -> 9.42 -> 2.65 (vs 2.63 intact), channel 1764 stays at 8%, ARC-Easy -6.6 pts, LAMBADA -4.2 pts (seed 0).
- **Qwen2.5-1.5B:** 10 weights across L1/L2 write -6750 into channel 408; removing 99% costs only +0.09 and recovers cleanly.
- **Phi-3-mini-4k-instruct (3.8B, 3 seeds on A100, `phi3_superficial_repair.json`):** 6 Yu et al. super weights in L2/L4 -> channels 525, 1113, 1693.
  - Mechanistic replication holds: train loss recovers (~6.4–8.4 -> ~2.1) *without* rebuilding super activations (`ch_525` stays at 8.4%: -278 vs -3290; `ch_1113` at 17.3%: -387 vs -2237; `ch_1693` at 24.0%: +566 vs +2358).
  - Scaling nuance: Unlike Qwen2.5-0.5B's sharp OOD code spike, 3.8B shows a uniform ~+0.11 nat tax across all 4 domains (+0.107 Wiki, +0.118 Web, +0.107 Biomed, +0.105 Code) and a smaller but tight -2.1 pt ARC-Easy drop (0.683 ± 0.003 vs 0.662 ± 0.003).
  - Monotonic ARC-Easy scaling trend across families/sizes: Qwen2.5-0.5B (-10 to -11 pts) -> OLMo-1B (-6.6 pts) -> Phi-3-mini 3.8B (-2.1 pts).
  - Caveat: Phi-3 LAMBADA scored 0.000 for both intact and damaged due to a SentencePiece leading-space tokenization bug in `eval_lambada` (fix: tokenize full text and diff against `ctx_ids` instead of encoding `" " + target` separately).

## Active & Queued Experiments (2-Day A100 Sprint)
1. **Done (`04_phi3_superficial_repair.ipynb`):** 3.8B cross-family generalization complete (3 seeds, saved to `/content/drive/MyDrive/shrink_vs_decay/phi3_superficial_repair.json`; LAMBADA invalid due to SentencePiece bug, ARC-Easy + 4-domain loss valid).
2. **Done (`05_whole_neuron_diagnostics.ipynb`):** Whole-Neuron Paradox cracked mechanistically & causally (3 seeds on L4 + OLMo-1B step-0 replication; logged in `notes/results/2026-12-25_whole_neuron_diagnostics.md`). Also provides clean 3-seed Qwen2.5-0.5B ARC-Easy/LAMBADA error bars on one GPU.
3. **Next to run (`06_olmo_and_weight_decay.ipynb`):** Qwen2.5-0.5B weight-decay sweep (`0.0, 0.01, 0.1, 0.3` × 3 seeds + stronger cumulative decay stress test testing McClendon et al., 2026) + 3-seed OLMo-1B cleanup on one GPU (`intact`, `single_weight`, and `whole_neuron` fine-tuning with ARC-Easy/LAMBADA on all 3 seeds). Save path: `/content/drive/MyDrive/shrink_vs_decay/olmo_and_wd_cleanup.json`.

## Working Rules
- Always save raw JSONs incrementally to Google Drive (`/content/drive/MyDrive/shrink_vs_decay/`).
- Never claim super weights or massive activations as novel—credit Yu et al. (2024) and Sun et al. (2024). Keep novelty focused on superficial repair, capability-loss gap, and the whole-neuron paradox.
- Be objective and neutral; flag limitations and single-seed caveats explicitly.
