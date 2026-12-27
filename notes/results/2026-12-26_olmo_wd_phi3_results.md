# Weight-Decay Sweep, OLMo-1B 3-Seed Repair & Phi-3 Step-0 Whole-Neuron Paradox (26 Dec 2026)

Notebook: `06_olmo_and_weight_decay.ipynb` (Colab L4, 22.5 GB).
Raw JSON: `/content/drive/MyDrive/shrink_vs_decay/olmo_and_wd_cleanup.json` (plots in `figs_06/`).
Qwen2.5-0.5B: float32, AdamW `lr=1e-5`, batch `8 x 256` (`micro=4`).
OLMo-1B (`allenai/OLMo-1B-0724-hf`): float32 + 8-bit AdamW + frozen embeddings (`micro=2`, L4), 3 seeds on one GPU, 300 steps WikiText-2, with ARC-Easy (500), LAMBADA (1000), `rep4`, and post-repair attention-sink mass (`L4+`, 15 passages Wiki & Code).
Phi-3-mini (`microsoft/Phi-3-mini-4k-instruct`, 3.8B): step-0 check in `bfloat16` (no training), 6 Yu et al. super weights (L2/L4 -> channels 525, 1113, 1693) vs their whole neurons, plus post-RMSNorm cosine similarity after Layer 4 (`L5_post_cos_t0`) and mid-network (`L16_post_cos_t0`), attention sinks (`L5+`), and SentencePiece-fixed LAMBADA (`n=250`).

## 1. Qwen2.5-0.5B Weight-Decay Sweep (Testing McClendon et al., 2026)

### 1A. Standard 300-Step Sweep (`lr=1e-5`, 3 seeds, `two_weights` zeroed)

| Weight Decay | Wiki | Code | Ch 62 | `w_L2` | `mnorm` ratio | ARC-Easy | LAMBADA |
|---:|---|---|---|---:|---:|---|---|
| 0.00 | 2.6808 ± 0.0043 | 2.5304 ± 0.0483 | 166.5 ± 41.6 | -0.000221 | 1.00004 | 0.5040 ± 0.0049 | 0.3137 ± 0.0056 |
| 0.01 | 2.6807 ± 0.0062 | 2.5783 ± 0.0239 | 172.6 ± 35.0 | -0.000218 | 1.00001 | 0.4993 ± 0.0084 | 0.3093 ± 0.0103 |
| 0.10 | 2.6768 ± 0.0037 | 2.5589 ± 0.0347 | 193.3 ± 18.3 | -0.000217 | 0.99974 | 0.5040 ± 0.0059 | 0.3093 ± 0.0221 |
| 0.30 | 2.6818 ± 0.0043 | 2.6301 ± 0.0238 | 134.4 ± 56.8 | -0.000215 | 0.99915 | 0.5060 ± 0.0033 | 0.3233 ± 0.0208 |

### 1B. Stronger Cumulative Weight-Decay Stress Test (seed 0)

| Run | Wiki | Code | Ch 62 | `w_L2` | `mnorm` ratio | ARC-Easy | LAMBADA |
|---|---:|---:|---:|---:|---:|---:|---:|
| `two_weights` 2000 steps, `lr=1e-5, wd=0.3` | 2.6662 | 2.5004 | 249.0 | -0.00022 | 0.9943 | 0.5360 | 0.3540 |
| `two_weights` 300 steps, `lr=1e-5, wd=10.0` (~3% decay) | 2.6761 | 2.7723 | 165.2 | -0.00020 | 0.9705 | 0.4980 | 0.3420 |
| `intact` 300 steps, `lr=1e-5, wd=10.0` (~3% decay) | 2.6472 | 1.0250 | 1339.0 | -0.43574 | 0.9705 | 0.6140 | 0.4610 |

**Takeaway:** Weight decay during fine-tuning does **not** rebuild the super weights or channel 62 and does **not** close the OOD or downstream capability gap—even at `wd=10.0` (3% actual matrix-norm decay, where `intact` stays completely healthy) or 2,000 steps at `wd=0.3`. The difference from McClendon et al. (2026) reflects pretraining vs. fine-tuning, not missing weight decay.

## 2. OLMo-1B 3-Seed Repair & Post-Repair Sinks (Same GPU, L4, 300 steps)

| Condition | Wiki | Code | Ch 1764 | ARC-Easy (3 seeds) | LAMBADA (3 seeds) | `SinkW` (L4+) | `SinkC` (L4+) |
|---|---|---|---|---|---|---:|---:|
| `intact` | 2.6339 ± 0.0083 | 1.0360 ± 0.0054 | -253.8 ± 5.4 | **0.5820 ± 0.0205** | **0.5840 ± 0.0041** | 0.651 | 0.346 |
| `single_weight` | 2.6435 ± 0.0036 | **1.4542 ± 0.0526** | -25.8 ± 3.5 | **0.4887 ± 0.0689** | **0.5053 ± 0.0253** | 0.578 | 0.324 |
| `whole_neuron` | 2.6720 ± 0.0130 | **1.1958 ± 0.0698** | -21.5 ± 3.5 | **0.5927 ± 0.0084** | **0.5693 ± 0.0158** | 0.638 | 0.401 |

**Takeaways:**
- **Superficial repair holds across 3 seeds in OLMo-1B:** Wiki recovers to within `+0.010` nats (`2.644` vs `2.634`), while Code stays `+0.418` worse, ARC-Easy drops **-9.3 pts** (note high seed variance `±0.069` on `single_weight`), and LAMBADA drops **-7.9 pts** (`0.505 ± 0.025` vs `0.584 ± 0.004`).
- **Whole-Neuron Paradox after fine-tuning replicates in OLMo-1B:** Even though `ch1764` stays just as dead (`-21.5` vs `-25.8`), `whole_neuron` fully preserves ARC-Easy (`0.593 ± 0.008` vs `0.582 ± 0.021`), nearly matches intact LAMBADA (`0.569 ± 0.016`), and cuts the Code gap by >60% (`+0.160` vs `+0.418`).
- **Post-repair attention sinks:** `single_weight` rebuilds most of its step-0 collapsed L4+ sink mass (`0.060 -> 0.578` Wiki, `0.324` Code) without restoring channel 1764, yet downstream capability remains degraded.

## 3. Phi-3-mini (3.8B) Step-0 Whole-Neuron Paradox Check (`bfloat16`)

| Condition | Wiki | Web | Code | Biomed | `other_L2` | `ch_efrac` | `postL4_cos` (`diff_off`) | `L16_cos` | `sink_L5+` | LAMBADA (250) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` | 2.161 | 1.890 | 0.627 | 1.613 | 655.1 | **0.981** | 1.000 (0.00) | 1.000 | 0.674 | **0.668** |
| `six_weights` | **6.602** | **9.126** | **5.657** | **8.728** | **1188.4** | **0.317** | **0.609 (6.21)** | 0.789 | 0.489 | **0.004** |
| `whole_neurons` | **2.248** | **1.929** | **0.665** | **1.653** | **86.7** | **0.986** | **0.813 (1.25)** | **0.915** | 0.604 | **0.676** |
| `three_rows` | 14.825 | 14.406 | 12.428 | 13.923 | 2261.2 | 0.000 | 0.453 (7.72) | 0.300 | 0.316 | — |
| `keep_ch_zero_rest` | 2.263 | 1.923 | 0.652 | 1.650 | 97.7 | 0.999 | 0.902 (1.16) | 0.965 | 0.655 | — |

**Takeaway:** **Full 3-family replication of the Whole-Neuron Paradox and RMSNorm off-channel ratio mechanism (`Qwen2.5-0.5B`, `OLMo-1B`, `Phi-3-mini 3.8B`).** In `Phi-3-mini`, removing the 6 single super weights inflates `other_L2` (`655.1 -> 1188.4`), crashes `ch_efrac` (`0.981 -> 0.317`), rotates post-Layer-4 RMSNorm direction (`cos = 0.609`, `diff_off = 6.21`), spikes Wiki by `+4.44` nats (Web `+7.24`), and destroys LAMBADA (`0.668 -> 0.004`). Removing the corresponding whole neurons drops `other_L2` 7.6× (`655.1 -> 86.7`), preserves `ch_efrac = 0.986` and low off-channel distortion (`diff_off = 1.25`, `L16_cos = 0.915`), cuts Wiki damage **51×** (`+0.087` nats), and leaves SentencePiece-fixed LAMBADA completely undamaged (**`0.676`** vs `0.668`).
