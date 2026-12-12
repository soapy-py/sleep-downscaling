# Two weights, one channel

What fine-tuning repairs after a language model loses its most important weights.
CS 2823R course project (Harvard, Fall 2026), Sophie Chen.

The report is `paper/report.pdf` (4 pages plus appendix). The course poster is `poster/poster.pdf`.

## Findings

Loss is cross-entropy on 50 held-out passages from each of four kinds of text (Wikipedia, web,
Python code, biomedical abstracts). Task scores are ARC-Easy and LAMBADA.

1. **How you shrink matters more than how much.** In Qwen2.5-0.5B, removing 0.1% of every
   matrix's norm by scaling costs nothing; removing the same amount by capping the largest
   weights raises the Wikipedia loss from 2.95 to 6.77.
2. **Two weights carry the damage.** The largest entries of the MLP output matrices of layers 2
   and 3 (row 62): +1.49 and +0.09 alone, +6.92 together.
3. **The damage runs through one channel.** Restoring residual channel 62 at the first token
   removes 91% of the damage.
4. **Fine-tuning restores loss, not capability.** After 300 steps on Wikipedia the loss is within
   0.04 of an undamaged model, but the weights and the channel stay near zero, code stays more than
   1.4 nats worse, and ARC-Easy and LAMBADA are 11 and 14 points lower.
5. **The usual fixes do not close the gap.** Distillation from the undamaged model, 2000 steps of
   training and protecting key weights while disturbing the rest all leave it open.
6. **How you damage matters too.** Removing the two whole neurons costs +0.23 and recovers almost fully.
7. **Other models.** OLMo-1B, where one weight breaks the model, shows the same pattern at a smaller
   size. Qwen2.5-1.5B has the same kind of channel but depends on it far less.

The original sleep-inspired question (does a proportional shrink help later fine-tuning?) came out
negative: no shrink helped, and fine-tuning did not grow the weights.

## Layout

```
paper/                 report.tex / report.pdf (final 4-page report), main.tex (longer Dec 2 draft), figures, refs.bib
poster/                course poster, its builder and figures
notebook_02_cells/     Colab cells for shrinking, zeroing, patching, repair and the 1.5B scan (Dec 2)
notebook_03/           03_ablation_test.ipynb (Dec 11 runs) and its cells as .py files
notes/results/         one note per experiment, with all numbers
00_*.ipynb, 01_*.ipynb early notebooks
train.py, prepare.py   from-scratch trainer from the original October plan (not used for the results)
```

## Running the experiments

The files in `notebook_02_cells/` and `notebook_03/cells/` are Colab cells. Run them in order in a
GPU runtime. The Dec 11 runs used an L4 (22.5 GB); 1B+ models use frozen embeddings and 8-bit Adam
states (`bitsandbytes`) to fit. Results are written as JSON to `/content/shrink_vs_decay/`.

Requirements: `torch`, `transformers`, `datasets`, `numpy`, `matplotlib`, `bitsandbytes`.

## Original plan (October 2026)

The project began as a comparison of sleep-like proportional weight downscaling with weight decay
during mid-training on chemistry text, using the from-scratch trainer in `train.py`. The
mid-training stage barely changed the model, so the experiments moved to Qwen2.5-0.5B on Colab.
The original design is in `notes/edit_map.md`.
