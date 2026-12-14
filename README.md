# sleep-downscaling

Course project for CS 2823R at Harvard (Fall 2026).

I started out wanting to test an idea from sleep research: that the brain shrinks all its
synapses by the same factor during sleep, so strong connections stay strong relative to weak
ones. I wanted to see if doing something similar to a transformer's weights would help it keep
learning. It didn't, mostly because fine-tuning never grew the weights in the first place, so
there was nothing to shrink back.

While comparing different ways to shrink, I noticed that capping the largest weights broke
Qwen2.5-0.5B almost immediately, even when it removed very little. I traced that to two single
weights in layers 2 and 3. Zeroing both wrecks the model, and almost all of the damage goes
through one value in the residual stream at the first token.

Most of the project ended up being about what happens when you try to repair a model after
removing those weights:

- Fine-tuning brings the loss on the training text back, but the weights don't grow back and the
  model stays worse on other text and on ARC-Easy and LAMBADA.
- Distilling from the original model, training longer, and keeping the important weights fixed
  while disturbing the rest didn't close the gap. Adding code to the training data fixed most of
  the code loss but not the benchmark scores.
- Removing the whole neuron instead of just the one weight does much less damage.
- OLMo-1B (one critical weight) shows the same thing on a smaller scale. Qwen2.5-1.5B has the same
  kind of channel but barely depends on it.

All the numbers are in `notes/results/`, one file per experiment.

## What's here

```
notebook_02_cells/   Colab cells for the shrinking, zeroing, patching and repair experiments (Dec 2)
notebook_03/         notebook for the Dec 6-11 experiments, plus its cells as .py files
notes/results/       results for each experiment
00_*.ipynb, 01_*.ipynb   early exploration notebooks
train.py, prepare.py     from-scratch trainer from my original plan (not used for the final results)
```

## Running it

The cells in `notebook_02_cells/` and `notebook_03/cells/` are meant to be run in order in a
Colab GPU runtime. I used a T4 and an L4. The 1B+ models need frozen embeddings and 8-bit Adam
(`bitsandbytes`) to fit on an L4. Results get saved as JSON to `/content/shrink_vs_decay/`.

You'll need `torch`, `transformers`, `datasets`, `numpy`, `matplotlib` and `bitsandbytes`.

## Original plan

The first version of the project compared sleep-like downscaling with weight decay during
mid-training on chemistry text, using the trainer in `train.py`. Mid-training barely changed the
model, so I switched to fine-tuning pretrained Qwen models in Colab. The original design notes
are in `notes/edit_map.md`.
