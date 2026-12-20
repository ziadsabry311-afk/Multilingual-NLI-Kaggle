# Multilingual Natural Language Inference (NLI)

Three neural architectures built from scratch in PyTorch for the Kaggle competition
[**Contradictory, My Dear Watson**](https://www.kaggle.com/competitions/contradictory-my-dear-watson/overview),
multilingual Natural Language Inference across 15 languages.

**Award: 1st Place, College Competition** (Deep Learning final project, Fall 2026,
Faculty of Computers and Data Science, Alexandria University).

## Overview

Natural Language Inference asks whether a hypothesis is an **entailment**, a **neutral**
statement, or a **contradiction** with respect to a premise. The competition covers 15
languages, so the pipeline has to hold up on low-resource scripts as well as English.

The notebook implements and compares three architectures under identical experimental
conditions:

- **Simple RNN**: 2-layer orthogonal bidirectional `nn.RNN`
- **LSTM**: 2-layer orthogonal bidirectional `nn.LSTM` with forget-gate bias
- **Transformer**: hierarchical cosine QK-norm self-attention cross-encoder

All three are written from scratch in PyTorch. No pretrained classifier and no
fine-tuned language model is used as the model; pretrained vectors are used only as
frozen embedding input.

## Pipeline

**Preprocessing**

- Unicode NFC normalization, plus maximum-matching word segmentation for the unspaced
  scripts (Thai, Chinese) backed by the aligned fastText vocabularies.
- Three cross-lingual views per example, generated with `NLLB-200-distilled-1.3B`:
  native script, a canonical English view, and a third aligned view (French or Spanish).
- Frozen contextual word-span embeddings from `FacebookAI/xlm-roberta-large` and
  `microsoft/mdeberta-v3-base` (`requires_grad=False`, classification heads discarded,
  unloaded before training begins), fused with two 300-D static spaces: counter-fitted
  RCSLS fastText and ConceptNet Numberbatch 19.08.
- Per-token alignment and antonym-divergence cues, an engineered NLI feature branch, and
  a language embedding.

**Training**

- Single seed (42) for every model.
- `StratifiedGroupKFold` grouped by premise, so no premise appears in both train and
  validation of the same fold.
- Length-bucketed batches, AMP mixed precision, linear warmup + cosine decay, R-Drop
  consistency loss, EMA, and a top-2 checkpoint weight soup.

**Evaluation**

- Accuracy, macro precision, recall and F1, a three-view test-time augmentation
  ablation, learning curves, confusion matrices, and a per-language breakdown.
- A single-seed ensemble of the three architectures with weights chosen on validation.

**Submission**

- 5-fold premise-grouped cross-validation training all three architectures per fold,
  with a wall-clock guard so the whole notebook stays inside its 120-minute budget.
- Out-of-fold calibration of view and architecture weights, sibling-hypothesis
  transitivity features, higher-order decoding for premise groups with several
  hypotheses, and optional confident self-training.
- Writes `submission.csv` (5,195 test predictions, `id,prediction`), plus
  `submission_model_only.csv` for the pure neural ensemble.

## Dataset

The competition data is not included in this repository. Download it from the
[competition page](https://www.kaggle.com/competitions/contradictory-my-dear-watson/overview)
after accepting the rules:

- `train.csv`: 12,120 labelled pairs
- `test.csv`: 5,195 pairs to predict

The notebook also expects the aligned fastText vectors (`*.align.vec`) and the
pretrained embedding models to be available in the runtime; it discovers them
automatically under `/kaggle/input` or a local `embeddings/` directory.

## Repository contents

- `multilingual_nli_kaggle.ipynb`: the notebook, source cells only (outputs and
  execution counts stripped).

## Running it

1. Open the notebook in Kaggle Notebooks (GPU runtime recommended) or Colab.
2. Attach the competition dataset and the aligned fastText vectors.
3. Dependencies: `torch`, `transformers`, `numpy`, `pandas`, `scikit-learn`, `regex`,
   `matplotlib`, `seaborn`.
4. Review the paths in the setup cell and run the notebook in order.

The full 5-fold pipeline is compute heavy: the notebook budgets roughly 65–85 minutes
on a single GPU, and the NLLB translation pass in Part A is the slowest preprocessing
step. Validation metrics are printed by the notebook itself, so the numbers you get
depend on the runtime and the assets you attach.

## Result

The project won **1st Place in the college competition** for the Deep Learning course.
The notebook reports validation and cross-validation metrics; it does not claim a public
leaderboard score.

## References

Cited papers and pretrained resources are listed in the References section at the end of
the notebook.
