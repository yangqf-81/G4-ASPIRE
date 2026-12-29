# Task-Adaptive AI-Guided Library Customization Enables Targeted G-Quadruplex Ligand Discovery

G4-ASPIRE provides molecular graphs, similarity-network representations and five-member ensembles for pan-G4, KRAS G4 and RNA G4 prediction.

## Repository structure

- `datasets/` contains fixed labeled splits. In `cv_splits.csv`, each role column identifies training (fit), validation (select) and held-out (oof) rows for one fold.
- `models/` and `configs/` contain weights, encoders, ordered references, file hashes, model settings and decision thresholds.
- `scripts/` contains training, prediction and evaluation tools.
- `libraries/` and `screening/` share project compound identifiers. Each screening row represents one group membership. Blank cells indicate unavailable measurements or inapplicable stages.
- `analysis/` contains fixed performance summaries, out-of-fold scores, novelty references and hit scores.
- `analysis/molecular_docking/` contains the predicted binding pose shown in Fig. 5b.

## Installation

```bash
conda env create -f environment.yml
conda activate g4-aspire
```

Use Python 3.11 and the pinned RDKit build for model inference. For the separate structural novelty calculation, create a second environment.

```bash
conda create -n g4-novelty python=3.11 pip -y
conda run -n g4-novelty python -m pip install numpy==1.26.4 pandas==2.2.3 rdkit==2025.3.6
```

## Model training

```bash
python scripts/train.py pan_g4 --kind joint --member 1
python scripts/train.py kras_g4 --member 1
python scripts/train.py rna_g4 --member 1
python scripts/train.py pan_g4 --kind graph --fold 1
```

Use members 1 through 5 for each ensemble. For cross-validation use member 1, folds 1 through 10 and each of graph, n2v and joint. Fine-tuning starts from the corresponding distributed pan-G4 member. Training writes to a new directory under `runs/` and leaves the distributed models unchanged. Use `--smoke` for a short run or `--device cuda` on a compatible installation. To rebuild network embeddings, set the environment variable `PYTHONHASHSEED` to zero before starting Python and add `--rebuild`. Network models use 1,024-bit fingerprints.

## Prediction

```bash
python scripts/evaluate.py kras_g4 --smiles CCO
python scripts/evaluate.py rna_g4 --csv libraries/rna_virtual_library.csv --output scores.csv
```

Supply a CSV with a `smiles` column and an unused output path. Scores are means of member probabilities. A positive call requires a score at or above the task threshold. The RNA graph control provides scores only.

## Evaluation

```bash
python scripts/evaluate.py pan_g4_gnn
python scripts/evaluate.py pan_g4_n2v
python scripts/evaluate.py pan_g4_joint
python scripts/evaluate.py kras_g4_pretrained
python scripts/evaluate.py kras_g4
python scripts/evaluate.py rna_g4_pretrained
python scripts/evaluate.py rna_g4
conda run -n g4-novelty python scripts/analyze_hits.py
```


