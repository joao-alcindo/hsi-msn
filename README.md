# hsi-msn

Self-supervised learning on hyperspectral images (HSI) with **Masked Siamese Networks (MSN)** and Vision Transformers, evaluated by regressing soil properties (B, Cu, Fe, Mn, S, Zn) from the learned embeddings with XGBoost (HYPERVIEW dataset).

## Repository layout

```
hsi-msn/
├── msn/                  # Model and pre-training
│   ├── src/              # MSN, ViT variants (vanilla, hsi, spec), loss, dataset
│   ├── configs/          # YAML configs (vanilla/, pca/, others/)
│   ├── logs/             # Training logs
│   ├── train.py          # Pre-training entry point
│   └── output/           # Checkpoints (not versioned)
├── scripts/              # Pipeline: embeddings -> visualization -> regression -> comparison
├── pre_processing/       # HSI preprocessing and PCA
├── notebooks/            # Exploratory analyses
├── comparison/           # Consolidated results (CSV/figures) across models
├── paper/                # Paper text and figures
├── imgs/                 # Miscellaneous figures
├── data/                 # Ground-truth CSVs (the hsi_airborne/ data is not versioned)
└── starter_pack.py       # Example of loading the HYPERVIEW dataset
```

`embeddings/`, `downstream/`, `msn/output/` and `best_model_backup/` are generated locally and are not versioned (see `.gitignore`).

## Environment

Python 3.10.13 (pyenv virtualenv `hsi-msn`, set in `.python-version`):

```bash
pyenv virtualenv 3.10.13 hsi-msn   # if it does not exist yet
pyenv local hsi-msn
pip install -r requirements.txt
```

## Data

Place the preprocessed HSI cube in `data/hsi_airborne/data.npy` (~1.3 GB). The raw HYPERVIEW dataset is expected in `../hyperview2`, or in the path given by the `HYPERVIEW2_DIR` variable (used by `starter_pack.py`).

## Usage

```bash
# 1. MSN pre-training
python msn/train.py --config msn/configs/vanilla/config_p15_d64.yaml

# 2. Extract embeddings, visualize and run the regression
python scripts/extract_embeddings.py --model <model_name>
python scripts/visualize.py --model <model_name>
python scripts/regression.py --model <model_name>

# 3. Compare models
python scripts/compare_models.py
```

See [`scripts/README.md`](scripts/README.md) for the full pipeline details and `scripts/ablation.py` / `scripts/pca_ablation.py` for the ablations.

## License

MIT, see [LICENSE](LICENSE).
