# hsi-msn

Self-supervised representation learning for **hyperspectral images (HSI)** with **Masked Siamese Networks (MSN)** on a Vision Transformer. The learned embeddings are used to predict soil nutrient concentrations (**B, Cu, Zn, Fe, S, Mn**) on the airborne HSI subset of the **HYPERVIEW** challenge.

## Method

1. **Preprocessing:** each airborne patch (430 bands × 20 × 20 px) is reduced to 32 whitened PCA components.
2. **Pre-training (MSN):** a ViT encoder (embed dim 64, depth 12, 16 heads, 3-D patches 5×5×32) learns, without labels, to match masked anchor views (75% of patches masked) to an EMA target view through soft assignments to 32 learnable prototypes (Sinkhorn-regularized). The augmentations are random/focal crops, flips/rotations and spectral jitter.
3. **Downstream:** frozen embeddings (gated pooling) feed one XGBoost regressor per element, evaluated with 5-fold CV (R², MAE, RMSE and the HYPERVIEW score).

## Results

| Method | B | Cu | Zn | Fe | S | Mn | **Mean R²** |
|---|---|---|---|---|---|---|---|
| MSN embeddings + XGBoost | 0.679 | 0.453 | 0.621 | 0.615 | 0.429 | 0.570 | **0.561** |
| Handcrafted features + XGBoost (SOTA) | 0.693 | 0.446 | 0.628 | 0.596 | 0.407 | 0.545 | 0.553 |

The best model is `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16` (HYPERVIEW score 0.438, lower is better). Ablations over prototypes, embedding size, depth, heads, mask ratio and the number of PCA components are in [`comparison/ablation_results.md`](comparison/ablation_results.md) and [`comparison/pca_ablation_results.md`](comparison/pca_ablation_results.md).

## Repository layout

```
msn/
  src/            MSN model, ViT encoders (vanilla / hsi / spec), loss, dataset & augmentations
  configs/        YAML experiment configs (vanilla/, pca/, others/)
  train.py        pre-training entry point
  logs/           training logs
pre_processing/   PCA reduction of the HSI data
scripts/          pipeline: embeddings -> visualization -> regression -> comparison, ablations
comparison/       consolidated metrics and figures across models
notebooks/        exploratory analyses and dataset processing
paper/            paper draft (LaTeX) and figures
data/             ground-truth CSVs (the HSI cube is not versioned)
starter_pack.py   HYPERVIEW data-loading example
```

Generated outputs (`msn/output/`, `embeddings/`, `downstream/`, `best_model_backup/`) and the data are git-ignored.

## Setup

```bash
pyenv virtualenv 3.10.13 hsi-msn && pyenv local hsi-msn   # or any Python 3.10 venv
pip install -r requirements.txt                            # PyTorch 2.8 + CUDA 12.8
```

Put the airborne cube at `data/hsi_airborne/data.npy`, then generate the PCA inputs (`data/hsi_airborne/pca_*`) with `pre_processing/` or the processing notebooks. `starter_pack.py` reads the raw dataset from `../hyperview2`, or from the path in `HYPERVIEW2_DIR`.

## Usage

```bash
# 1. Pre-train MSN (checkpoints are saved to msn/output/<model_name>/)
python msn/train.py --config msn/configs/vanilla/config_p15_d64.yaml

# 2. Evaluate: one model (--model <model_name>) or all models (--all)
python scripts/extract_embeddings.py --model <model_name>   # -> embeddings/
python scripts/visualize.py          --model <model_name>   # t-SNE / UMAP / histograms
python scripts/regression.py         --model <model_name>   # XGBoost 5-fold CV -> downstream/

# 3. Compare all evaluated models -> comparison/
python scripts/compare_models.py

# Ablations
python scripts/ablation.py        # greedy search over MSN hyperparameters
python scripts/pca_ablation.py    # number of PCA components
```

The full pipeline is described in [`scripts/README.md`](scripts/README.md).

## License

MIT, see [LICENSE](LICENSE).
