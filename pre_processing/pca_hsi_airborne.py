"""
Generate PCA-reduced HSI-airborne data for the PCA-components ablation, using
INDEPENDENT (direct) fits per component count -- exactly matching the recipe
that produced pca_0 (notebooks/processing_hyperview2_v2.ipynb).

For each N, a separate whitened IncrementalPCA(n_components=N) is fit
incrementally (one partial_fit per image over its 400 pixels) and used to
transform every image to (20, 20, N), saved as float64. This is the SAME
procedure as pca_0 (which is the N=32 case), so the ablation's 32-component
point coincides with the main model, keeping the paper internally consistent.

Recipe (identical to pca_0):
  NaN -> 0 ; moveaxis (430,20,20) -> (20,20,430) ; reshape (400,430) ;
  IncrementalPCA(N, whiten=True) fit incrementally ; transform ; reshape.

The 32 case is skipped (reuse data/hsi_airborne/pca_0). The "all bands" case
(430) is the raw spectral stack and is generated separately / left as-is.

Usage:
    python pre_processing/pca_hsi_airborne.py
"""

import os
import numpy as np
from sklearn.decomposition import IncrementalPCA
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_NPY = os.path.join(ROOT, 'data', 'hsi_airborne', 'data.npy')
OUT_BASE = os.path.join(ROOT, 'data', 'hsi_airborne')

DIMS = (430, 20, 20)                 # (bands, H, W)
COMPONENTS = [16, 64, 128]           # direct IncrementalPCA(N); 32 == pca_0 (reused)
WHITEN = True


def pixels(image):
    """Raw image (430,20,20) -> (400, 430) pixel matrix, NaN->0, (H,W,C) order."""
    x = np.nan_to_num(image, nan=0.0)
    x = np.moveaxis(x, 0, -1)          # (20,20,430)
    return x.reshape(-1, DIMS[0])      # (400, 430)


def generate(n, data):
    out_dir = os.path.join(OUT_BASE, f'pca_{n}')
    os.makedirs(out_dir, exist_ok=True)

    ipca = IncrementalPCA(n_components=n, whiten=WHITEN)
    for i in tqdm(range(len(data)), desc=f"pca_{n}: fit"):
        ipca.partial_fit(pixels(data[i]))
    cev = float(ipca.explained_variance_ratio_.sum())

    for i in tqdm(range(len(data)), desc=f"pca_{n}: transform+save"):
        proj = ipca.transform(pixels(data[i]))          # (400, n)
        out = proj.reshape(20, 20, n).astype(np.float64)  # match pca_0 dtype
        np.save(os.path.join(out_dir, f"pca_{i + 1:05d}_DATA.npy"), out)
    print(f"  pca_{n}: cumulative explained variance = {cev:.4f}  ({len(data)} files)")


def main():
    data = np.load(DATA_NPY, mmap_mode='r')
    print(f"Loaded {DATA_NPY}  shape={data.shape}")
    for n in COMPONENTS:
        generate(n, data)
    print("\nDone. Direct-fit PCA sets: " +
          ", ".join(f"pca_{n}" for n in COMPONENTS) +
          "  (32 = pca_0, 430 = raw)")


if __name__ == '__main__':
    main()
