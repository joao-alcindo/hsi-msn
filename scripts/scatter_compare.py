"""
Combined true-vs-predicted scatter figure: MSN (ours) vs Eagle-Eyes (SOTA).

Recomputes pooled out-of-fold predictions for both methods with the SAME
5-fold CV (seed 42) and the SAME XGBoost config used everywhere else, so the
per-panel R2 matches Table 1. The SOTA feature pipeline is ported verbatim from
notebooks/experiment_hpw2.ipynb (spectral curve + SVD + wavelet + FFT + grads).

Outputs:
    comparison/scatter_msn_vs_sota.pdf / .png
    comparison/predictions_msn_sota.npz   (reusable y_true/y_pred per method)
    comparison/predictions_msn_sota.csv   (tidy long table: method,element,y_true,y_pred)
    comparison/scatter_r2_summary.csv     (per-panel R2 + per-method mean)
"""

import os
import numpy as np
import pandas as pd
import pywt
import xgboost as xgb
from sklearn import preprocessing
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELEMS = ["B", "Cu", "Zn", "Fe", "S", "Mn"]
# Per-element palette, identical to the stripplot in scripts/clusters_metrics.ipynb
# (cell 5, `cores_elementos`), so figures stay visually consistent across the paper.
ELEM_COLORS = {
    "B":  "#FF00FF",   # Magenta
    "Cu": "#FFD700",   # Dourado/Amarelo
    "Zn": "#00CED1",   # Ciano
    "Fe": "#FF8C00",   # Laranja
    "S":  "#ADFF2F",   # Verde-limão
    "Mn": "#9370DB",   # Roxo médio
}
SEED, NF = 42, 5
DIMS = (430, 20, 20)
MSN_DIR = os.path.join(ROOT, 'embeddings', 'proto32_embed64_encoder_vanilla_mr_75_depth12_nH16')


def cv_oof(X, targets):
    """Pooled out-of-fold predictions per element, identical to regression.py."""
    kf = KFold(n_splits=NF, shuffle=True, random_state=SEED)
    out = {}
    for e in ELEMS:
        y = targets[e].values
        yt = np.empty_like(y, dtype=float)
        yp = np.empty_like(y, dtype=float)
        for k, (tr, va) in enumerate(kf.split(X)):
            m = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=200,
                                 learning_rate=0.05, max_depth=5,
                                 early_stopping_rounds=50, n_jobs=-1,
                                 random_state=SEED + k)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
            yp[va], yt[va] = m.predict(X[va]), y[va]
        out[e] = (yt, yp)
    return out


# ---- SOTA (Eagle-Eyes) feature pipeline, ported from experiment_hpw2.ipynb ----
def sota_features(data):
    w1, w2 = pywt.Wavelet("sym3"), pywt.Wavelet("dmey")
    feats = []
    for idx in range(len(data)):
        image = np.asarray(data[idx])
        image_zero = np.nan_to_num(image, nan=0.0)
        s = np.linalg.svd(image_zero, full_matrices=False, compute_uv=False)
        s0, s1, s2, s3, s4 = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4]
        dXds1 = s0 / (s1 + np.finfo(float).eps)
        arr = np.nanmean(image, axis=(1, 2))
        cAw2 = np.concatenate(pywt.wavedec(arr, w2, mode="constant", level=4), axis=-1)
        cAw1 = np.concatenate(pywt.wavedec(arr, w1, mode="constant", level=4), axis=-1)
        dXdl = np.gradient(arr, axis=0)
        d2 = np.gradient(dXdl, axis=0)
        d3 = np.gradient(d2, axis=0)
        fa = np.fft.fft(arr); fs = np.fft.fft(s0)
        feats.append(np.concatenate([
            arr, dXdl, d2, d3, dXds1, s0, s1, s2, s3, s4,
            np.real(fa), np.imag(fa), np.real(fs), np.imag(fs), cAw1, cAw2], axis=-1))
    X = np.nan_to_num(np.array(feats), nan=0.0, posinf=0.0, neginf=0.0)
    # RobustScaler per 430-band group + remainder (matches notebook cell 7)
    Xn = X.copy()
    ng = Xn.shape[1] // DIMS[0]
    for i in range(ng):
        sl = slice(DIMS[0] * i, DIMS[0] * (i + 1))
        Xn[:, sl] = preprocessing.RobustScaler().fit_transform(Xn[:, sl])
    if Xn.shape[1] % DIMS[0]:
        sl = slice(ng * DIMS[0], None)
        Xn[:, sl] = preprocessing.RobustScaler().fit_transform(Xn[:, sl])
    return Xn


def main():
    targets = pd.read_csv(os.path.join(ROOT, 'data', 'train_gt.csv'))

    print("MSN: loading embeddings + running CV...")
    msn_X = np.load(os.path.join(MSN_DIR, 'embeddings.npy'))
    msn = cv_oof(msn_X, targets)

    print("SOTA: recomputing hand-crafted features (SVD/wavelet/FFT)...")
    data = np.load(os.path.join(ROOT, 'data', 'hsi_airborne', 'data.npy'), mmap_mode='r')
    sota_X = sota_features(data)
    print(f"  SOTA feature matrix: {sota_X.shape}")
    sota = cv_oof(sota_X, targets)

    # sanity: mean R2 should match Table 1 (MSN 0.5608, SOTA 0.5522)
    for tag, d in [("MSN", msn), ("SOTA", sota)]:
        r2s = [r2_score(*d[e]) for e in ELEMS]
        print(f"  {tag} mean R2 = {np.mean(r2s):.4f}")

    np.savez(os.path.join(ROOT, 'comparison', 'predictions_msn_sota.npz'),
             **{f"MSN_{e}_true": msn[e][0] for e in ELEMS},
             **{f"MSN_{e}_pred": msn[e][1] for e in ELEMS},
             **{f"SOTA_{e}_true": sota[e][0] for e in ELEMS},
             **{f"SOTA_{e}_pred": sota[e][1] for e in ELEMS})

    # ---- reusable tables so the figure can be rebuilt without re-running CV ----
    methods = [("MSN", msn), ("SOTA", sota)]
    tidy = pd.concat(
        pd.DataFrame({"method": tag, "element": e, "y_true": d[e][0], "y_pred": d[e][1]})
        for tag, d in methods for e in ELEMS
    )
    tidy_path = os.path.join(ROOT, 'comparison', 'predictions_msn_sota.csv')
    tidy.to_csv(tidy_path, index=False)
    print("saved", tidy_path)

    summary = pd.DataFrame(
        [{"method": tag, "element": e, "R2": r2_score(*d[e])} for tag, d in methods for e in ELEMS]
        + [{"method": tag, "element": "mean", "R2": float(np.mean([r2_score(*d[e]) for e in ELEMS]))}
           for tag, d in methods]
    )
    summary_path = os.path.join(ROOT, 'comparison', 'scatter_r2_summary.csv')
    summary.to_csv(summary_path, index=False)
    print("saved", summary_path)

    # ---- 6x2 grid (vertical): rows = elements, col 0 = MSN (ours), col 1 = Eagle-Eyes ----
    cols = [("MSN (ours)", msn), ("Eagle-Eyes (SOTA)", sota)]
    fig, axes = plt.subplots(6, 2, figsize=(8, 22))
    for r, e in enumerate(ELEMS):
        for c, (label, preds) in enumerate(cols):
            ax = axes[r, c]
            yt, yp = preds[e]
            ax.scatter(yt, yp, s=10, alpha=0.4, color=ELEM_COLORS[e], edgecolors='none')
            lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
            ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.text(0.05, 0.92, f"$R^2$={r2_score(yt, yp):.3f}",
                    transform=ax.transAxes, va='top', fontsize=11, weight='bold')
            if r == 0:
                ax.set_title(label, fontsize=14, weight='bold')
            if r == len(ELEMS) - 1:
                ax.set_xlabel("True")
            if c == 0:
                ax.set_ylabel(f"{e}\nPredicted", fontsize=12)
            ax.grid(True, alpha=0.25)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        p = os.path.join(ROOT, 'comparison', f'scatter_msn_vs_sota.{ext}')
        fig.savefig(p, dpi=150, bbox_inches='tight')
        print("saved", p)


if __name__ == '__main__':
    main()
