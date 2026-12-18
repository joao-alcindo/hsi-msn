"""
PCA-components ablation for HSI-MSN.

Fixes the winning backbone (proto32 / embed64 / depth12 / nH16 / mr75 / vanilla-gated)
and sweeps the number of PCA components used as input:

    16 / 32 / 64 / 128 / 430(raw all bands)

using the datasets in data/hsi_airborne/pca_<N>/ and the configs in
msn/configs/pca/config_pca<N>.yaml. Each cell runs train -> extract -> regress
(skipping completed steps) and reports R2_mean + HYPERVIEW score.

train.py's run_name does not encode the spectral dimension, so every config would
collide at the same msn/output/<run_name>. This runner disambiguates by renaming
the freshly-trained folder to `<run_name>_C<N>` before extracting, keeping the PCA
runs isolated from the greedy ablation.

Usage:
    python scripts/pca_ablation.py            # full sweep
    python scripts/pca_ablation.py --dry-run  # print plan only
"""

import os
import sys
import yaml
import shutil
import argparse
import subprocess
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_CSV = os.path.join(ROOT, 'comparison', 'pca_ablation_results.csv')
SUMMARY_MD = os.path.join(ROOT, 'comparison', 'pca_ablation_results.md')
# Train into a staging dir so we never overwrite msn/output/<BASE_RUN>
# (which collides with the greedy winner of the same name).
STAGING = os.path.join(ROOT, 'msn', 'output', '_pca_staging')

# component count -> config file
COMPONENTS = [16, 32, 64, 128, 430]
CONFIG = lambda n: os.path.join('msn', 'configs', 'pca', f'config_pca{n}.yaml')

# base run_name produced by train.py for the fixed backbone (identical for all N).
# The 32-component point IS the main model (pca_0), so it reuses BASE_RUN directly
# rather than training a duplicate; every other N trains a `_C<N>` model.
BASE_RUN = "proto32_embed64_encoder_vanilla_mr_75_depth12_nH16"
run_tag = lambda n: BASE_RUN if n == 32 else f"{BASE_RUN}_C{n}"


def read_scores(name):
    """(R2_mean, HYPERVIEW) averaged across elements, or (None, None)."""
    path = os.path.join(ROOT, 'downstream', name, 'xgboost_results.csv')
    if not os.path.exists(path):
        return None, None
    df = pd.read_csv(path)
    r2 = float(df['R2_mean'].mean())
    hv = float(df['HV_score'].mean()) if 'HV_score' in df.columns else None
    return r2, hv


def _sh(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def ensure_run(n, dry_run=False):
    name = run_tag(n)
    tagged = os.path.join(ROOT, 'msn', 'output', name)
    ckpt = os.path.join(tagged, 'min_loss_checkpoint.pth')
    emb = os.path.join(ROOT, 'embeddings', name, 'embeddings.npy')
    reg = os.path.join(ROOT, 'downstream', name, 'xgboost_results.csv')

    if dry_run:
        todo = [s for s, p in (('train', ckpt), ('extract', emb), ('regress', reg))
                if not os.path.exists(p)]
        print(f"  C={n:<4} {name:<55} todo: {todo or ['(complete)']}")
        return name

    # train into a staging output_dir, then move the result to the tagged folder.
    # This guarantees we never write to msn/output/<BASE_RUN> (the greedy winner).
    if not os.path.exists(ckpt):
        cfg = yaml.safe_load(open(os.path.join(ROOT, CONFIG(n))))
        cfg['output_dir'] = os.path.relpath(STAGING, ROOT)
        tmp_cfg = os.path.join(ROOT, 'msn', 'configs', 'pca', f'_tmp_pca{n}.yaml')
        yaml.safe_dump(cfg, open(tmp_cfg, 'w'), sort_keys=False)

        _sh([sys.executable, 'msn/train.py', '--config',
             os.path.relpath(tmp_cfg, ROOT)])

        staged = os.path.join(STAGING, BASE_RUN)   # train.py appends run_name
        if os.path.exists(tagged):
            shutil.rmtree(tagged)
        shutil.move(staged, tagged)
        os.remove(tmp_cfg)
        print(f"  staged output -> {name}")
    else:
        print(f"  [skip train]   {name} (checkpoint exists)")

    if not os.path.exists(emb):
        _sh([sys.executable, 'scripts/extract_embeddings.py', '--model', name])
    else:
        print(f"  [skip extract] {name}")

    if not os.path.exists(reg):
        _sh([sys.executable, 'scripts/regression.py', '--model', name])
    else:
        print(f"  [skip regress] {name}")

    return name


def write_summary(records):
    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
    df.to_csv(SUMMARY_CSV, index=False)

    best = df['R2_mean'].max()
    lines = ["# PCA-components ablation\n",
             "Backbone fixed: proto32 / embed64 / depth12 / nH16 / mr75 / vanilla-gated.",
             "Metric: R2_mean (↑) and HYPERVIEW score (↓, mean of 6 elements).",
             "16/32/64/128 = nested whitened PCA; 430 = raw all bands.\n",
             "| components | run | R2_mean | HYPERVIEW (↓) |",
             "|---|---|---|---|"]
    for _, r in df.iterrows():
        star = " ★" if r['R2_mean'] == best else ""
        r2 = f"{r['R2_mean']:.4f}" if pd.notna(r['R2_mean']) else "—"
        hv = f"{r['HYPERVIEW_score']:.4f}" if pd.notna(r['HYPERVIEW_score']) else "—"
        lines.append(f"| {r['components']} | `{r['run']}` | {r2}{star} | {hv} |")
    open(SUMMARY_MD, 'w').write("\n".join(lines) + "\n")
    print(f"\n✓ Summary: {SUMMARY_CSV}\n           {SUMMARY_MD}")


def main():
    ap = argparse.ArgumentParser(description='PCA components ablation')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    print(f"\n{'='*70}\nPCA ABLATION  sweep components {COMPONENTS}\n"
          f"backbone: {BASE_RUN}\n{'='*70}")

    records = []
    for n in COMPONENTS:
        name = ensure_run(n, dry_run=args.dry_run)
        r2, hv = (None, None) if args.dry_run else read_scores(name)
        records.append(dict(components=n, run=name, R2_mean=r2, HYPERVIEW_score=hv))
        if r2 is not None:
            print(f"  -> C={n}: R2_mean={r2:.4f}  HV={hv:.4f}")

    if not args.dry_run:
        try:
            _sh([sys.executable, 'scripts/compare_models.py'])
        except subprocess.CalledProcessError:
            print("⚠️  compare_models.py failed (non-fatal)")
        write_summary(records)
        best = max((r for r in records if r['R2_mean'] is not None),
                   key=lambda r: r['R2_mean'])
        print(f"\n★ BEST: {best['components']} components  "
              f"(R2_mean={best['R2_mean']:.4f}, HYPERVIEW={best['HYPERVIEW_score']:.4f})")


if __name__ == '__main__':
    main()
