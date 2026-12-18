"""
Greedy / coordinate-descent ablation driver for HSI-MSN.

Strategy: start from a strong baseline and sweep ONE hyperparameter at a time.
After each stage, freeze the value with the best R2_mean (averaged across all
target elements) and move on to the next axis. Fills every cell of each sweep.

Stage order:
    1. num_prototipos  [10, 15, 20, 32]
    2. embed_dim       [32, 64, 128, 256]
    3. depth           [8, 12]
    4. num_heads       [4, 8, 16]
    5. mask_ratio      [0.25, 0.50, 0.75]

Frozen baseline (non-swept axes): embed_dim=64, depth=12, num_heads=16,
mask_ratio=0.75, encoder_type=vanilla, pooling_type=gated.

Each cell runs: train -> extract_embeddings -> regression. Steps are skipped if
their output already exists, so the driver is resumable. Winner selection reads
downstream/<run>/xgboost_results.csv and averages the R2_mean column.

Usage:
    python scripts/ablation.py                 # run the full greedy path
    python scripts/ablation.py --stage 1       # run a single stage (1-5)
    python scripts/ablation.py --dry-run       # print the plan, run nothing
"""

import os
import sys
import yaml
import json
import argparse
import subprocess
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_CONFIG = os.path.join(ROOT, 'msn', 'configs', 'vanilla', 'config_p15_d64.yaml')
TMP_CONFIG = os.path.join(ROOT, 'msn', 'configs', '_ablation_tmp.yaml')
SUMMARY_CSV = os.path.join(ROOT, 'comparison', 'ablation_results.csv')
SUMMARY_MD = os.path.join(ROOT, 'comparison', 'ablation_results.md')

# Frozen non-swept baseline. Swept axes overwrite their key per cell; the
# stage winner is written back here so later stages inherit it.
BASELINE = dict(
    num_prototipos=15,
    embed_dim=64,
    depth=12,
    num_heads=16,
    mask_ratio=0.75,
    encoder_type='vanilla',
    pooling_type='gated',
)

STAGES = [
    ('num_prototipos', [10, 15, 20, 32]),
    ('embed_dim', [32, 64, 128, 256]),
    ('depth', [8, 12]),
    ('num_heads', [4, 8, 16]),
    ('mask_ratio', [0.25, 0.50, 0.75]),
]


def run_name(cfg):
    """Replicate the run-name convention used by msn/train.py."""
    return (f"proto{cfg['num_prototipos']}_embed{cfg['embed_dim']}"
            f"_encoder_{cfg['encoder_type']}"
            f"_mr_{round(int(cfg['mask_ratio'] * 100))}"
            f"_depth{cfg['depth']}_nH{cfg['num_heads']}")


def read_scores(name):
    """Return (R2_mean, HYPERVIEW_score) averaged across elements, or (None, None)."""
    path = os.path.join(ROOT, 'downstream', name, 'xgboost_results.csv')
    if not os.path.exists(path):
        return None, None
    df = pd.read_csv(path)
    r2 = float(df['R2_mean'].mean())
    hv = float(df['HV_score'].mean()) if 'HV_score' in df.columns else None
    return r2, hv


def r2_mean(name):
    """Average R2_mean across all target elements for a finished run."""
    return read_scores(name)[0]


def _sh(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def ensure_run(overrides, dry_run=False):
    """Train+extract+regress a single cell (skipping completed steps)."""
    with open(BASE_CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg.update(BASELINE)
    cfg.update(overrides)
    name = run_name(cfg)

    ckpt = os.path.join(ROOT, 'msn', 'output', name, 'min_loss_checkpoint.pth')
    emb = os.path.join(ROOT, 'embeddings', name, 'embeddings.npy')
    reg = os.path.join(ROOT, 'downstream', name, 'xgboost_results.csv')

    if dry_run:
        todo = [s for s, p in (('train', ckpt), ('extract', emb), ('regress', reg))
                if not os.path.exists(p)]
        print(f"  {name:<60} todo: {todo or ['(complete)']}")
        return name

    if not os.path.exists(ckpt):
        with open(TMP_CONFIG, 'w') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        _sh([sys.executable, 'msn/train.py', '--config',
             os.path.relpath(TMP_CONFIG, ROOT)])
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
    """Write the ablation table as CSV + markdown for the paper."""
    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
    df.to_csv(SUMMARY_CSV, index=False)

    lines = ["# Ablation results (greedy coordinate descent)\n",
             "Metric: R2_mean averaged across elements (B, Cu, Zn, Fe, S, Mn).",
             "Winner of each stage (★) is frozen for subsequent stages.\n"]
    for stage, _ in STAGES:
        sub = df[df['stage'] == stage]
        if sub.empty:
            continue
        best = sub['R2_mean'].max()
        lines.append(f"\n## {stage}\n")
        lines.append("| value | run | R2_mean | HYPERVIEW (↓) |")
        lines.append("|---|---|---|---|")
        for _, r in sub.iterrows():
            star = " ★" if r['R2_mean'] == best else ""
            val = r['R2_mean']
            val = f"{val:.4f}" if pd.notna(val) else "—"
            hv = r.get('HYPERVIEW_score')
            hv = f"{hv:.4f}" if pd.notna(hv) else "—"
            lines.append(f"| {r['value']} | `{r['run']}` | {val}{star} | {hv} |")
    with open(SUMMARY_MD, 'w') as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n✓ Summary written: {SUMMARY_CSV}\n                   {SUMMARY_MD}")


def main():
    ap = argparse.ArgumentParser(description='Greedy ablation driver')
    ap.add_argument('--stage', type=int, help='Run only this stage (1-%d)' % len(STAGES))
    ap.add_argument('--dry-run', action='store_true', help='Print plan, run nothing')
    args = ap.parse_args()

    frozen = dict(BASELINE)
    records = []
    stages = [STAGES[args.stage - 1]] if args.stage else STAGES

    for param, values in stages:
        print(f"\n{'='*70}\nSTAGE: {param}   sweep {values}\n"
              f"frozen: {{k:v for non-swept}} = "
              f"{ {k: frozen[k] for k in BASELINE if k != param} }\n{'='*70}")
        scores = {}
        for v in values:
            name = ensure_run({**{k: frozen[k] for k in BASELINE}, param: v},
                              dry_run=args.dry_run)
            r2, hv = (None, None) if args.dry_run else read_scores(name)
            scores[v] = (name, r2)
            records.append(dict(stage=param, value=v, run=name,
                                R2_mean=r2, HYPERVIEW_score=hv))
            if r2 is not None:
                hv_str = f"  HV={hv:.4f}" if hv is not None else ""
                print(f"  -> {param}={v}: R2_mean={r2:.4f}{hv_str}")

        if not args.dry_run:
            best_v = max(values, key=lambda v: (scores[v][1] is not None, scores[v][1]))
            frozen[param] = best_v
            print(f"\n★ STAGE WINNER  {param} = {best_v} "
                  f"(R2_mean={scores[best_v][1]:.4f})")

    if not args.dry_run:
        try:
            _sh([sys.executable, 'scripts/compare_models.py'])
        except subprocess.CalledProcessError:
            print("⚠️  compare_models.py failed (non-fatal)")
        write_summary(records)
        print("\nFinal frozen configuration:")
        print(json.dumps(frozen, indent=2))


if __name__ == '__main__':
    main()
