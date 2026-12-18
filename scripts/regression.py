"""
Script to train regression models on embeddings.

Usage:
    python scripts/regression.py --model proto11_embed32_encoder_hsi
    python scripts/regression.py --all
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import KFold


def load_embeddings_and_targets(model_name, embeddings_base='./embeddings', use_prototype_onehot=False):
    """Load embeddings and targets, optionally appending prototype one-hot features."""
    model_dir = os.path.join(embeddings_base, model_name)

    if not os.path.exists(model_dir):
        print(f"❌ Embeddings não encontrados: {model_name}")
        return None

    embeddings = np.load(os.path.join(model_dir, 'embeddings.npy'))
    targets_path = os.path.join(model_dir, 'targets.csv')

    if not os.path.exists(targets_path):
        print(f"❌ Targets não encontrados: {targets_path}")
        return None

    targets = pd.read_csv(targets_path)

    if use_prototype_onehot:
        scores_path = os.path.join(model_dir, 'scores.npy')
        if os.path.exists(scores_path):
            scores = np.load(scores_path)          # (N, num_prototypes)
            num_prototypes = scores.shape[1]
            proto_assignments = np.argmax(scores, axis=1)  # (N,)
            onehot = np.zeros((len(proto_assignments), num_prototypes), dtype=np.float32)
            onehot[np.arange(len(proto_assignments)), proto_assignments] = 1.0
            embeddings = np.concatenate([embeddings, onehot], axis=1)
            print(f"  [prototype one-hot] {num_prototypes} dims appended → embeddings shape: {embeddings.shape}")
        else:
            print(f"  ⚠️  scores.npy not found, skipping prototype one-hot")

    return embeddings, targets


def train_and_evaluate_xgboost(embeddings, targets, elementos=['B', 'Cu', 'Zn', 'Fe', 'S', 'Mn'],
                               n_folds=5, random_seed=42):
    """
    Train XGBoost for each element using K-Fold cross-validation.
    
    Args:
        embeddings: numpy array with embeddings
        targets: DataFrame with targets
        elementos: list of elements to predict
        n_folds: number of folds for cross-validation
        random_seed: random seed for reproducibility
    
    Returns:
        results_df: DataFrame with metrics (mean ± std across folds)
        predictions_dict: Dictionary with predictions for each element (all folds)
    """
    results = []
    predictions_dict = {}
    
    # Setup K-Fold
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    
    for elemento in elementos:
        if elemento not in targets.columns:
            print(f"⚠️  Elemento {elemento} não encontrado!")
            continue
        
        print(f"  Treinando {elemento} (5-fold CV)...", end=' ')
        
        # Store metrics for each fold
        fold_r2_scores = []
        fold_mae_scores = []
        fold_rmse_scores = []
        
        # Store all predictions
        all_y_true = []
        all_y_pred = []
        all_y_base = []          # trivial baseline = train-fold mean (HYPERVIEW)
        fold_hv_ratios = []      # per-fold MSE_model / MSE_baseline

        y_full = targets[elemento].values
        
        # K-Fold Cross-Validation
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(embeddings)):
            E_train = embeddings[train_idx]
            E_val = embeddings[val_idx]
            
            y_train = y_full[train_idx]
            y_val = y_full[val_idx]
            
            # XGBoost model
            model = xgb.XGBRegressor(
                objective='reg:squarederror',
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                early_stopping_rounds=50,
                n_jobs=-1,
                random_state=random_seed + fold_idx
            )
            
            model.fit(
                E_train, y_train,
                eval_set=[(E_val, y_val)],
                verbose=False
            )
            
            preds = model.predict(E_val)

            # Trivial HYPERVIEW baseline: predict the train-fold mean
            base_pred = np.full_like(y_val, np.mean(y_train), dtype=float)

            # Calculate metrics for this fold
            r2 = r2_score(y_val, preds)
            mae = mean_absolute_error(y_val, preds)
            rmse = np.sqrt(mean_squared_error(y_val, preds))

            fold_r2_scores.append(r2)
            fold_mae_scores.append(mae)
            fold_rmse_scores.append(rmse)

            # Per-fold HYPERVIEW ratio (for a variability estimate)
            mse_model_fold = mean_squared_error(y_val, preds)
            mse_base_fold = mean_squared_error(y_val, base_pred)
            fold_hv_ratios.append(mse_model_fold / mse_base_fold)

            # Store predictions
            all_y_true.extend(y_val)
            all_y_pred.extend(preds)
            all_y_base.extend(base_pred)
        
        # Calculate mean and std across folds
        r2_mean = np.mean(fold_r2_scores)
        r2_std = np.std(fold_r2_scores)
        mae_mean = np.mean(fold_mae_scores)
        mae_std = np.std(fold_mae_scores)
        rmse_mean = np.mean(fold_rmse_scores)
        rmse_std = np.std(fold_rmse_scores)

        # HYPERVIEW score (pooled out-of-fold): MSE_model / MSE_baseline over
        # every sample (each predicted once, in its held-out fold). This mirrors
        # the official "entire test set" ratio. Lower is better; baseline = 1.0.
        all_y_true = np.array(all_y_true)
        all_y_pred = np.array(all_y_pred)
        all_y_base = np.array(all_y_base)
        mse_model = np.mean((all_y_true - all_y_pred) ** 2)
        mse_base = np.mean((all_y_true - all_y_base) ** 2)
        hv_score = mse_model / mse_base
        hv_score_std = np.std(fold_hv_ratios)

        results.append([elemento, r2_mean, r2_std, mae_mean, mae_std,
                        rmse_mean, rmse_std, hv_score, hv_score_std])
        predictions_dict[elemento] = {
            'y_true': all_y_true,
            'y_pred': all_y_pred
        }

        print(f"R²={r2_mean:.4f}±{r2_std:.4f}  HV={hv_score:.4f}")

    results_df = pd.DataFrame(results, columns=['Elemento', 'R2_mean', 'R2_std',
                                                'MAE_mean', 'MAE_std', 'RMSE_mean', 'RMSE_std',
                                                'HV_score', 'HV_score_std'])
    # Final HYPERVIEW score = mean of per-element ratios (the challenge metric)
    final_hv = results_df['HV_score'].mean()
    print(f"  → HYPERVIEW score (mean of 6 elements): {final_hv:.4f}")
    return results_df, predictions_dict


def plot_regression_results(predictions_dict, output_path, elementos=['B', 'Cu', 'Zn', 'Fe', 'S', 'Mn']):
    """Create grid of scatter plots for regression."""
    available_elements = [e for e in elementos if e in predictions_dict]
    
    if not available_elements:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.ravel()
    
    for i, elemento in enumerate(available_elements):
        if i >= len(axes):
            break
        
        ax = axes[i]
        data = predictions_dict[elemento]
        
        y_true = data['y_true']
        y_pred = data['y_pred']
        
        ax.scatter(y_true, y_pred, alpha=0.5, s=20)
        
        lim_min = min(y_true.min(), y_pred.min())
        lim_max = max(y_true.max(), y_pred.max())
        ax.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', lw=2)
        
        ax.set_title(elemento, fontsize=14, weight='bold')
        ax.set_xlabel('True Values')
        ax.set_ylabel('Predictions')
        ax.grid(True, alpha=0.3)
    
    # Disable extra axes
    for j in range(len(available_elements), len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def run_regression_experiments(model_name, embeddings_base='./embeddings',
                               output_base='./downstream', use_prototype_onehot=True):
    """Run regression experiments for a model."""
    print(f"\n{'='*60}")
    print(f"Regressão: {model_name}")
    print(f"{'='*60}")

    # Load data
    data = load_embeddings_and_targets(model_name, embeddings_base, use_prototype_onehot)
    if data is None:
        return False
    
    embeddings, targets = data
    
    # Create output folder
    output_dir = os.path.join(output_base, model_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Train models
    print("\nTraining XGBoost models:")
    results_df, predictions = train_and_evaluate_xgboost(embeddings, targets)
    
    # Save results
    results_path = os.path.join(output_dir, 'xgboost_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\n✓ Results saved: {results_path}")
    
    # Show results
    print("\n" + "="*60)
    print(results_df.to_string(index=False))
    print("="*60)
    
    # Plot results
    plot_path = os.path.join(output_dir, 'xgboost_scatter_plots.png')
    plot_regression_results(predictions, plot_path)
    print(f"✓ Plots saved: {plot_path}")
    
    print(f"\n✅ Regressão concluída: {model_name}\n")
    return True


def main():
    parser = argparse.ArgumentParser(description='Regression experiments')
    parser.add_argument('--model', type=str, help='Model name')
    parser.add_argument('--all', action='store_true', help='Process all models')
    parser.add_argument('--embeddings', type=str, default='./embeddings',
                       help='Embeddings directory')
    parser.add_argument('--output', type=str, default='./downstream',
                       help='Output directory')
    parser.add_argument('--prototype-onehot', action='store_true',
                       help='Append prototype one-hot encoding to embeddings')

    args = parser.parse_args()

    if not args.model and not args.all:
        parser.error("Specify --model NAME or --all")

    if args.all:
        if not os.path.exists(args.embeddings):
            print(f"❌ Pasta {args.embeddings} não encontrada!")
            return

        models = [d for d in os.listdir(args.embeddings)
                 if os.path.isdir(os.path.join(args.embeddings, d))]

        print(f"Encontrados {len(models)} modelos")

        success = 0
        for model in models:
            if run_regression_experiments(model, args.embeddings, args.output,
                                          args.prototype_onehot):
                success += 1

        print(f"\n{'='*60}")
        print(f"Regression complete: {success}/{len(models)}")
        print(f"{'='*60}")
    else:
        run_regression_experiments(args.model, args.embeddings, args.output,
                                   args.prototype_onehot)


if __name__ == '__main__':
    main()
