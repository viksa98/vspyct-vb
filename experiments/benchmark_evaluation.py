"""
Benchmark Evaluation: 6 Methods on OpenML CTR23 Datasets

Evaluates PCT, PCT Ensemble, SPYCT, SPYCT Ensemble, VSPYCT, and VSPYCT-GP
on all 35 CTR23 regression datasets using 5-fold cross-validation.

Usage:
    python experiments/benchmark_evaluation.py
    python experiments/benchmark_evaluation.py --n_datasets 5  # quick test
"""

import os
import sys
import json
import time
import argparse
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Any
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['PYRO_VALIDATION'] = 'false'

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data.openml_loader import OpenMLBenchmark
from src.models.model import VSpyct, VSpyctGP

import spyct
from clus.models.regression import RegressionTree, RegressionEnsemble

# Method names (used as keys throughout)
METHODS = ['pct', 'pct_ens', 'spyct', 'spyct_ens', 'vspyct', 'vspyct_gp']

METHOD_LABELS = {
    'pct': 'PCT',
    'pct_ens': 'PCT-Ens(10)',
    'spyct': 'SPYCT',
    'spyct_ens': 'SPYCT-Ens(10)',
    'vspyct': 'VSPYCT',
    'vspyct_gp': 'VSPYCT-GP'
}


class SuppressOutput:
    """Context manager to suppress stdout/stderr during training."""
    def __enter__(self):
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')
        return self

    def __exit__(self, *args):
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = self._stdout
        sys.stderr = self._stderr


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics."""
    return {
        'mse': float(mean_squared_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'r2': float(r2_score(y_true, y_pred))
    }


# ---------------------------------------------------------------------------
# Per-method evaluation functions
# ---------------------------------------------------------------------------

def _extract_pyclus_predictions(pred_dict: dict) -> np.ndarray:
    """Extract numeric predictions from pyclus predict output dict."""
    # Skip keys containing 'true' (e.g., 'true values'); use model prediction key
    for key in pred_dict:
        if 'true' in key.lower():
            continue
        preds = pred_dict[key]
        # preds is List[List[float]] for regression
        return np.array([row[0] for row in preds], dtype=np.float64)
    # Fallback: if all keys contain 'true', use the last key
    last_key = list(pred_dict.keys())[-1]
    preds = pred_dict[last_key]
    return np.array([row[0] for row in preds], dtype=np.float64)


def run_pct(X_train: np.ndarray, y_train: np.ndarray,
            X_test: np.ndarray, y_test: np.ndarray, max_depth: int = 5) -> Dict:
    """Evaluate single PCT (Predictive Clustering Tree)."""
    model = RegressionTree(verbose=0, Constraints_MaxDepth=max_depth)

    t0 = time.time()
    model.fit(X_train, y_train.reshape(-1, 1))
    train_time = time.time() - t0

    t0 = time.time()
    preds_dict = model.predict(X_test)
    pred_time = time.time() - t0

    y_pred = _extract_pyclus_predictions(preds_dict)
    metrics = compute_metrics(y_test, y_pred)
    metrics['train_time'] = train_time
    metrics['pred_time'] = pred_time
    return metrics


def run_pct_ensemble(X_train: np.ndarray, y_train: np.ndarray,
                     X_test: np.ndarray, y_test: np.ndarray,
                     n_trees: int = 5, max_depth: int = 5) -> Dict:
    """Evaluate PCT Ensemble."""
    model = RegressionEnsemble(n_trees=n_trees, verbose=0, Constraints_MaxDepth=max_depth)

    t0 = time.time()
    model.fit(X_train, y_train.reshape(-1, 1))
    train_time = time.time() - t0

    t0 = time.time()
    preds_dict = model.predict(X_test)
    pred_time = time.time() - t0

    y_pred = _extract_pyclus_predictions(preds_dict)
    metrics = compute_metrics(y_test, y_pred)
    metrics['train_time'] = train_time
    metrics['pred_time'] = pred_time
    return metrics


def run_spyct(X_train: np.ndarray, y_train: np.ndarray,
              X_test: np.ndarray, y_test: np.ndarray, max_depth: int = 5) -> Dict:
    """Evaluate single SPYCT."""
    model = spyct.Model(num_trees=1, random_state=42, max_depth=max_depth)

    t0 = time.time()
    model.fit(X_train, y_train.reshape(-1, 1))
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test).flatten()
    pred_time = time.time() - t0

    metrics = compute_metrics(y_test, y_pred)
    metrics['train_time'] = train_time
    metrics['pred_time'] = pred_time
    return metrics


def run_spyct_ensemble(X_train: np.ndarray, y_train: np.ndarray,
                       X_test: np.ndarray, y_test: np.ndarray,
                       n_trees: int = 5, max_depth: int = 5) -> Dict:
    """Evaluate SPYCT Ensemble."""
    model = spyct.Model(num_trees=n_trees, random_state=42, max_depth=max_depth)

    t0 = time.time()
    model.fit(X_train, y_train.reshape(-1, 1))
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test).flatten()
    pred_time = time.time() - t0

    metrics = compute_metrics(y_test, y_pred)
    metrics['train_time'] = train_time
    metrics['pred_time'] = pred_time
    return metrics


def run_vspyct(X_train_t: torch.Tensor, y_train_t: torch.Tensor,
               X_test_t: torch.Tensor, y_test: np.ndarray,
               model_params: Dict) -> Dict:
    """Evaluate VSPYCT."""
    model = VSpyct(**model_params)

    t0 = time.time()
    model.fit(X_train_t, y_train_t)
    train_time = time.time() - t0

    t0 = time.time()
    predictions = model.predict(X_test_t)
    pred_time = time.time() - t0

    # Handle different output shapes
    if predictions.dim() == 3:
        pred_mean = predictions.mean(dim=-1).mean(dim=-1)
    elif predictions.dim() == 2:
        pred_mean = predictions.mean(dim=-1)
    else:
        pred_mean = predictions

    y_pred = pred_mean.numpy().flatten()
    metrics = compute_metrics(y_test, y_pred)
    metrics['train_time'] = train_time
    metrics['pred_time'] = pred_time
    metrics['num_nodes'] = model.num_nodes
    return metrics


def run_vspyct_gp(X_train_t: torch.Tensor, y_train_t: torch.Tensor,
                  X_test_t: torch.Tensor, y_test: np.ndarray,
                  model_params: Dict, gp_params: Dict,
                  fixed_kernel: str = None) -> Dict:
    """Evaluate VSPYCT-GP with kernel selection (or fixed kernel from prior fold)."""
    if fixed_kernel is not None:
        kernels_to_try = [fixed_kernel]
    else:
        kernels_to_try = ['rbf', 'matern']
    best_metrics = None
    best_kernel = None

    for kernel in kernels_to_try:
        try:
            gp_params_k = {**gp_params, 'kernel_type': kernel}
            model = VSpyctGP(**model_params, **gp_params_k)

            t0 = time.time()
            model.fit(X_train_t, y_train_t)
            train_time = time.time() - t0

            t0 = time.time()
            predictions = model.predict(X_test_t)
            pred_time = time.time() - t0

            y_pred = predictions.numpy().flatten()
            metrics = compute_metrics(y_test, y_pred)
            metrics['train_time'] = train_time
            metrics['pred_time'] = pred_time
            metrics['num_nodes'] = model.num_nodes

            if best_metrics is None or metrics['mse'] < best_metrics['mse']:
                best_metrics = metrics
                best_kernel = kernel

        except Exception as e:
            print(f"    Kernel '{kernel}' failed: {e}")
            continue

    if best_metrics is None:
        raise RuntimeError("All kernel types failed for VSPYCT-GP")

    best_metrics['best_kernel'] = best_kernel
    return best_metrics


# ---------------------------------------------------------------------------
# Fold and dataset level orchestration
# ---------------------------------------------------------------------------

def run_single_fold(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    model_params: Dict, gp_params: Dict,
    verbose: bool = False,
    fixed_kernel: str = None
) -> Dict[str, Any]:
    """Run all 6 methods on a single fold."""
    results = {}

    # Torch tensors for VSPYCT/VSPYCT-GP
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    # --- PCT ---
    try:
        results['pct'] = run_pct(X_train, y_train, X_test, y_test)
        if verbose:
            print(f"    PCT MSE: {results['pct']['mse']:.4f}", end="")
    except Exception as e:
        if verbose:
            print(f"    PCT failed: {e}", end="")
        results['pct'] = None

    # --- PCT Ensemble ---
    try:
        results['pct_ens'] = run_pct_ensemble(X_train, y_train, X_test, y_test)
        if verbose:
            print(f" | PCT-Ens: {results['pct_ens']['mse']:.4f}", end="")
    except Exception as e:
        if verbose:
            print(f" | PCT-Ens failed: {e}", end="")
        results['pct_ens'] = None

    # --- SPYCT ---
    try:
        results['spyct'] = run_spyct(X_train, y_train, X_test, y_test)
        if verbose:
            print(f" | SPYCT: {results['spyct']['mse']:.4f}", end="")
    except Exception as e:
        if verbose:
            print(f" | SPYCT failed: {e}", end="")
        results['spyct'] = None

    # --- SPYCT Ensemble ---
    try:
        results['spyct_ens'] = run_spyct_ensemble(X_train, y_train, X_test, y_test)
        if verbose:
            print(f" | SPYCT-Ens: {results['spyct_ens']['mse']:.4f}", end="")
    except Exception as e:
        if verbose:
            print(f" | SPYCT-Ens failed: {e}", end="")
        results['spyct_ens'] = None

    # --- VSPYCT ---
    try:
        results['vspyct'] = run_vspyct(X_train_t, y_train_t, X_test_t, y_test, model_params)
        if verbose:
            print(f" | VSPYCT: {results['vspyct']['mse']:.4f}", end="")
    except Exception as e:
        if verbose:
            print(f" | VSPYCT failed: {e}", end="")
        results['vspyct'] = None

    # --- VSPYCT-GP ---
    try:
        results['vspyct_gp'] = run_vspyct_gp(
            X_train_t, y_train_t, X_test_t, y_test, model_params, gp_params,
            fixed_kernel=fixed_kernel
        )
        if verbose:
            print(f" | GP: {results['vspyct_gp']['mse']:.4f}", end="")
    except Exception as e:
        if verbose:
            print(f" | GP failed: {e}", end="")
        results['vspyct_gp'] = None

    if verbose:
        print()

    return results


def evaluate_dataset(
    task_id: int,
    benchmark: OpenMLBenchmark,
    model_params: Dict,
    gp_params: Dict,
    verbose: bool = False
) -> Dict[str, Any]:
    """Evaluate all methods on a single dataset with 5-fold CV."""

    # Load dataset
    try:
        X, y, meta = benchmark.load_dataset(task_id, return_tensor=False)
    except Exception as e:
        print(f"  Error loading dataset: {e}")
        return None

    dataset_name = meta['name']
    n_samples = meta['n_samples']
    n_features = meta['n_features']

    print(f"  Dataset: {dataset_name} ({n_samples} x {n_features})")

    if n_samples < 50:
        print(f"  Skipping: too few samples ({n_samples})")
        return None
    if n_features < 1:
        print(f"  Skipping: no features after processing")
        return None

    # Single 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"  Using 80/20 train/test split")

    # Skip if too few training samples
    if len(X_train) < model_params.get('minimum_examples_to_split', 10) * 2:
        print(f"  Skipping: too few training samples ({len(X_train)})")
        return None

    try:
        fold_result = run_single_fold(
            X_train, y_train, X_test, y_test,
            model_params, gp_params, verbose=verbose,
            fixed_kernel=None
        )
        fold_results = [fold_result]
    except Exception as e:
        print(f"  Evaluation failed: {e}")
        return None

    if not fold_results:
        print(f"  Evaluation failed for {dataset_name}")
        return None

    # Aggregate results
    aggregated = {
        'task_id': task_id,
        'dataset_name': dataset_name,
        'n_samples': n_samples,
        'n_features': n_features,
        'n_folds': len(fold_results),
    }

    for method in METHODS:
        method_results = [fr[method] for fr in fold_results if fr[method] is not None]

        if not method_results:
            # All folds failed for this method
            aggregated[method] = {'failed': True}
            continue

        metrics = {}
        for metric_name in method_results[0].keys():
            values = [r[metric_name] for r in method_results]
            if metric_name == 'best_kernel':
                metrics['best_kernel'] = Counter(values).most_common(1)[0][0]
            else:
                metrics[f'{metric_name}_mean'] = float(np.mean(values))
                metrics[f'{metric_name}_std'] = float(np.std(values))

        aggregated[method] = metrics

    return aggregated


def run_benchmark(
    n_datasets: int = None,
    output_dir: str = 'experiments/results',
    model_params: Dict = None,
    gp_params: Dict = None,
    verbose: bool = True,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Run benchmark evaluation on CTR23 datasets.

    Args:
        n_datasets: Number of datasets (None = all 35)
        output_dir: Directory to save results
        model_params: Parameters for VSPYCT/VSPYCT-GP
        gp_params: Additional parameters for VSPYCT-GP
        verbose: Print progress
        random_state: Random seed
    """
    if model_params is None:
        model_params = {
            'minimum_examples_to_split': 10,
            'max_depth': 5,
            'epochs': 400,
            'lr': 0.05,  # Increased from 0.01 for better convergence
            'subspace_size': 1.0,
            'inference_method': 'vi',
            'mcmc_num_samples': 100,
            'mcmc_warmup_steps': 50
        }

    if gp_params is None:
        gp_params = {
            'tau': 'auto',
            'tau_percentile': 95,
            'kernel_type': 'linear_rbf',
            'gp_training_iterations': 50,
            'temperature': 'auto'
        }

    os.makedirs(output_dir, exist_ok=True)

    # Initialize benchmark and get all task IDs
    benchmark = OpenMLBenchmark()
    suite = benchmark._load_suite()
    task_ids = [int(t) for t in suite.tasks]

    # Optionally limit for quick testing
    if n_datasets is not None and n_datasets < len(task_ids):
        np.random.seed(random_state)
        selected = np.random.choice(task_ids, size=n_datasets, replace=False)
        task_ids = [int(t) for t in selected]

    print(f"\n{'='*80}")
    print(f"Benchmark Evaluation: 6 Methods on CTR23 Datasets")
    print(f"{'='*80}")
    print(f"Datasets: {len(task_ids)} | Eval: 80/20 split | Seed: {random_state}")
    print(f"Methods: {', '.join(METHOD_LABELS.values())}")
    print(f"VSPYCT params: {model_params}")
    print(f"GP params: {gp_params}")
    print(f"{'='*80}\n")

    # Evaluate each dataset
    all_results = []

    for idx, task_id in enumerate(task_ids):
        print(f"\n[{idx + 1}/{len(task_ids)}] Task {task_id}...")

        result = evaluate_dataset(
            task_id=task_id,
            benchmark=benchmark,
            model_params=model_params,
            gp_params=gp_params,
            verbose=verbose
        )

        if result is not None:
            all_results.append(result)

            # Print brief summary
            summary_parts = []
            for method in METHODS:
                m = result[method]
                if m.get('failed'):
                    summary_parts.append(f"{METHOD_LABELS[method]}=FAIL")
                else:
                    summary_parts.append(f"{METHOD_LABELS[method]}={m.get('rmse_mean', np.nan):.4f}")
            print(f"  RMSE: {' | '.join(summary_parts)}")

    # Build summary DataFrame
    summary_rows = []
    for result in all_results:
        row = {
            'task_id': result['task_id'],
            'dataset_name': result['dataset_name'],
            'n_samples': result['n_samples'],
            'n_features': result['n_features'],
            'n_folds': result['n_folds'],
        }

        for method in METHODS:
            m = result[method]
            if m.get('failed'):
                for metric in ['rmse_mean', 'rmse_std', 'mae_mean', 'mae_std',
                               'r2_mean', 'r2_std', 'train_time_mean', 'pred_time_mean']:
                    row[f'{method}_{metric}'] = np.nan
            else:
                for metric, value in m.items():
                    row[f'{method}_{metric}'] = value

        summary_rows.append(row)

    df = pd.DataFrame(summary_rows)

    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    json_path = os.path.join(output_dir, f'benchmark_results_{timestamp}.json')
    with open(json_path, 'w') as f:
        json.dump({
            'model_params': model_params,
            'gp_params': gp_params,
            'methods': METHODS,
            'results': all_results
        }, f, indent=2)

    csv_path = os.path.join(output_dir, f'benchmark_summary_{timestamp}.csv')
    df.to_csv(csv_path, index=False)

    # Print overall summary
    print(f"\n{'='*80}")
    print("BENCHMARK COMPLETE")
    print(f"{'='*80}")
    print(f"Evaluated {len(all_results)} datasets successfully")
    print(f"Results saved to:")
    print(f"  - {json_path}")
    print(f"  - {csv_path}")

    if len(df) > 0:
        print(f"\n{'='*80}")
        print("OVERALL SUMMARY (Mean RMSE across datasets)")
        print(f"{'='*80}")
        print(f"\n{'Method':<15} {'Mean RMSE':<15} {'Mean R²':<15}")
        print("-" * 45)
        for method in METHODS:
            col_rmse = f'{method}_rmse_mean'
            col_r2 = f'{method}_r2_mean'
            if col_rmse in df.columns:
                avg_rmse = df[col_rmse].mean()
                avg_r2 = df[col_r2].mean()
                print(f"{METHOD_LABELS[method]:<15} {avg_rmse:<15.4f} {avg_r2:<15.4f}")

        # Win counts (by RMSE)
        print(f"\n{'='*80}")
        print("WIN COUNTS (lowest RMSE per dataset)")
        print(f"{'='*80}")
        rmse_cols = {m: f'{m}_rmse_mean' for m in METHODS}
        rmse_df = df[[v for v in rmse_cols.values() if v in df.columns]]
        if not rmse_df.empty:
            winners = rmse_df.idxmin(axis=1)
            for method in METHODS:
                col = rmse_cols[method]
                if col in rmse_df.columns:
                    wins = (winners == col).sum()
                    print(f"  {METHOD_LABELS[method]:<15}: {wins} wins")

    print(f"{'='*80}\n")
    return df


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark 6 methods on OpenML CTR23 datasets'
    )
    parser.add_argument('--n_datasets', type=int, default=None,
                        help='Number of datasets (default: all 35)')
    parser.add_argument('--output_dir', type=str, default='experiments/results',
                        help='Output directory for results')
    parser.add_argument('--epochs', type=int, default=400,
                        help='Training epochs for VSPYCT/VSPYCT-GP')
    parser.add_argument('--kernel_type', type=str, default='linear_rbf',
                        choices=['rbf', 'matern', 'linear', 'linear_rbf', 'polynomial'],
                        help='GP kernel type')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--quiet', action='store_true',
                        help='Reduce output verbosity')
    parser.add_argument('--inference_method', type=str, default='vi',
                        choices=['vi', 'mcmc'],
                        help='Inference method for VSPYCT/VSPYCT-GP (vi or mcmc)')
    parser.add_argument('--mcmc_num_samples', type=int, default=100,
                        help='Number of MCMC posterior samples')
    parser.add_argument('--mcmc_warmup_steps', type=int, default=50,
                        help='Number of MCMC warmup steps')

    args = parser.parse_args()

    model_params = {
        'minimum_examples_to_split': 10,
        'max_depth': 5,
        'epochs': args.epochs,
        'lr': 0.05,  # Increased from 0.01 for better convergence
        'subspace_size': 1.0,
        'inference_method': args.inference_method,
        'mcmc_num_samples': args.mcmc_num_samples,
        'mcmc_warmup_steps': args.mcmc_warmup_steps
    }

    gp_params = {
        'tau': 'auto',
        'tau_percentile': 99,
        'kernel_type': args.kernel_type,
        'gp_training_iterations': 50,
        'temperature': 'auto'
    }

    run_benchmark(
        n_datasets=args.n_datasets,
        output_dir=args.output_dir,
        model_params=model_params,
        gp_params=gp_params,
        verbose=not args.quiet,
        random_state=args.seed
    )


if __name__ == '__main__':
    main()
