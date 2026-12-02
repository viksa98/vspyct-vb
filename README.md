# VSPYCT-GP

**Uncertainty-aware extrapolation in Bayesian oblique trees.**

VSPYCT-GP extends variational oblique predictive clustering trees (VSPYCT) with Gaussian process leaves. The tree learns Bayesian oblique splits. Each leaf keeps its constant prototype and also fits a GP. At prediction time, the model gates between the two:

- **In-support inputs** (Mahalanobis distance to the leaf centroid ≤ τ) use the leaf prototype.
- **Out-of-support inputs** move smoothly to the GP, which can extrapolate and reports how uncertain it is.
- **Predictive variance** splits into *routing* uncertainty (from the posterior over splits) and *functional* uncertainty (from the GP or prototype), following the law of total variance.

## Installation

```bash
git clone <repo-url> && cd vspyct_gp
conda create -n vspyct python=3.8 -y && conda activate vspyct

pip install -e .                                      # core: torch, pyro-ppl, gpytorch, scikit-learn
pip install openml pandas matplotlib scipy openpyxl   # needed for the experiments
```

Tested with Python 3.8, PyTorch 2.1, Pyro 1.8.6 and GPyTorch 1.13.

## Quick start

Inputs are float tensors: `X` has shape `(n, d)` and `y` has shape `(n, 1)`.

```python
import torch
from src.models.model import VSpyctGP

X = torch.rand(300, 5)
y = (torch.sin(6 * X[:, 0]) + X[:, 1]).reshape(-1, 1)
X_train, X_test, y_train = X[:240], X[240:], y[:240]

model = VSpyctGP(max_depth=5, minimum_examples_to_split=10, epochs=400, lr=0.05,
                 kernel_type='linear_rbf', tau='auto', temperature='auto')
model.fit(X_train, y_train)

mean, var = model.predict(X_test, num_mc_samples=10,
                          return_uncertainty=True, uncertainty_type='total')

# Routing vs. functional variance for one input (reported in the model's internal scaled target space)
model.get_uncertainty_decomposition(X_test[0])
```

## Models

All models are in `src/models/model.py`.

| Class      | Description                                                                    |
|------------|--------------------------------------------------------------------------------|
| `Spyct`    | Oblique PCT with gradient-learned splits (point estimates).                    |
| `VSpyct`   | Bayesian oblique PCT. Split weights are inferred with VI (SVI, `AutoDiagonalNormal`) or MCMC (NUTS). |
| `VSpyctGP` | `VSpyct` with GP leaves and extrapolation-aware gating.                        |

Key `VSpyctGP` parameters:

| Parameter                   | Default    | Notes                                                              |
|-----------------------------|------------|--------------------------------------------------------------------|
| `max_depth`                 | `inf`      | Maximum tree depth.                                                |
| `minimum_examples_to_split` | `2`        | Minimum number of samples a node needs before it can split.        |
| `epochs`, `lr`, `bs`        | `500`, `1e-3`, `None` | Settings for learning the splits.                       |
| `inference_method`          | `'vi'`     | `'vi'` or `'mcmc'` (see also `mcmc_num_samples`, `mcmc_warmup_steps`). |
| `kernel_type`               | `'linear'` | `'rbf'`, `'matern'`, `'linear'`, `'linear_rbf'` or `'polynomial'`. |
| `tau`                       | `'auto'`   | Support threshold (a Mahalanobis distance). `'auto'` sets it to the `tau_percentile`-th percentile (default 99) of the training distances. |
| `temperature`               | `'auto'`   | How sharp the prototype→GP transition is. `'auto'` sets it to `0.1 · tau`. |
| `gp_training_iterations`    | `50`       | Optimisation steps for each leaf GP's hyperparameters.             |

## Reproducing the experiments

Run all scripts from the repository root. OpenML datasets are downloaded automatically and cached in `data/openml_cache/`.

```bash
# Main benchmark: OpenML CTR23 suite (35 regression datasets), 80/20 split, seed 42
python experiments/benchmark_evaluation.py                   # all datasets
python experiments/benchmark_evaluation.py --n_datasets 3    # quick smoke test
#   options: --epochs, --kernel_type, --inference_method {vi,mcmc}, --seed, --output_dir

# Faster VSPYCT vs. VSPYCT-GP comparison only (no external baselines)
python experiments/run_full_benchmark.py

# Paper analyses: τ sensitivity, calibration, extrapolation, kernel ablation
python experiments/paper_analysis.py                         # -> experiments/figures/

# Post-processing
python experiments/generate_nrmse_table.py                   # results JSON -> NRMSE .xlsx (set RESULTS_FILE first)
python experiments/generate_cd_diagram.py                    # Friedman + Bonferroni-Dunn CD diagram
```

The benchmark writes `benchmark_results_<timestamp>.json` and `benchmark_summary_<timestamp>.csv` to `experiments/results/`.

**Baselines.** `benchmark_evaluation.py` also runs PCT/PCT-Ens and SPYCT/SPYCT-Ens, which need two packages installed separately:

- [`spyct`](https://gitlab.com/TStepi/spyct). It is not on PyPI.
- A CLUS Python wrapper that provides `clus.models.regression`. This is **not** the unrelated `clus` package on PyPI.

## Repository layout

```
src/
  models/
    model.py              Spyct, VSpyct, VSpyctGP
    node.py               tree nodes, LeafGP (GPyTorch), gating and Mahalanobis support test
    split.py              Bayesian split learning (SVI / NUTS)
  data/openml_loader.py   CTR23 loader: caching, imputation, one-hot encoding, standardisation
experiments/
  benchmark_evaluation.py, run_full_benchmark.py, paper_analysis.py, generate_*.py
  configs/benchmark_datasets.yaml   suite and hyperparameter reference
  figures/                          generated analysis figures and CSVs
rank_diagram.py           general-purpose critical-difference diagram helper
test_models.py            VSPYCT vs. VSPYCT-GP on synthetic interpolation/extrapolation data
test_vi_vs_mcmc.py        VI vs. MCMC comparison on synthetic data
```

`src/data/dataset.py`, `src/eval.py` and `src/utils.py` are left over from earlier survival-analysis work. VSPYCT-GP does not need them.

## Citation

If you use this code, please cite:

> V. Andonovikj, S. Džeroski, P. Boškoski. *VSPYCT-GP: Uncertainty-Aware Extrapolation in Bayesian Oblique Trees.* (under review)

## License

MIT. See [LICENSE](LICENSE).
