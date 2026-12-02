import torch
import numpy as np
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

np.random.seed(42)
torch.manual_seed(42)

# Create synthetic dataset with clear structure
n_train = 200
n_test = 50
n_features = 8

X_train = torch.randn(n_train, n_features)
X_test = torch.randn(n_test, n_features)

# y = 3*x0 - 2*x1 + x2*x3 + noise
y_train = (3*X_train[:, 0] - 2*X_train[:, 1] + X_train[:, 2]*X_train[:, 3]
           + torch.randn(n_train) * 0.5).reshape(-1, 1)
y_test = (3*X_test[:, 0] - 2*X_test[:, 1] + X_test[:, 2]*X_test[:, 3]
          + torch.randn(n_test) * 0.5).reshape(-1, 1)

y_test_np = y_test.numpy().flatten()

from src.models.model import VSpyct, VSpyctGP

results = {}

# --- VSpyct VI ---
print("=" * 60)
print("VSpyct + VI")
print("=" * 60)
t0 = time.time()
m = VSpyct(max_depth=5, minimum_examples_to_split=10, epochs=200, lr=0.01, inference_method='vi')
m.fit(X_train, y_train)
train_t = time.time() - t0
t0 = time.time()
preds = m.predict(X_test)
pred_t = time.time() - t0
if preds.dim() == 2:
    y_pred = preds.mean(dim=-1).numpy().flatten()
else:
    y_pred = preds.numpy().flatten()
rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
r2 = r2_score(y_test_np, y_pred)
mae = mean_absolute_error(y_test_np, y_pred)
results['VSpyct-VI'] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'train_time': train_t, 'pred_time': pred_t, 'nodes': m.num_nodes}
print(f"  RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}  train={train_t:.1f}s  nodes={m.num_nodes}")

# --- VSpyct MCMC ---
print("\n" + "=" * 60)
print("VSpyct + MCMC")
print("=" * 60)
t0 = time.time()
m = VSpyct(max_depth=5, minimum_examples_to_split=10, inference_method='mcmc',
           mcmc_num_samples=50, mcmc_warmup_steps=25)
m.fit(X_train, y_train)
train_t = time.time() - t0
t0 = time.time()
preds = m.predict(X_test)
pred_t = time.time() - t0
if preds.dim() == 2:
    y_pred = preds.mean(dim=-1).numpy().flatten()
else:
    y_pred = preds.numpy().flatten()
rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
r2 = r2_score(y_test_np, y_pred)
mae = mean_absolute_error(y_test_np, y_pred)
results['VSpyct-MCMC'] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'train_time': train_t, 'pred_time': pred_t, 'nodes': m.num_nodes}
print(f"  RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}  train={train_t:.1f}s  nodes={m.num_nodes}")

# --- VSpyctGP VI ---
print("\n" + "=" * 60)
print("VSpyctGP + VI")
print("=" * 60)
t0 = time.time()
m = VSpyctGP(max_depth=5, minimum_examples_to_split=10, epochs=200, lr=0.01,
             inference_method='vi', kernel_type='rbf', tau='auto', temperature='auto',
             gp_training_iterations=30)
m.fit(X_train, y_train)
train_t = time.time() - t0
t0 = time.time()
preds = m.predict(X_test)
pred_t = time.time() - t0
y_pred = preds.numpy().flatten()
rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
r2 = r2_score(y_test_np, y_pred)
mae = mean_absolute_error(y_test_np, y_pred)
results['VSpyctGP-VI'] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'train_time': train_t, 'pred_time': pred_t, 'nodes': m.num_nodes}
print(f"  RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}  train={train_t:.1f}s  nodes={m.num_nodes}")

# --- VSpyctGP MCMC ---
print("\n" + "=" * 60)
print("VSpyctGP + MCMC")
print("=" * 60)
t0 = time.time()
m = VSpyctGP(max_depth=5, minimum_examples_to_split=10, inference_method='mcmc',
             mcmc_num_samples=50, mcmc_warmup_steps=25,
             kernel_type='rbf', tau='auto', temperature='auto',
             gp_training_iterations=30)
m.fit(X_train, y_train)
train_t = time.time() - t0
t0 = time.time()
preds = m.predict(X_test)
pred_t = time.time() - t0
y_pred = preds.numpy().flatten()
rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
r2 = r2_score(y_test_np, y_pred)
mae = mean_absolute_error(y_test_np, y_pred)
results['VSpyctGP-MCMC'] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'train_time': train_t, 'pred_time': pred_t, 'nodes': m.num_nodes}
print(f"  RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}  train={train_t:.1f}s  nodes={m.num_nodes}")

# --- Summary ---
print("\n" + "=" * 60)
print("COMPARISON SUMMARY")
print("=" * 60)
print(f"{'Method':<18} {'RMSE':<10} {'MAE':<10} {'R2':<10} {'Train(s)':<10} {'Nodes':<6}")
print("-" * 64)
for name, r in results.items():
    print(f"{name:<18} {r['RMSE']:<10.4f} {r['MAE']:<10.4f} {r['R2']:<10.4f} {r['train_time']:<10.1f} {r['nodes']:<6}")
