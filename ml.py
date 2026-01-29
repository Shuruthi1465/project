# ============================================================
# Hyperparameter Optimization of Gradient Boosting Machines
# using Bayesian Optimization
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import xgboost as xgb

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ============================================================
# 1. Load Dataset
# ============================================================
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print("Dataset Loaded")
print("Shape:", X.shape)

# ============================================================
# 2. Cross-Validation Strategy
# ============================================================
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# ============================================================
# 3. Objective Function for Bayesian Optimization
# ============================================================
def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": -1
    }

    model = xgb.XGBRegressor(**params)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    scores = cross_val_score(
        pipeline,
        X,
        y,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1
    )

    return -scores.mean()

# ============================================================
# 4. Run Bayesian Optimization (Fixed Budget)
# ============================================================
study = optuna.create_study(direction="minimize")

start_time = time.time()
study.optimize(objective, n_trials=100)
bayesian_time = time.time() - start_time

print("\nBest Bayesian RMSE:", study.best_value)
print("Best Hyperparameters:", study.best_params)

# ============================================================
# 5. Train Final Model with Optimized Parameters
# ============================================================
best_model = xgb.XGBRegressor(
    **study.best_params,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

final_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", best_model)
])

final_scores = cross_val_score(
    final_pipeline,
    X,
    y,
    scoring="neg_root_mean_squared_error",
    cv=cv
)

final_rmse = -final_scores.mean()
print("\nFinal Optimized CV RMSE:", final_rmse)

# ============================================================
# 6. Baseline Model using Randomized Search
# ============================================================
param_dist = {
    "model__n_estimators": np.arange(200, 1200, 100),
    "model__max_depth": np.arange(3, 12),
    "model__learning_rate": np.linspace(0.01, 0.3, 10),
    "model__subsample": np.linspace(0.6, 1.0, 5),
    "model__colsample_bytree": np.linspace(0.6, 1.0, 5)
}

baseline_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    ))
])

random_search = RandomizedSearchCV(
    baseline_pipeline,
    param_distributions=param_dist,
    n_iter=50,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=-1
)

start_time = time.time()
random_search.fit(X, y)
random_time = time.time() - start_time

baseline_rmse = -random_search.best_score_

print("\nBaseline RMSE (Random Search):", baseline_rmse)

# ============================================================
# 7. Final Comparison
# ============================================================
print("\n========== PERFORMANCE COMPARISON ==========")
print(f"Bayesian Optimization RMSE : {final_rmse:.4f}")
print(f"Random Search RMSE        : {baseline_rmse:.4f}")
print(f"Bayesian Time (seconds)   : {bayesian_time:.2f}")
print(f"Random Search Time (sec)  : {random_time:.2f}")

# ============================================================
# 8. Convergence and Parameter Importance Plots
# ============================================================
optuna.visualization.matplotlib.plot_optimization_history(study)
plt.title("Bayesian Optimization Convergence")
plt.show()

optuna.visualization.matplotlib.plot_param_importances(study)
plt.show()
