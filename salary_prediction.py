"""
Baseball Player Salary Prediction
=================================

Predicts the 1987 salaries of Major League Baseball players from their 1986
season and career statistics (Hitters dataset).

Steps
    1. Exploratory data analysis (optional, --eda)
    2. Feature engineering: career averages per year and success rates
    3. Models compared with cross-validation on the training set; tree-based
       models tuned; all models evaluated once on a held-out test set
    The models predict log(salary), because salaries are strongly right-skewed.
    Errors are reported in the original unit (thousand dollars).

Usage:
    python salary_prediction.py --data data/hitters.csv
    python salary_prediction.py --data data/hitters.csv --eda
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", None)

SEED = 42
TARGET = "Salary"
SEASON = ["AtBat", "Hits", "HmRun", "Runs", "RBI", "Walks"]
CAREER = ["CAtBat", "CHits", "CHmRun", "CRuns", "CRBI", "CWalks"]


# -----------------------------------------------------------------------------
# 1. Data
# -----------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    return df


def explore(df, output):
    print(f"Players: {len(df)}, salary missing for {df[TARGET].isna().sum()}\n")
    print("Salary (thousand dollars):")
    print(df[TARGET].describe().round(1).to_string(), "\n")
    print("Correlation of each statistic with salary:")
    print(df.select_dtypes("number").corr()[TARGET].drop(TARGET).sort_values(ascending=False).round(2).to_string(), "\n")
    for col in ["League", "Division", "NewLeague"]:
        print(df.groupby(col)[TARGET].agg(["mean", "count"]).round(1), "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df[TARGET].plot.hist(bins=30, ax=axes[0], title="Salary")
    np.log(df[TARGET]).plot.hist(bins=30, ax=axes[1], title="log(Salary)")
    fig.tight_layout()
    fig.savefig(output / "salary_distribution.png", dpi=120)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 2. Feature engineering
# -----------------------------------------------------------------------------
def add_features(df):
    df = df.copy()
    for season, career in zip(SEASON, CAREER):
        per_year = df[career] / df["Years"]                  # career average per season
        df[f"{career}_per_year"] = per_year
        df[f"{season}_vs_career"] = df[season] - per_year    # 1986 compared with own average
    df["batting_avg"] = df["Hits"] / df["AtBat"].replace(0, np.nan)
    df["career_batting_avg"] = df["CHits"] / df["CAtBat"]
    df["career_hr_rate"] = df["CHmRun"] / df["CAtBat"]
    df["experienced"] = (df["Years"] >= 5).astype(int)
    df = pd.get_dummies(df, columns=["League", "Division", "NewLeague"], drop_first=True, dtype=int)
    return df


# -----------------------------------------------------------------------------
# 3. Models
# -----------------------------------------------------------------------------
def log_target(model):
    """Fit the model on log(salary) and return predictions in thousand dollars."""
    return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)


def candidates():
    return {
        "Ridge regression": (make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 20))), None),
        "Random Forest": (RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=1), {
            "regressor__max_depth": [4, 8, None],
            "regressor__max_features": [0.3, 0.6, 1.0],
            "regressor__min_samples_leaf": [1, 3, 5],
        }),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED), {
            "regressor__n_estimators": [100, 300],
            "regressor__learning_rate": [0.03, 0.1],
            "regressor__max_depth": [2, 3],
        }),
        "LightGBM": (LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1), {
            "regressor__n_estimators": [100, 300],
            "regressor__learning_rate": [0.03, 0.1],
            "regressor__num_leaves": [7, 15],
            "regressor__min_child_samples": [5, 10],
        }),
    }


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def main():
    parser = argparse.ArgumentParser(description="Baseball player salary prediction")
    parser.add_argument("--data", default="data/hitters.csv", help="Path to the input CSV")
    parser.add_argument("--output", default="output", help="Folder for results and figures")
    parser.add_argument("--eda", action="store_true", help="Print the exploratory analysis")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True)
    df = load_data(args.data)
    if args.eda:
        explore(df, output)

    # Players without a salary cannot be used to train or evaluate the model.
    data = add_features(df.dropna(subset=[TARGET]))
    X, y = data.drop(columns=TARGET), data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"Players with a salary: {len(data)} (training {len(X_train)}, test {len(X_test)})")

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = {}, {}
    print("\nTraining set (5-fold CV RMSE, thousand dollars):")
    for name, (model, grid) in candidates().items():
        model = log_target(model)
        if grid:
            model = GridSearchCV(model, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
            model.fit(X_train, y_train)
            print(f"  {name:<18} {-model.best_score_:.1f}  {model.best_params_}")
            model = model.best_estimator_
        else:
            score = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error").mean()
            print(f"  {name:<18} {score:.1f}")
            model.fit(X_train, y_train)
        fitted[name] = model
        pred = model.predict(X_test)
        results[name] = {"RMSE": rmse(y_test, pred), "MAE": mean_absolute_error(y_test, pred),
                         "R2": r2_score(y_test, pred)}

    baseline = np.full(len(y_test), y_train.median())
    results["Baseline (median salary)"] = {"RMSE": rmse(y_test, baseline), "MAE": mean_absolute_error(y_test, baseline),
                                           "R2": r2_score(y_test, baseline)}
    results = pd.DataFrame(results).T.round(3).sort_values("RMSE")
    print(f"\nTest set performance ({len(y_test)} players, errors in thousand dollars):")
    print(results)
    results.to_csv(output / "test_results.csv")

    forest = fitted["Random Forest"].regressor_
    importance = pd.Series(forest.feature_importances_, index=X.columns).nlargest(15).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    importance.plot.barh(ax=ax)
    ax.set_title("Feature importance (random forest)")
    fig.tight_layout()
    fig.savefig(output / "feature_importance.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
