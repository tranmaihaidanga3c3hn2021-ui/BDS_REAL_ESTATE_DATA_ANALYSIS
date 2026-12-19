
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    learning_curve
)

from xgboost import XGBRegressor

from preprocessing import (
    load_data,
    prepare_features,
    build_preprocessor
)

from split_data import split_dataset
from train_model import evaluate


# =============================================
# 1. CONFIGURATION
# =============================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
METRIC_DIR = ROOT / "outputs" / "metrics"
FIGURE_DIR = ROOT / "outputs" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_JOBS = 2

CV = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


# =============================================
# 2. MODEL CONFIGURATION
# =============================================

MODELS = {

    "Linear Regression": {
        "model": LinearRegression(),
        "params": {}
    },

    "Random Forest": {
        "model": RandomForestRegressor(
            n_estimators=200,
            min_samples_split=5,
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "params": {
            "regressor__max_depth": [8, 15],
            "regressor__min_samples_leaf": [2, 5]
        }
    },

    "XGBoost": {
        "model": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=200,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=RANDOM_STATE,
            tree_method="hist",
            n_jobs=1
        ),

        "params": {
            "regressor__max_depth": [3, 5],
            "regressor__min_child_weight": [3, 8]
        }
    }
}


# =============================================
# 3. GRID SEARCH AND CROSS-VALIDATION
# =============================================

def optimize_models(X_train, y_train):

    searches = {}
    cv_results = []

    for name, config in MODELS.items():

        print("\n" + "=" * 65)
        print("OPTIMIZING:", name)
        print("=" * 65)

        pipeline = Pipeline([
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "regressor",
                config["model"]
            )
        ])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["params"],

            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2"
            },

            refit="mae",
            cv=CV,
            n_jobs=N_JOBS,
            verbose=1,
            error_score="raise"
        )

        search.fit(X_train, y_train)

        searches[name] = search

        idx = search.best_index_

        cv_mae = -search.best_score_

        cv_rmse = -search.cv_results_[
            "mean_test_rmse"
        ][idx]

        cv_r2 = search.cv_results_[
            "mean_test_r2"
        ][idx]

        cv_std = search.cv_results_[
            "std_test_mae"
        ][idx]

        print("\nBEST PARAMETERS:")
        print(search.best_params_)

        print(f"CV MAE: {cv_mae:.4f}")
        print(f"CV MAE STD: {cv_std:.4f}")
        print(f"CV RMSE: {cv_rmse:.4f}")
        print(f"CV R2: {cv_r2:.4f}")

        cv_results.append({
            "Model": name,
            "CV_MAE": cv_mae,
            "CV_MAE_STD": cv_std,
            "CV_RMSE": cv_rmse,
            "CV_R2": cv_r2
        })

        file_name = name.lower().replace(" ", "_")

        pd.DataFrame(
            search.cv_results_
        ).to_csv(
            METRIC_DIR /
            f"{file_name}_grid_search.csv",
            index=False
        )

    cv_df = pd.DataFrame(
        cv_results
    ).sort_values("CV_MAE")

    return searches, cv_df


# =============================================
# 4. LEARNING CURVE
# =============================================

def save_learning_curve(
    model,
    X_train,
    y_train,
    model_name
):

    print("\nGENERATING LEARNING CURVE...")

    sizes, train_scores, val_scores = (
        learning_curve(
            estimator=model,
            X=X_train,
            y=y_train,
            train_sizes=[0.25, 0.5, 0.75, 1.0],
            cv=CV,
            scoring="neg_mean_absolute_error",
            n_jobs=N_JOBS,
            shuffle=True,
            random_state=RANDOM_STATE
        )
    )

    train_mae = -train_scores.mean(axis=1)
    val_mae = -val_scores.mean(axis=1)

    curve_df = pd.DataFrame({
        "Training_Samples": sizes,
        "Train_MAE": train_mae,
        "Validation_MAE": val_mae
    })

    curve_df.to_csv(
        METRIC_DIR / "learning_curve.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        sizes,
        train_mae,
        "o-",
        label="Training MAE"
    )

    plt.plot(
        sizes,
        val_mae,
        "s-",
        label="Validation MAE"
    )

    plt.xlabel("Number of Training Samples")
    plt.ylabel("MAE (Billion VND)")
    plt.title(f"Learning Curve - {model_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "learning_curve.png",
        dpi=300
    )

    plt.close()


# =============================================
# 5. MODEL COMPARISON CHARTS
# =============================================

def save_comparison_charts(results):

    for metric in ["MAE", "RMSE", "R2"]:

        plt.figure(figsize=(9, 6))

        bars = plt.bar(
            results["Model"],
            results[f"Test_{metric}"],
            color=["#2563EB", "#16A34A", "#D97706"]
        )

        plt.bar_label(bars, fmt="%.4f")

        plt.title(f"Model Comparison - Test {metric}")
        plt.ylabel(metric)
        plt.grid(axis="y", alpha=0.2)
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR /
            f"comparison_{metric.lower()}.png",
            dpi=300
        )

        plt.close()


# =============================================
# 6. MAIN PROGRAM
# =============================================

def main():

    print("=" * 65)
    print("STEP 08 - MODEL OPTIMIZATION")
    print("=" * 65)

    df = load_data()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Check numerical correlations using Train only
    numeric_corr = X_train.select_dtypes(
        include="number"
    ).corr()

    numeric_corr.to_csv(
        METRIC_DIR / "numerical_correlation.csv"
    )

    print("\nNUMERICAL CORRELATION:")
    print(numeric_corr.round(3))

    # Optimize models using training data only
    searches, cv_df = optimize_models(
        X_train,
        y_train
    )

    cv_df.to_csv(
        METRIC_DIR / "cv_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION COMPARISON")
    print("=" * 65)

    print(cv_df.round(4).to_string(index=False))

    # Select model before evaluating the test set
    best_name = cv_df.iloc[0]["Model"]

    best_model = searches[
        best_name
    ].best_estimator_

    print("\nSELECTED MODEL:", best_name)

    # Evaluate all optimized models
    results = []

    for name, search in searches.items():

        model = search.best_estimator_

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_metrics = evaluate(
            y_train,
            train_pred
        )

        test_metrics = evaluate(
            y_test,
            test_pred
        )

        results.append({
            "Model": name,

            **{
                f"Train_{k}": v
                for k, v in train_metrics.items()
            },

            **{
                f"Test_{k}": v
                for k, v in test_metrics.items()
            },

            "Negative_Predictions":
                int((test_pred < 0).sum())
        })

        file_name = name.lower().replace(" ", "_")

        joblib.dump(
            model,
            MODEL_DIR /
            f"{file_name}_optimized.joblib"
        )

    comparison = pd.DataFrame(results)

    comparison = comparison.merge(
        cv_df,
        on="Model"
    )

    comparison = comparison.sort_values(
        "CV_MAE"
    )

    comparison.to_csv(
        METRIC_DIR /
        "model_comparison_optimized.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    # Save selected model
    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.joblib"
    )

    best_predictions = best_model.predict(X_test)

    best_metrics = evaluate(
        y_test,
        best_predictions
    )

    # Save final model predictions
    prediction_df = pd.DataFrame({

        "Listing_ID": df.loc[
            X_test.index, "listing_id"
        ].to_numpy(),

        "Actual_Price": y_test.to_numpy(),

        "Predicted_Price": best_predictions
    })

    prediction_df["Residual"] = (
        prediction_df["Actual_Price"]
        - prediction_df["Predicted_Price"]
    )

    prediction_df.to_csv(
        METRIC_DIR / "best_model_predictions.csv",
        index=False
    )

    # Save model information for dashboard
    model_info = {
        "model_name": best_name,

        "best_params":
            searches[best_name].best_params_,

        "selected_by": "Lowest 5-Fold CV MAE",

        "cv_mae": float(
            cv_df.iloc[0]["CV_MAE"]
        ),

        "test_metrics": best_metrics,

        "features": X.columns.tolist(),

        "training_samples": len(X_train),
        "testing_samples": len(X_test),

        "data_stage": "BDS PRO - Bài 4",
        "data_path": "data/cleaned/bds_model_input.csv",
        "dataset_sha256": hashlib.sha256(
            (ROOT / "data/cleaned/bds_model_input.csv").read_bytes()
        ).hexdigest(),

        "target": "price_billion"
    }

    with open(
        MODEL_DIR / "best_model_info.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            model_info,
            f,
            ensure_ascii=False,
            indent=4
        )

    # Generate charts
    save_comparison_charts(comparison)

    save_learning_curve(
        best_model,
        X_train,
        y_train,
        best_name
    )

    print("\n" + "=" * 65)
    print("BEST MODEL:", best_name)
    print("=" * 65)

    for key, value in best_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nModel saved:")
    print(MODEL_DIR / "best_model.joblib")

    print("\n" + "=" * 65)
    print("MODEL OPTIMIZATION COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
