
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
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


# =============================================
# 2. MODEL CONFIGURATION
# =============================================

MODELS = {
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )
}


# =============================================
# 3. VISUALIZATION
# =============================================

def save_figures(name, y_test, predictions):

    file_name = name.lower().replace(" ", "_")

    # Actual vs predicted
    plt.figure(figsize=(9, 7))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.5,
        color="#2563EB",
        edgecolors="none"
    )

    min_value = min(
        y_test.min(),
        predictions.min()
    )

    max_value = max(
        y_test.max(),
        predictions.max()
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        "--",
        color="red",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Price (Billion VND)")
    plt.ylabel("Predicted Price (Billion VND)")
    plt.title(f"{name}: Actual vs Predicted")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{file_name}_actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # Residual analysis
    residuals = y_test.to_numpy() - predictions

    plt.figure(figsize=(9, 6))

    plt.scatter(
        predictions,
        residuals,
        alpha=0.5,
        color="#7C3AED"
    )

    plt.axhline(
        0,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Predicted Price (Billion VND)")
    plt.ylabel("Residual (Billion VND)")
    plt.title(f"{name}: Residual Analysis")
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{file_name}_residual_plot.png",
        dpi=300
    )

    plt.close()


# =============================================
# 4. TRAIN ADVANCED MODELS
# =============================================

def train_advanced_models():

    print("=" * 65)
    print("STEP 07 - RANDOM FOREST AND XGBOOST")
    print("=" * 65)

    # Load dataset
    df = load_data()

    X, y = prepare_features(df)

    # Use the same split as Linear Regression
    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    all_results = []

    for name, regressor in MODELS.items():

        print("\n" + "=" * 65)
        print("TRAINING MODEL:", name)
        print("=" * 65)

        # Complete preprocessing and modeling pipeline
        model = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor()
                ),
                (
                    "regressor",
                    regressor
                )
            ]
        )

        # Train model
        model.fit(X_train, y_train)

        print("Training completed!")

        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        # Evaluation
        train_metrics = evaluate(
            y_train,
            y_train_pred
        )

        test_metrics = evaluate(
            y_test,
            y_test_pred
        )

        print("\nTRAINING METRICS")

        for key, value in train_metrics.items():
            print(f"{key}: {value:.4f}")

        print("\nTESTING METRICS")

        for key, value in test_metrics.items():
            print(f"{key}: {value:.4f}")

        print(
            "\nNegative test predictions:",
            int((y_test_pred < 0).sum())
        )

        # Model file name
        file_name = name.lower().replace(" ", "_")

        # Save model
        joblib.dump(
            model,
            MODEL_DIR / f"{file_name}.joblib"
        )

        # Save evaluation metrics
        results = [
            {
                "Model": name,
                "Dataset": "Train",
                **train_metrics
            },
            {
                "Model": name,
                "Dataset": "Test",
                **test_metrics
            }
        ]

        pd.DataFrame(results).to_csv(
            METRIC_DIR / f"{file_name}_metrics.csv",
            index=False
        )

        all_results.extend(results)

        # Save predictions
        predictions = pd.DataFrame({
            "Listing_ID": df.loc[
                X_test.index, "listing_id"
            ].to_numpy(),

            "Actual_Price": y_test.to_numpy(),

            "Predicted_Price": y_test_pred
        })

        predictions["Residual"] = (
            predictions["Actual_Price"]
            - predictions["Predicted_Price"]
        )

        predictions.to_csv(
            METRIC_DIR / f"{file_name}_predictions.csv",
            index=False
        )

        # Save feature importance
        feature_names = model.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        importance = model.named_steps[
            "regressor"
        ].feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        }).sort_values(
            "Importance",
            ascending=False
        )

        importance_df.to_csv(
            METRIC_DIR / f"{file_name}_importance.csv",
            index=False
        )

        print("\nTOP 10 IMPORTANT FEATURES")
        print(
            importance_df.head(10).to_string(
                index=False
            )
        )

        # Feature importance chart
        top_features = importance_df.head(15)

        plt.figure(figsize=(10, 7))

        plt.barh(
            top_features["Feature"][::-1],
            top_features["Importance"][::-1],
            color="#2563EB"
        )

        plt.xlabel("Feature Importance")
        plt.title(f"{name}: Top 15 Features")
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / f"{file_name}_feature_importance.png",
            dpi=300
        )

        plt.close()

        # Save evaluation figures
        save_figures(
            name,
            y_test,
            y_test_pred
        )

        print("\nMODEL AND RESULTS SAVED!")


    # =========================================
    # 5. COMBINE MODEL RESULTS
    # =========================================

    comparison = pd.DataFrame(all_results)

    baseline_path = (
        METRIC_DIR / "linear_regression_metrics.csv"
    )

    if baseline_path.exists():

        baseline = pd.read_csv(baseline_path)

        comparison = pd.concat(
            [baseline, comparison],
            ignore_index=True
        )

    comparison.to_csv(
        METRIC_DIR / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    print("\n" + "=" * 65)
    print("ADVANCED MODEL TRAINING COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":

    train_advanced_models()
