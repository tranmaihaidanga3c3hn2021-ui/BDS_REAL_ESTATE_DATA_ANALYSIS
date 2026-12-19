
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import (
    load_data,
    prepare_features,
    build_preprocessor
)

from split_data import split_dataset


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


# =============================================
# 2. EVALUATION FUNCTION
# =============================================

def evaluate(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# =============================================
# 3. TRAIN LINEAR REGRESSION
# =============================================

def train_linear_regression():

    print("=" * 65)
    print("STEP 06 - LINEAR REGRESSION")
    print("=" * 65)

    # Load dataset
    df = load_data()

    # Prepare features and target
    X, y = prepare_features(df)

    # Train/Test split
    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print("\n1. DATASET INFORMATION")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Build complete ML pipeline
    model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "regressor",
                LinearRegression()
            )
        ]
    )

    print("\n2. MODEL TRAINING")

    model.fit(X_train, y_train)

    print("Training completed!")

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Evaluate model
    train_metrics = evaluate(
        y_train, y_train_pred
    )

    test_metrics = evaluate(
        y_test, y_test_pred
    )

    print("\n3. TRAINING METRICS")

    for name, value in train_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\n4. TESTING METRICS")

    for name, value in test_metrics.items():
        print(f"{name}: {value:.4f}")

    print(
        "\nNegative test predictions:",
        int((y_test_pred < 0).sum())
    )

    # Save trained model
    model_path = (
        MODEL_DIR / "linear_regression.joblib"
    )

    joblib.dump(model, model_path)

    print("\n5. MODEL SAVED")
    print(model_path)

    # Save evaluation metrics
    results = pd.DataFrame([
        {
            "Model": "Linear Regression",
            "Dataset": "Train",
            **train_metrics
        },
        {
            "Model": "Linear Regression",
            "Dataset": "Test",
            **test_metrics
        }
    ])

    results.to_csv(
        METRIC_DIR / "linear_regression_metrics.csv",
        index=False
    )

    # Save predictions
    predictions = pd.DataFrame({
        "Actual_Price": y_test.to_numpy(),
        "Predicted_Price": y_test_pred
    })

    predictions["Residual"] = (
        predictions["Actual_Price"]
        - predictions["Predicted_Price"]
    )

    predictions.to_csv(
        METRIC_DIR / "linear_regression_predictions.csv",
        index=False
    )

    print("\n6. SAMPLE PREDICTIONS")
    print(predictions.head(10).round(4))

    # =========================================
    # 4. ACTUAL VS PREDICTED CHART
    # =========================================

    plt.figure(figsize=(9, 7))

    plt.scatter(
        y_test,
        y_test_pred,
        alpha=0.5,
        color="#2563EB",
        edgecolors="none"
    )

    min_value = min(
        y_test.min(),
        y_test_pred.min()
    )

    max_value = max(
        y_test.max(),
        y_test_pred.max()
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        color="red",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Price (Billion VND)")
    plt.ylabel("Predicted Price (Billion VND)")
    plt.title("Linear Regression: Actual vs Predicted")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "linear_actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # =========================================
    # 5. RESIDUAL PLOT
    # =========================================

    residuals = y_test.to_numpy() - y_test_pred

    plt.figure(figsize=(9, 6))

    plt.scatter(
        y_test_pred,
        residuals,
        alpha=0.5,
        color="#7C3AED"
    )

    plt.axhline(
        y=0,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Predicted Price (Billion VND)")
    plt.ylabel("Residual (Billion VND)")
    plt.title("Linear Regression: Residual Analysis")
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "linear_residual_plot.png",
        dpi=300
    )

    plt.close()

    print("\n7. FIGURES SAVED")
    print("linear_actual_vs_predicted.png")
    print("linear_residual_plot.png")

    print("\n" + "=" * 65)
    print("LINEAR REGRESSION COMPLETED!")
    print("=" * 65)

    return model


if __name__ == "__main__":

    train_linear_regression()
