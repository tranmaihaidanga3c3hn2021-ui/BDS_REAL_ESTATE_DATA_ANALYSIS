
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import (
    Ridge,
    Lasso,
    LinearRegression
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    KFold,
    GridSearchCV
)

from preprocessing import (
    load_data,
    prepare_features,
    build_preprocessor,
    NUMERICAL_FEATURES
)

from split_data import split_dataset
from train_model import evaluate


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"
MODELS = ROOT / "models"

METRICS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

CV = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


def main():

    print("=" * 65)
    print("RIDGE - LASSO - MULTICOLLINEARITY")
    print("=" * 65)

    df = load_data()
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    # ======================================
    # 1. VIF - NUMERICAL FEATURES
    # ======================================

    imputer = SimpleImputer(
        strategy="median"
    )

    numeric = pd.DataFrame(
        imputer.fit_transform(
            X_train[NUMERICAL_FEATURES]
        ),
        columns=NUMERICAL_FEATURES
    )

    vif_results = []

    for col in numeric.columns:

        target = numeric[col]

        others = numeric.drop(
            columns=[col]
        )

        reg = LinearRegression()

        reg.fit(others, target)

        r2 = reg.score(others, target)

        vif = (
            np.inf
            if r2 >= 1
            else 1 / (1 - r2)
        )

        vif_results.append({
            "Feature": col,
            "VIF": vif
        })

    vif_df = pd.DataFrame(vif_results)

    vif_df.to_csv(
        METRICS / "vif_metrics.csv",
        index=False
    )

    print("\nVIF RESULTS")
    print(vif_df.round(4).to_string(index=False))

    # ======================================
    # 2. RIDGE AND LASSO
    # ======================================

    configs = {
        "Ridge Regression": {
            "model": Ridge(solver="lsqr"),
            "alpha": [0.1, 1, 10, 100]
        },

        "Lasso Regression": {
            "model": Lasso(
                max_iter=20000,
                random_state=42
            ),
            "alpha": [0.001, 0.01, 0.1, 1]
        }
    }

    results = []

    for name, config in configs.items():

        print("\nOPTIMIZING:", name)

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
            param_grid={
                "regressor__alpha":
                    config["alpha"]
            },
            cv=CV,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2"
            },
            refit="mae",
            n_jobs=2,
            verbose=1,
            error_score="raise"
        )

        search.fit(X_train, y_train)

        model = search.best_estimator_

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train = evaluate(y_train, train_pred)
        test = evaluate(y_test, test_pred)

        idx = search.best_index_

        row = {
            "Model": name,

            **{
                f"Train_{k}": v
                for k, v in train.items()
            },

            **{
                f"Test_{k}": v
                for k, v in test.items()
            },

            "Negative_Predictions":
                int((test_pred < 0).sum()),

            "CV_MAE":
                -search.best_score_,

            "CV_MAE_STD":
                search.cv_results_[
                    "std_test_mae"
                ][idx],

            "CV_RMSE":
                -search.cv_results_[
                    "mean_test_rmse"
                ][idx],

            "CV_R2":
                search.cv_results_[
                    "mean_test_r2"
                ][idx]
        }

        results.append(row)

        print("Best parameters:", search.best_params_)
        print("CV MAE:", round(row["CV_MAE"], 4))
        print("Test MAE:", round(test["MAE"], 4))
        print("Test RMSE:", round(test["RMSE"], 4))
        print("Test R2:", round(test["R2"], 4))

        filename = name.lower().replace(" ", "_")

        joblib.dump(
            model,
            MODELS / f"{filename}.joblib"
        )

        pd.DataFrame(
            search.cv_results_
        ).to_csv(
            METRICS / f"{filename}_grid_search.csv",
            index=False
        )

    reg_df = pd.DataFrame(results)

    reg_df.to_csv(
        METRICS / "regularization_metrics.csv",
        index=False
    )

    original = pd.read_csv(
        METRICS / "model_comparison_optimized.csv"
    )

    final = pd.concat(
        [original, reg_df],
        ignore_index=True
    ).sort_values("CV_MAE")

    final.to_csv(
        METRICS / "final_model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON - 5 MODELS")
    print("=" * 65)

    print(
        final[[
            "Model",
            "CV_MAE",
            "Test_MAE",
            "Test_RMSE",
            "Test_R2"
        ]].round(4).to_string(index=False)
    )

    print(
        "\nLowest CV MAE:",
        final.iloc[0]["Model"]
    )

    print("\nREGULARIZATION COMPLETED!")


if __name__ == "__main__":
    main()
