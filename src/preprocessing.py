
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder


# =============================================
# 1. CONFIGURATION
# =============================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "cleaned" / "bds_model_input.csv"

TARGET = "price_billion"

NUMERICAL_FEATURES = [
    "area_m2",
    "bedrooms",
    "toilets"
]

CATEGORICAL_FEATURES = [
    "district",
    "property_type",
    "legal_status"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# =============================================
# 2. LOAD DATA
# =============================================

def load_data(data_path=DATA_PATH):
    """Load and validate the modeling dataset."""

    df = pd.read_csv(data_path)

    # Chi su dung tin rao ban Nha Tot
    df = df[df["source"] == "nhatot.com"].copy()

    # Loai bo ban ghi trung ma tin
    df = df.drop_duplicates(
        subset=["source", "listing_id"]
    )

    # Chuan hoa kieu du lieu so
    for col in NUMERICAL_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df[NUMERICAL_FEATURES + [TARGET]] = (
        df[NUMERICAL_FEATURES + [TARGET]]
        .replace([np.inf, -np.inf], np.nan)
    )

    # Chuan hoa bien phan loai
    for col in CATEGORICAL_FEATURES:
        values = df[col].astype("string").str.strip()

        if col == "legal_status":
            values = values.str.replace(
                r"\.0$", "", regex=True
            )

        values = values.replace("", pd.NA)
        df[col] = values.astype(object)
        df[col] = df[col].where(
            df[col].notna(), np.nan
        )

    # Loai bo gia va dien tich khong hop le
    df = df[
        (df[TARGET] > 0) &
        (df["area_m2"] > 0)
    ].copy()

    return df.reset_index(drop=True)


# =============================================
# 3. FEATURE ENGINEERING
# =============================================

def prepare_features(df):
    """Separate features and target."""

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    return X, y


# =============================================
# 4. NUMERICAL PIPELINE
# =============================================

def build_preprocessor():
    """Build a reusable preprocessing pipeline."""

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # =========================================
    # 5. CATEGORICAL PIPELINE
    # =========================================

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    # =========================================
    # 6. COLUMN TRANSFORMER
    # =========================================

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )

    return preprocessor


# =============================================
# 7. TEST PREPROCESSING CONFIGURATION
# =============================================

if __name__ == "__main__":

    print("=" * 60)
    print("STEP 04 - DATA PREPROCESSING")
    print("=" * 60)

    df = load_data()

    X, y = prepare_features(df)

    preprocessor = build_preprocessor()

    print("\nDATASET SHAPE:", df.shape)

    print("\nNUMERICAL FEATURES:")
    print(NUMERICAL_FEATURES)

    print("\nCATEGORICAL FEATURES:")
    print(CATEGORICAL_FEATURES)

    print("\nTARGET:", TARGET)

    print("\nX SHAPE:", X.shape)
    print("Y SHAPE:", y.shape)

    print("\nMISSING VALUES BEFORE IMPUTATION:")
    print(X.isna().sum())

    print("\nSAMPLE FEATURES:")
    print(X.head())

    print("\nPREPROCESSING PIPELINE:")
    print(preprocessor)

    print("\n" + "=" * 60)
    print("PREPROCESSING CONFIGURATION READY!")
    print("=" * 60)
