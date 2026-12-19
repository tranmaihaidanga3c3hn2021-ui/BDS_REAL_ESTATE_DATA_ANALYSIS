
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from preprocessing import (
    load_data,
    prepare_features,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES
)

from split_data import split_dataset


# =============================================
# 1. CONFIGURATION
# =============================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.joblib"

INFO_PATH = ROOT / "models" / "best_model_info.json"

PRICE_THRESHOLD = 10.0


# =============================================
# 2. LOAD TRAINED MODEL
# =============================================

def load_model():
    """Load trained pipeline and model metadata."""

    model = joblib.load(MODEL_PATH)

    with open(
        INFO_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        info = json.load(f)

    
    expected = info.get("dataset_sha256")
    data_path = ROOT / "data/cleaned/bds_model_input.csv"

    raw_data = data_path.read_bytes()
    normalized_data = raw_data.replace(b"\r\n", b"\n")

    valid_hashes = {
        hashlib.sha256(raw_data).hexdigest()
    }

    original_hash = "df0dd9291fb11cb807300c9280be65ff2c653d6fd4c96de710399f4a3142be93"
    normalized_hash = "eb4358f92556f2d8beed59b3a683563d7082754ee15ee83860be6c887005dccf"

    if hashlib.sha256(normalized_data).hexdigest() == normalized_hash:
        valid_hashes.add(original_hash)

    if expected and expected not in valid_hashes:
        raise ValueError(
            "Dữ liệu Bài 4 đã thay đổi. Chạy lại các script "
            "huấn luyện trước khi mở Dashboard."
        )
    model = joblib.load(MODEL_PATH)
    return model, info


# =============================================
# 3. GET AVAILABLE CATEGORIES
# =============================================

def get_model_options(model):
    """Get categorical values learned during training."""

    encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    return {
        col: categories.tolist()
        for col, categories in zip(
            CATEGORICAL_FEATURES,
            encoder.categories_
        )
    }


# =============================================
# 4. VALIDATE USER INPUT
# =============================================

def validate_input(features, model):
    """Validate and normalize property information."""

    clean = {}

    for col in FEATURES:
        if col not in features:
            raise ValueError(
                f"Missing input field: {col}"
            )

    # Validate numerical features
    for col in NUMERICAL_FEATURES:

        value = features[col]

        if pd.isna(value) or value == "":

            if col == "area_m2":
                raise ValueError(
                    "Area is required."
                )

            clean[col] = np.nan
            continue

        value = float(value)

        if not np.isfinite(value):
            raise ValueError(
                f"Invalid value: {col}"
            )

        if col == "area_m2" and value <= 0:
            raise ValueError(
                "Area must be greater than zero."
            )

        if col in ["bedrooms", "toilets"]:
            if value < 0 or not value.is_integer():
                raise ValueError(
                    f"Invalid room count: {col}"
                )

        clean[col] = value

    # Validate categorical features
    options = get_model_options(model)

    for col in CATEGORICAL_FEATURES:

        value = features[col]

        if pd.isna(value) or str(value).strip() == "":
            value = "Unknown"
        else:
            value = str(value).strip()

        if col == "legal_status":
            if value.endswith(".0"):
                value = value[:-2]

        if value not in options[col]:
            raise ValueError(
                f"Unsupported category: {col} = {value}"
            )

        clean[col] = value

    return pd.DataFrame(
        [clean],
        columns=FEATURES
    )


# =============================================
# 5. PREDICT PROPERTY PRICE
# =============================================

def predict_price(model, features):
    """Predict asking price in billion VND."""

    input_df = validate_input(
        features,
        model
    )

    prediction = float(
        model.predict(input_df)[0]
    )

    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError(
            "Model returned an invalid price."
        )

    return prediction


# =============================================
# 6. PRICE COMPARISON
# =============================================

def compare_price(asking_price, predicted_price):

    asking_price = float(asking_price)

    if (
        not np.isfinite(asking_price)
        or asking_price <= 0
    ):
        raise ValueError(
            "Asking price must be positive."
        )

    if (
        not np.isfinite(predicted_price)
        or predicted_price <= 0
    ):
        raise ValueError(
            "Predicted price must be positive."
        )

    difference = asking_price - predicted_price

    percentage = (
        difference / predicted_price
    ) * 100

    if percentage > PRICE_THRESHOLD:

        status = "ABOVE_REFERENCE"

        label = "Cao hơn giá tham chiếu"

        advice = (
            "Nên đối chiếu thêm các bất động sản "
            "tương đồng về vị trí, diện tích, "
            "pháp lý và chất lượng công trình."
        )

    elif percentage < -PRICE_THRESHOLD:

        status = "BELOW_REFERENCE"

        label = "Thấp hơn giá tham chiếu"

        advice = (
            "Cần kiểm tra nguyên nhân giá thấp, "
            "đặc biệt là pháp lý, hiện trạng "
            "và quy hoạch."
        )

    else:

        status = "NEAR_REFERENCE"

        label = "Gần giá tham chiếu"

        advice = (
            "Mức giá nằm trong ngưỡng so sánh "
            "thử nghiệm. Nên tiếp tục đối chiếu "
            "với các tin rao tương đồng."
        )

    return {
        "asking_price": asking_price,
        "predicted_price": predicted_price,
        "difference": difference,
        "difference_percent": percentage,
        "status": status,
        "label": label,
        "advice": advice
    }


# =============================================
# 7. COMPLETE DECISION ENGINE
# =============================================

def analyze_property(
    model,
    info,
    features,
    asking_price=None
):
    """Generate prediction and advisory results."""

    predicted_price = predict_price(
        model,
        features
    )

    area = float(
        features["area_m2"]
    )

    mae = float(
        info["test_metrics"]["MAE"]
    )

    result = {
        "model_name": info["model_name"],

        "predicted_price_billion":
            predicted_price,

        "predicted_price_per_m2_million":
            predicted_price * 1000 / area,

        "model_test_mae": mae,

        "model_test_rmse":
            info["test_metrics"]["RMSE"],

        "model_test_r2":
            info["test_metrics"]["R2"],

        "data_stage":
            info.get("data_stage", "Unknown"),

        "disclaimer": (
            "Kết quả là giá chào bán tham chiếu "
            "ước tính từ dữ liệu huấn luyện, "
            "không phải giá giao dịch thực tế "
            "hoặc chứng thư thẩm định giá."
        )
    }

    if asking_price is not None:

        comparison = compare_price(
            asking_price,
            predicted_price
        )

        result.update(comparison)

        result["asking_price_per_m2_million"] = (
            float(asking_price) * 1000 / area
        )

        if abs(comparison["difference"]) < mae:

            result["warning"] = (
                "Chênh lệch nhỏ hơn MAE Test. "
                "Không đủ căn cứ để khẳng định "
                "bất động sản đang rẻ hay đắt."
            )

        else:

            result["warning"] = (
                "Chênh lệch vượt MAE Test, "
                "nhưng vẫn cần kiểm chứng bằng "
                "dữ liệu thị trường thực tế."
            )

    return result


# =============================================
# 8. TEST DECISION ENGINE
# =============================================

if __name__ == "__main__":

    print("=" * 65)
    print("STEP 09 - DECISION ENGINE")
    print("=" * 65)

    # Load selected model
    model, info = load_model()

    print("\n1. MODEL INFORMATION")
    print("Model:", info["model_name"])

    print("\n2. AVAILABLE CATEGORIES")

    options = get_model_options(model)

    for key, values in options.items():
        print(key, ":", values)

    # Select the first test record
    df = load_data()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    sample = X_test.iloc[0].to_dict()

    asking_price = float(
        y_test.iloc[0]
    )

    print("\n3. SAMPLE PROPERTY")

    for key, value in sample.items():
        print(f"{key}: {value}")

    print(
        f"Asking price: {asking_price:.4f} billion"
    )

    # Run complete decision engine
    result = analyze_property(
        model,
        info,
        sample,
        asking_price
    )

    print("\n4. PREDICTION RESULT")

    for key, value in result.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n" + "=" * 65)
    print("DECISION ENGINE COMPLETED!")
    print("=" * 65)
