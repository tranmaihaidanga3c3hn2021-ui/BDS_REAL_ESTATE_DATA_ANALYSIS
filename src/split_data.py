
import numpy as np

from sklearn.model_selection import train_test_split

from preprocessing import (
    load_data,
    prepare_features,
    build_preprocessor
)


# =============================================
# 1. CONFIGURATION
# =============================================

TEST_SIZE = 0.2
RANDOM_STATE = 42


# =============================================
# 2. SPLIT DATASET
# =============================================

def split_dataset(X, y):
    """Split dataset into training and testing sets."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    return X_train, X_test, y_train, y_test


# =============================================
# 3. TEST DATA SPLITTING
# =============================================

if __name__ == "__main__":

    print("=" * 65)
    print("STEP 05 - TRAIN TEST SPLIT")
    print("=" * 65)

    # Load dataset
    df = load_data()

    # Prepare features and target
    X, y = prepare_features(df)

    # Split dataset
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("\n1. ORIGINAL DATASET")
    print("Total samples:", len(X))

    print("\n2. TRAINING SET")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("\n3. TESTING SET")
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    print("\n4. SPLIT RATIO")
    print(f"Training: {len(X_train)/len(X)*100:.2f}%")
    print(f"Testing: {len(X_test)/len(X)*100:.2f}%")

    # Check overlapping indices
    overlap = set(X_train.index) & set(X_test.index)

    print("\n5. DATA LEAKAGE CHECK")
    print("Overlapping indices:", len(overlap))

    assert len(overlap) == 0

    # Compare target distribution
    print("\n6. TARGET STATISTICS")

    print("\nTraining price:")
    print(y_train.describe())

    print("\nTesting price:")
    print(y_test.describe())

    # Build preprocessing pipeline
    preprocessor = build_preprocessor()

    # Learn preprocessing parameters from training data only
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply existing parameters to testing data
    X_test_processed = preprocessor.transform(X_test)

    print("\n7. PROCESSED DATA")

    print("X_train_processed:", X_train_processed.shape)
    print("X_test_processed:", X_test_processed.shape)

    # Convert sparse matrices for inspection
    train_values = (
        X_train_processed.toarray()
        if hasattr(X_train_processed, "toarray")
        else X_train_processed
    )

    test_values = (
        X_test_processed.toarray()
        if hasattr(X_test_processed, "toarray")
        else X_test_processed
    )

    print("\n8. MISSING VALUE CHECK")

    print("Train NaN:", np.isnan(train_values).sum())
    print("Test NaN:", np.isnan(test_values).sum())

    assert np.isfinite(train_values).all()
    assert np.isfinite(test_values).all()

    print("\n9. FEATURE NAMES")

    feature_names = preprocessor.get_feature_names_out()

    print(feature_names)
    print("\nTotal transformed features:", len(feature_names))

    print("\n" + "=" * 65)
    print("TRAIN TEST SPLIT COMPLETED!")
    print("=" * 65)
