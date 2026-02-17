import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


# =============================
# 1) IMPORT DATASET
# =============================
DATA_PATH = "Airbnb_Data.csv"
MAX_TRAINING_ROWS = 5000

def load_data(path: str) -> pd.DataFrame:
    """Load dataset from CSV."""
    df = pd.read_csv(path)
    print("Dataset loaded successfully.")
    print(f"Shape: {df.shape}")
    return df


df_raw = load_data(DATA_PATH)
print("\nColumns:")
print(df_raw.columns.tolist())


# =============================
# 2) DATA CLEANING
# =============================
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic cleaning suitable for Airbnb price analysis."""
    df = df.copy()

    # Drop duplicates
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"\nRemoved duplicates: {before - after}")

    # Standardize column names
    df.columns = [col.strip().lower() for col in df.columns]

    # Convert target from log scale to actual price (if present)
    if "log_price" in df.columns:
        df["price"] = np.exp(df["log_price"])

    # Parse known date columns
    date_cols = ["first_review", "last_review", "host_since"]
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Convert likely numeric columns
    numeric_cols = [
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "number_of_reviews",
        "review_scores_rating",
        "latitude",
        "longitude",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Convert host_response_rate from percentage string to float
    if "host_response_rate" in df.columns:
        df["host_response_rate"] = (
            df["host_response_rate"]
            .astype(str)
            .str.replace("%", "", regex=False)
            .replace("nan", np.nan)
        )
        df["host_response_rate"] = pd.to_numeric(df["host_response_rate"], errors="coerce")

    # Fill missing values
    for col in df.select_dtypes(include=["number"]).columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include=["object", "category"]).columns:
        mode_val = df[col].mode(dropna=True)
        if not mode_val.empty:
            df[col] = df[col].fillna(mode_val.iloc[0])

    # Handle boolean-like columns if they exist
    bool_like_cols = [
        "cleaning_fee",
        "host_has_profile_pic",
        "host_identity_verified",
        "instant_bookable",
    ]
    mapping = {"t": 1, "f": 0, "true": 1, "false": 0, "yes": 1, "no": 0}
    for col in bool_like_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .map(mapping)
                .fillna(0)
                .astype(int)
            )

    print("Cleaning complete.")
    print(f"Cleaned shape: {df.shape}")
    return df


df_clean = clean_data(df_raw)


# =============================
# 3) PRICE PREDICTING
# =============================
def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Build preprocessing for numeric and categorical data."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def evaluate_model(model_name: str, estimator: Pipeline, X_train, y_train, X_test, y_test):
    """Train and evaluate a model."""
    estimator.fit(X_train, y_train)
    best_estimator = estimator
    best_params = {}

    preds = best_estimator.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Best_Params": best_params,
        "Estimator": best_estimator,
    }


def rank_feature_effects(estimator: Pipeline) -> pd.DataFrame:
    """Rank transformed features by model impact in descending order."""
    preprocessor = estimator.named_steps["preprocessor"]
    model = estimator.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        raw_scores = model.feature_importances_
    elif hasattr(model, "coef_"):
        raw_scores = np.ravel(model.coef_)
    else:
        raise ValueError("Selected model does not expose feature importance or coefficients.")

    effects_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Impact": np.abs(raw_scores),
        }
    )
    effects_df["Feature"] = (
        effects_df["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )
    effects_df = effects_df.sort_values("Impact", ascending=False).reset_index(drop=True)
    return effects_df


def price_predicting(df: pd.DataFrame) -> None:
    """Run 5 regression models and compare results."""
    model_df = df.copy()

    # Feature set kept practical for mixed-type Airbnb listing data
    target_col = "price"
    numeric_features = [
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "number_of_reviews",
        "review_scores_rating",
        "host_response_rate",
        "latitude",
        "longitude",
        "cleaning_fee",
        "instant_bookable",
        "host_identity_verified",
        "host_has_profile_pic",
    ]
    categorical_features = [
        "property_type",
        "room_type",
        "bed_type",
        "cancellation_policy",
        "city",
    ]

    selected_cols = [c for c in numeric_features + categorical_features + [target_col] if c in model_df.columns]
    model_df = model_df[selected_cols].dropna()

    if len(model_df) > MAX_TRAINING_ROWS:
        model_df = model_df.sample(n=MAX_TRAINING_ROWS, random_state=42)
        print(f"Using sampled rows for faster training: {len(model_df)}")

    X = model_df.drop(columns=[target_col])
    y = model_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(
        numeric_features=[c for c in numeric_features if c in X.columns],
        categorical_features=[c for c in categorical_features if c in X.columns],
    )

    model_configs = [
        (
            "LinearRegression",
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", LinearRegression()),
                ]
            ),
        ),
        (
            "Ridge",
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", Ridge(alpha=1.0, random_state=42)),
                ]
            ),
        ),
        (
            "Lasso",
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", Lasso(alpha=0.001, random_state=42, max_iter=5000)),
                ]
            ),
        ),
        (
            "RandomForestRegressor",
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", RandomForestRegressor(
                        n_estimators=120,
                        max_depth=20,
                        min_samples_split=2,
                        random_state=42,
                        n_jobs=-1,
                    )),
                ]
            ),
        ),
        (
            "GradientBoostingRegressor",
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", GradientBoostingRegressor(
                        n_estimators=150,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=42,
                    )),
                ]
            ),
        ),
    ]

    results = []
    for model_name, estimator in model_configs:
        print(f"\nTraining: {model_name}")
        result = evaluate_model(
            model_name=model_name,
            estimator=estimator,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
        results.append(result)

    results_df = pd.DataFrame(results).drop(columns=["Estimator"])
    results_df = results_df.sort_values("RMSE").reset_index(drop=True)

    print("\n--- Model Comparison (Lower RMSE is better) ---")
    print(results_df.to_string(index=False))
    comparison_path = "model_comparison_results.csv"
    results_df.to_csv(comparison_path, index=False)
    print(f"\nSaved model comparison to: {comparison_path}")

    best_row = results_df.iloc[0]
    best_model_name = best_row["Model"]
    print(f"\nBest model based on RMSE: {best_model_name}")

    best_estimator = next(item["Estimator"] for item in results if item["Model"] == best_model_name)
    feature_ranking_df = rank_feature_effects(best_estimator)
    print("\n--- Feature Impact Ranking (Descending) ---")
    print(feature_ranking_df.to_string(index=False))

    ranking_path = "feature_impact_ranking.csv"
    feature_ranking_df.to_csv(ranking_path, index=False)
    print(f"\nSaved full feature ranking to: {ranking_path}")


price_predicting(df_clean)
