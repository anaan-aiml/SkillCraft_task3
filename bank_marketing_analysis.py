"""
Bank Marketing Decision Tree Project

This script performs a complete machine learning workflow for the UCI Bank
Marketing dataset:
1. Loads and cleans the dataset
2. Performs exploratory data analysis
3. Trains and tunes Decision Tree classifiers
4. Evaluates model performance
5. Saves charts, model artifacts, and feature importance outputs
"""

from pathlib import Path
import os
import warnings

import joblib

# Keep Matplotlib cache files inside the project so the script runs cleanly in
# restricted environments where the user home cache directory is not writable.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree


warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="Set2")

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "bank.csv"
CHARTS_DIR = PROJECT_DIR / "charts"
MODELS_DIR = PROJECT_DIR / "models"

CHARTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def save_plot(filename: str) -> None:
    """Save the active Matplotlib figure into the charts directory."""
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the semicolon-delimited Bank Marketing CSV file."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path, sep=";")
    print("\nDataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nLast 5 rows:")
    print(df.tail())
    print("\nColumn data types:")
    print(df.dtypes)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, duplicates, and inconsistent categorical strings."""
    cleaned = df.copy()

    # Normalize column names and text columns for consistent downstream analysis.
    cleaned.columns = cleaned.columns.str.strip().str.lower()
    categorical_cols = cleaned.select_dtypes(include="object").columns
    for col in categorical_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip().str.lower()

    print("\nMissing values before cleaning:")
    print(cleaned.isnull().sum())

    # Replace blank strings with NaN, then impute numeric and categorical values.
    cleaned.replace("", np.nan, inplace=True)
    numeric_cols = cleaned.select_dtypes(include=np.number).columns
    categorical_cols = cleaned.select_dtypes(include="object").columns

    for col in numeric_cols:
        cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in categorical_cols:
        cleaned[col] = cleaned[col].fillna(cleaned[col].mode()[0])

    duplicate_count = cleaned.duplicated().sum()
    cleaned = cleaned.drop_duplicates()

    print(f"\nDuplicate rows removed: {duplicate_count}")
    print("\nMissing values after cleaning:")
    print(cleaned.isnull().sum())

    # Confirm target values are clean and usable.
    expected_target_values = {"yes", "no"}
    target_values = set(cleaned["y"].unique())
    if not target_values.issubset(expected_target_values):
        raise ValueError(f"Unexpected target values found: {target_values}")

    unknown_summary = {
        col: int((cleaned[col] == "unknown").sum())
        for col in categorical_cols
        if (cleaned[col] == "unknown").any()
    }
    print("\nUnknown value counts in categorical columns:")
    print(unknown_summary)

    return cleaned


def create_eda_visualizations(df: pd.DataFrame) -> None:
    """Create and save professional exploratory data analysis charts."""
    plot_df = df.copy()
    plot_df["subscribed"] = plot_df["y"].map({"no": 0, "yes": 1})

    plt.figure(figsize=(10, 6))
    sns.histplot(data=plot_df, x="age", hue="y", bins=30, kde=True, multiple="stack")
    plt.title("Age Distribution by Subscription")
    plt.xlabel("Age")
    plt.ylabel("Number of Customers")
    save_plot("age_distribution.png")

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=plot_df, x="y", y="age")
    plt.title("Age vs Subscription")
    plt.xlabel("Subscribed to Term Deposit")
    plt.ylabel("Age")
    save_plot("age_subscription_boxplot.png")

    plt.figure(figsize=(12, 6))
    sns.countplot(data=plot_df, x="job", hue="y", order=plot_df["job"].value_counts().index)
    plt.title("Job Type and Subscription")
    plt.xlabel("Job Type")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=45, ha="right")
    save_plot("job_subscription.png")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=plot_df, x="marital", hue="y")
    plt.title("Marital Status and Subscription")
    plt.xlabel("Marital Status")
    plt.ylabel("Number of Customers")
    save_plot("marital_subscription.png")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=plot_df, x="education", hue="y", order=["primary", "secondary", "tertiary", "unknown"])
    plt.title("Education and Subscription")
    plt.xlabel("Education")
    plt.ylabel("Number of Customers")
    save_plot("education_subscription.png")

    plt.figure(figsize=(10, 6))
    sns.histplot(data=plot_df, x="balance", hue="y", bins=40, kde=True)
    plt.title("Balance Distribution by Subscription")
    plt.xlabel("Average Yearly Balance")
    plt.ylabel("Number of Customers")
    save_plot("balance_distribution.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=plot_df, x="y", y="balance")
    plt.title("Balance vs Subscription")
    plt.xlabel("Subscribed to Term Deposit")
    plt.ylabel("Average Yearly Balance")
    save_plot("balance_subscription_boxplot.png")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=plot_df, x="contact", hue="y")
    plt.title("Contact Type and Subscription")
    plt.xlabel("Contact Type")
    plt.ylabel("Number of Customers")
    save_plot("contact_subscription.png")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=plot_df, x="poutcome", hue="y", order=["success", "failure", "other", "unknown"])
    plt.title("Previous Campaign Outcome and Subscription")
    plt.xlabel("Previous Campaign Outcome")
    plt.ylabel("Number of Customers")
    save_plot("poutcome_subscription.png")

    subscription_rate_by_job = (
        plot_df.groupby("job")["subscribed"].mean().sort_values(ascending=False).reset_index()
    )
    plt.figure(figsize=(12, 6))
    sns.barplot(data=subscription_rate_by_job, x="job", y="subscribed")
    plt.title("Subscription Rate by Job Type")
    plt.xlabel("Job Type")
    plt.ylabel("Subscription Rate")
    plt.xticks(rotation=45, ha="right")
    save_plot("job_subscription_rate.png")

    numeric_cols = plot_df.select_dtypes(include=np.number).columns
    plt.figure(figsize=(12, 8))
    sns.heatmap(plot_df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Correlation Heatmap")
    save_plot("correlation_heatmap.png")

    pairplot_cols = ["age", "balance", "duration", "campaign", "previous", "subscribed"]
    pair_grid = sns.pairplot(plot_df[pairplot_cols], hue="subscribed", corner=True, diag_kind="hist")
    pair_grid.fig.suptitle("Pairplot of Key Numeric Features", y=1.02)
    pair_grid.savefig(CHARTS_DIR / "numeric_pairplot.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    target_counts = plot_df["y"].value_counts()
    plt.figure(figsize=(6, 5))
    sns.barplot(x=target_counts.index, y=target_counts.values)
    plt.title("Target Class Distribution")
    plt.xlabel("Subscribed to Term Deposit")
    plt.ylabel("Number of Customers")
    save_plot("target_distribution.png")


def build_modeling_pipeline(X: pd.DataFrame, criterion: str = "gini", max_depth: int | None = None) -> Pipeline:
    """Create a preprocessing and Decision Tree modeling pipeline."""
    categorical_features = X.select_dtypes(include="object").columns.tolist()
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("numeric", "passthrough", numeric_features),
        ]
    )

    model = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        random_state=42,
        class_weight="balanced",
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def get_feature_names(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return transformed feature names from the fitted preprocessing pipeline."""
    categorical_features = X.select_dtypes(include="object").columns.tolist()
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["categorical"]
    encoded_names = encoder.get_feature_names_out(categorical_features)
    return np.concatenate([encoded_names, np.array(numeric_features)])


def train_evaluate_model(df: pd.DataFrame) -> None:
    """Train, tune, evaluate, visualize, and save the Decision Tree model."""
    modeling_df = df.copy()
    modeling_df["y"] = modeling_df["y"].map({"no": 0, "yes": 1})

    X = modeling_df.drop(columns=["y"])
    y = modeling_df["y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nTraining set shape:", X_train.shape)
    print("Testing set shape:", X_test.shape)

    criteria_results = []
    for criterion in ["gini", "entropy"]:
        baseline_pipeline = build_modeling_pipeline(X_train, criterion=criterion, max_depth=5)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(baseline_pipeline, X_train, y_train, cv=cv, scoring="f1")
        criteria_results.append(
            {
                "criterion": criterion,
                "mean_cv_f1": cv_scores.mean(),
                "std_cv_f1": cv_scores.std(),
            }
        )

    criteria_df = pd.DataFrame(criteria_results).sort_values("mean_cv_f1", ascending=False)
    criteria_df.to_csv(MODELS_DIR / "criterion_comparison.csv", index=False)
    print("\nGini vs Entropy cross-validation comparison:")
    print(criteria_df)

    pipeline = build_modeling_pipeline(X_train)
    param_grid = {
        "model__criterion": ["gini", "entropy"],
        "model__max_depth": [3, 4, 5, 6, 8, 10, None],
        "model__min_samples_split": [2, 10, 25, 50],
        "model__min_samples_leaf": [1, 5, 10, 20],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=1,
        verbose=0,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["No", "Yes"])
    cm = confusion_matrix(y_test, y_pred)

    print("\nBest hyperparameters:")
    print(grid_search.best_params_)
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nClassification report:")
    print(report)

    metrics = {
        "best_params": grid_search.best_params_,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "classification_report": report,
    }
    joblib.dump(best_model, MODELS_DIR / "decision_tree_model.pkl")
    joblib.dump(metrics, MODELS_DIR / "model_metrics.pkl")

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_plot("confusion_matrix.png")

    feature_names = get_feature_names(best_model, X_train)
    importances = best_model.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=importance_df.head(20), x="importance", y="feature")
    plt.title("Top 20 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    save_plot("feature_importance.png")

    tree_model = best_model.named_steps["model"]
    plt.figure(figsize=(26, 14))
    plot_tree(
        tree_model,
        feature_names=feature_names,
        class_names=["No", "Yes"],
        filled=True,
        rounded=True,
        max_depth=4,
        fontsize=8,
    )
    plt.title("Decision Tree Visualization - First 4 Levels")
    save_plot("decision_tree.png")

    prediction_examples = X_test.head(5).copy()
    prediction_examples["actual_subscription"] = y_test.head(5).map({0: "no", 1: "yes"}).values
    prediction_examples["predicted_subscription"] = best_model.predict(X_test.head(5))
    prediction_examples["predicted_subscription"] = prediction_examples["predicted_subscription"].map({0: "no", 1: "yes"})
    prediction_examples["yes_probability"] = best_model.predict_proba(X_test.head(5))[:, 1]
    prediction_examples.to_csv(MODELS_DIR / "prediction_examples.csv", index=False)

    print("\nTop 10 most important features:")
    print(importance_df.head(10))
    print("\nPrediction examples saved to models/prediction_examples.csv")


def main() -> None:
    """Run the full Bank Marketing machine learning project."""
    df = load_dataset(DATA_PATH)
    cleaned_df = clean_dataset(df)
    cleaned_df.to_csv(PROJECT_DIR / "data" / "bank_cleaned.csv", index=False)

    create_eda_visualizations(cleaned_df)
    train_evaluate_model(cleaned_df)

    print("\nProject run completed successfully.")
    print(f"Charts saved in: {CHARTS_DIR}")
    print(f"Model artifacts saved in: {MODELS_DIR}")


if __name__ == "__main__":
    main()
