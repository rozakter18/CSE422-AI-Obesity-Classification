"""Local-friendly runner for the CSE422 obesity-related classification project.

This script preserves the main workflow of the original Colab-exported project while:
- reading the dataset from a command-line path;
- saving figures and metrics to an output directory;
- making TensorFlow optional through --skip-neural-network.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mode
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CSE422 obesity-related ML project.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/Updated_Obesity_Dataset.csv"),
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory used for metrics and figures.",
    )
    parser.add_argument(
        "--skip-neural-network",
        action="store_true",
        help="Skip TensorFlow/Keras training.",
    )
    return parser.parse_args()


def save_eda(df_raw: pd.DataFrame, numerical_cols: list[str], output_dir: Path) -> None:
    df_raw[numerical_cols].hist(figsize=(18, 14), bins=20)
    plt.suptitle("Numerical Feature Histograms")
    plt.tight_layout()
    plt.savefig(output_dir / "numerical_histograms.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    corr = df_raw[numerical_cols].corr()
    plt.figure(figsize=(11, 8))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Numerical Features")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close()


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[str, object]]:
    df = df.copy()
    df = df.rename(columns={"family_history_with_overweight": "overwight_hist"})

    required = {"Gender", "CH2O", "overwight_hist"}
    missing_required = required.difference(df.columns)
    if missing_required:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_required)}")

    imputer = SimpleImputer(missing_values=np.nan, strategy="most_frequent")
    for column in ["Gender", "CH2O", "overwight_hist"]:
        df[column] = imputer.fit_transform(df[[column]])[:, 0]

    numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
    object_cols = df.select_dtypes(include="object").columns.tolist()

    binary_cols = ["FAVC", "Gender", "SCC", "SMOKE"]
    target_col = "overwight_hist"
    multi_category_cols = [c for c in object_cols if c not in binary_cols + [target_col]]

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded = encoder.fit_transform(df[multi_category_cols])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(multi_category_cols),
        index=df.index,
    )

    encoded_binary = pd.DataFrame(index=df.index)
    label_mappings: dict[str, dict[str, int]] = {}
    for column in binary_cols:
        le = LabelEncoder()
        encoded_binary[column] = le.fit_transform(df[column].astype(str))
        label_mappings[column] = {
            label: int(value) for label, value in zip(le.classes_, le.transform(le.classes_))
        }

    # Preserve an explicit and interpretable target mapping.
    target_map = {"no": 0, "yes": 1}
    target = df[target_col].astype(str).str.lower().map(target_map)
    if target.isna().any():
        unknown = sorted(df.loc[target.isna(), target_col].astype(str).unique())
        raise ValueError(f"Unexpected target labels: {unknown}")

    features = pd.concat([df[numerical_cols], encoded_df, encoded_binary], axis=1)
    scaler = MinMaxScaler()
    features[numerical_cols] = scaler.fit_transform(features[numerical_cols])

    metadata: dict[str, object] = {
        "rows": int(len(df)),
        "feature_count_after_encoding": int(features.shape[1]),
        "numerical_columns": numerical_cols,
        "multi_category_columns": multi_category_cols,
        "binary_label_mappings": label_mappings,
        "target_mapping": target_map,
        "target_distribution": {str(k): int(v) for k, v in target.value_counts().to_dict().items()},
    }
    return features, target.astype(int), metadata


def train_neural_network(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> np.ndarray:
    try:
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Input
        from tensorflow.keras.models import Sequential
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Install requirements.txt or use --skip-neural-network."
        ) from exc

    np.random.seed(42)
    tf.random.set_seed(42)

    model = Sequential(
        [
            Input(shape=(x_train.shape[1],)),
            Dense(64, activation="relu"),
            Dense(32, activation="relu"),
            Dense(8, activation="relu"),
            Dense(8, activation="linear"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=64,
        shuffle=True,
        callbacks=[early_stop],
        verbose=1,
    )
    return model.predict(x_test, verbose=0).ravel()


def evaluate_models(
    y_test: np.ndarray,
    scores: dict[str, np.ndarray],
    output_dir: Path,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    for name, score in scores.items():
        score = np.asarray(score, dtype=float)
        prediction = (score >= 0.5).astype(int)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, prediction),
                "precision": precision_score(y_test, prediction, zero_division=0),
                "recall": recall_score(y_test, prediction, zero_division=0),
                "f1": f1_score(y_test, prediction, zero_division=0),
                "roc_auc": roc_auc_score(y_test, score),
            }
        )

        matrix = confusion_matrix(y_test, prediction)
        plt.figure(figsize=(5, 4))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix: {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_").replace("-", "_")
        plt.savefig(output_dir / f"confusion_matrix_{safe_name}.png", dpi=180, bbox_inches="tight")
        plt.close()

    metrics_df = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False)

    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        plt.figure(figsize=(9, 5))
        sns.barplot(data=metrics_df, x="model", y=metric, hue="model", legend=False)
        plt.ylim(0, 1)
        plt.title(f"Model Comparison: {metric.replace('_', ' ').title()}")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / f"comparison_{metric}.png", dpi=180, bbox_inches="tight")
        plt.close()

    plt.figure(figsize=(8, 6))
    for name, score in scores.items():
        fpr, tpr, _ = roc_curve(y_test, score)
        curve_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={curve_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()

    return metrics_df


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data.resolve()}")

    raw = pd.read_csv(args.data)
    raw_summary = {
        "shape": [int(raw.shape[0]), int(raw.shape[1])],
        "columns": raw.columns.tolist(),
        "missing_values": {str(k): int(v) for k, v in raw.isna().sum().to_dict().items()},
    }
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(raw_summary, indent=2), encoding="utf-8"
    )

    numerical_cols = raw.select_dtypes(include=np.number).columns.tolist()
    save_eda(raw, numerical_cols, args.output_dir)

    x, y, metadata = preprocess(raw)
    (args.output_dir / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    x_train_np = x_train.to_numpy(dtype=np.float32)
    x_test_np = x_test.to_numpy(dtype=np.float32)
    y_train_np = y_train.to_numpy(dtype=np.float32)
    y_test_np = y_test.to_numpy(dtype=np.int32)

    scores: dict[str, np.ndarray] = {}

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(x_train_np, y_train_np)
    scores["KNN"] = knn.predict_proba(x_test_np)[:, 1]

    decision_tree = DecisionTreeClassifier(min_samples_split=10, random_state=42)
    decision_tree.fit(x_train_np, y_train_np)
    scores["Decision Tree"] = decision_tree.predict_proba(x_test_np)[:, 1]

    logistic = LogisticRegression(max_iter=500, random_state=42)
    logistic.fit(x_train_np, y_train_np)
    scores["Logistic Regression"] = logistic.predict_proba(x_test_np)[:, 1]

    naive_bayes = GaussianNB()
    naive_bayes.fit(x_train_np, y_train_np)
    scores["Naive Bayes"] = naive_bayes.predict_proba(x_test_np)[:, 1]

    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    train_clusters = kmeans.fit_predict(x_train_np)
    cluster_mapping: dict[int, int] = {}
    for cluster_id in range(2):
        mask = train_clusters == cluster_id
        if not mask.any():
            cluster_mapping[cluster_id] = int(mode(y_train_np, keepdims=True).mode[0])
        else:
            cluster_mapping[cluster_id] = int(mode(y_train_np[mask], keepdims=True).mode[0])

    test_clusters = kmeans.predict(x_test_np)
    kmeans_labels = np.array([cluster_mapping[int(c)] for c in test_clusters], dtype=float)
    scores["K-Means"] = kmeans_labels

    pca = PCA(n_components=2, random_state=42)
    x_test_2d = pca.fit_transform(x_test_np)
    centers_2d = pca.transform(kmeans.cluster_centers_)
    plt.figure(figsize=(8, 6))
    plt.scatter(x_test_2d[:, 0], x_test_2d[:, 1], c=test_clusters, alpha=0.6, edgecolor="k")
    plt.scatter(centers_2d[:, 0], centers_2d[:, 1], marker="X", s=200, label="Centroids")
    plt.title("K-Means Clusters (PCA Projection)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "kmeans_pca_clusters.png", dpi=180, bbox_inches="tight")
    plt.close()

    if not args.skip_neural_network:
        try:
            scores["Neural Network"] = train_neural_network(
                x_train_np, y_train_np, x_test_np
            )
        except RuntimeError as exc:
            warnings.warn(str(exc))

    metrics = evaluate_models(y_test_np, scores, args.output_dir)
    print("\nModel metrics:\n")
    print(metrics.to_string(index=False))
    print(f"\nOutputs saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
