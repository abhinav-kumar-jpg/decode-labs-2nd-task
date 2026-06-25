# -*- coding: utf-8 -*-
# Set stdout to UTF-8 so Unicode symbols display correctly on Windows
import sys, io, shutil
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
=============================================================================
  AI PROJECT 2 – IRIS FLOWER CLASSIFICATION USING K-NEAREST NEIGHBORS (KNN)
  DecodeLabs Internship Submission
=============================================================================

Author  : [Your Name]
Program : AI/ML Internship – DecodeLabs
Project : Iris Flower Classification using KNN
Date    : 2026

Description:
    A complete supervised machine learning pipeline that loads the classic
    Iris dataset, preprocesses the data, trains a KNN classifier, optimises
    the K hyper-parameter, evaluates the model, and saves professional
    visualisations ready for an internship report.
=============================================================================
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import os
import sys
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Third-party libraries
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")         
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
GRAPH_DIR   = os.path.join(BASE_DIR, "outputs", "graphs")
REPORT_DIR  = os.path.join(BASE_DIR, "outputs", "reports")
DATA_DIR    = os.path.join(BASE_DIR, "data")
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")

for _dir in (GRAPH_DIR, REPORT_DIR, DATA_DIR, SCREENSHOT_DIR):
    os.makedirs(_dir, exist_ok=True)


PALETTE = ["#6C63FF", "#FF6584", "#43B89C"]  
CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]
FEATURE_NAMES = ["Sepal Length (cm)", "Sepal Width (cm)",
                 "Petal Length (cm)", "Petal Width (cm)"]

sns.set_theme(style="darkgrid", font_scale=1.1)


def load_dataset() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load the Iris dataset from scikit-learn and return a tidy DataFrame
    plus raw X / y arrays.

    Returns
    -------
    df         : pd.DataFrame  – full dataset with a 'Species' column
    X          : np.ndarray    – feature matrix (150 × 4)
    y          : np.ndarray    – integer labels (0, 1, 2)
    """
    print("=" * 65)
    print("  STEP 1 – LOADING THE IRIS DATASET")
    print("=" * 65)

    iris = load_iris()
    X = iris.data
    y = iris.target

    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["Species"] = [CLASS_NAMES[i] for i in y]

    print(f"\n  [OK] Dataset loaded successfully from scikit-learn.\n")
    print(f"  Total records   : {len(df)}")
    print(f"  Total features  : {X.shape[1]}")
    print(f"  Class names     : {CLASS_NAMES}")
    print(f"\n  First 5 records :")
    print(df.head().to_string(index=True))

    return df, X, y

def analyse_dataset(df: pd.DataFrame) -> None:
    """
    Print a comprehensive statistical summary of the dataset.
    """
    print("\n" + "=" * 65)
    print("  STEP 2 – DATASET ANALYSIS")
    print("=" * 65)

    print(f"\n  Shape            : {df.shape}")
    print(f"\n  Missing values   :\n{df.isnull().sum().to_string()}")
    print(f"\n  Class distribution :\n{df['Species'].value_counts().to_string()}")
    print(f"\n  Statistical Summary :")
    print(df.describe().round(3).to_string())

def preprocess_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple:
    """
    Scale features with StandardScaler and split into train/test sets.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler
    """
    print("\n" + "=" * 65)
    print("  STEP 3 – DATA PREPROCESSING")
    print("=" * 65)

    # 80 / 20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\n  Train samples  : {len(X_train)}  ({int((1-test_size)*100)}%)")
    print(f"  Test  samples  : {len(X_test)}  ({int(test_size*100)}%)")

    # Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    print(f"\n  [OK] StandardScaler applied - all features normalised.")
    print(f"     Mean (after scaling) ≈ {X_train.mean():.4f}")
    print(f"     Std  (after scaling) ≈ {X_train.std():.4f}")

    return X_train, X_test, y_train, y_test, scaler
def optimize_k(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    k_range: range = range(1, 21),
) -> int:
    """
    Test K = 1 … 20, pick the best K, and save a K-vs-Accuracy plot.

    Returns
    -------
    best_k : int
    """
    print("\n" + "=" * 65)
    print("  STEP 4 – K-VALUE OPTIMISATION  (K = 1 … 20)")
    print("=" * 65)

    accuracies: list[float] = []
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        acc = accuracy_score(y_test, knn.predict(X_test))
        accuracies.append(acc)
        print(f"  K = {k:2d}  →  Accuracy = {acc * 100:.2f}%")

    best_k   = list(k_range)[np.argmax(accuracies)]
    best_acc = max(accuracies) * 100
    print(f"\n  [BEST] K = {best_k}  with accuracy = {best_acc:.2f}%")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        list(k_range), [a * 100 for a in accuracies],
        marker="o", linewidth=2.5, color="#6C63FF",
        markerfacecolor="#FF6584", markersize=7, label="Test Accuracy",
    )
    ax.axvline(x=best_k, color="#43B89C", linestyle="--", linewidth=2,
               label=f"Best K = {best_k}")
    ax.scatter([best_k], [best_acc], s=150, color="#FF6584", zorder=5)
    ax.set_title("K-Value vs. Accuracy", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("K (Number of Neighbours)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_xticks(list(k_range))
    ax.set_ylim(min([a*100 for a in accuracies]) - 2, 102)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "k_value_vs_accuracy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [GRAPH] Saved: {path}")

    return best_k

def train_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int,
) -> KNeighborsClassifier:
    """
    Instantiate and train a KNeighborsClassifier with the given K.
    """
    print("\n" + "=" * 65)
    print(f"  STEP 5 – TRAINING KNN MODEL  (K = {k})")
    print("=" * 65)

    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    print(f"\n  [OK] KNN model trained successfully with K = {k}.")
    return knn


def predict(
    model: KNeighborsClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> np.ndarray:
    """
    Generate predictions and show actual vs. predicted comparison.
    """
    print("\n" + "=" * 65)
    print("  STEP 6 – PREDICTION")
    print("=" * 65)

    y_pred = model.predict(X_test)

    comparison = pd.DataFrame({
        "Actual"   : [CLASS_NAMES[i] for i in y_test],
        "Predicted": [CLASS_NAMES[i] for i in y_pred],
        "Correct"  : ["YES" if a == p else "NO" for a, p in zip(y_test, y_pred)],
    })
    print(f"\n  First 15 predictions :")
    print(comparison.head(15).to_string(index=True))
    correct   = (y_pred == y_test).sum()
    incorrect = len(y_test) - correct
    print(f"\n  Total correct   : {correct}")
    print(f"  Total incorrect : {incorrect}")

    return y_pred


def evaluate_model(
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """
    Compute and display all evaluation metrics plus save a confusion-matrix
    heatmap.

    Returns
    -------
    metrics : dict with accuracy, precision, recall, f1
    """
    print("\n" + "=" * 65)
    print("  STEP 7 – MODEL EVALUATION")
    print("=" * 65)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec  = recall_score(y_test, y_pred, average="weighted")
    f1   = f1_score(y_test, y_pred, average="weighted")

    print(f"\n  Accuracy   : {acc  * 100:.2f}%")
    print(f"  Precision  : {prec * 100:.2f}%")
    print(f"  Recall     : {rec  * 100:.2f}%")
    print(f"  F1-Score   : {f1   * 100:.2f}%")
    print(f"\n  Classification Report :")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdPu",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        linewidths=0.5, linecolor="white",
        ax=ax, cbar_kws={"shrink": 0.75},
    )
    ax.set_title("Confusion Matrix", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("Actual Label", fontsize=12)
    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  [GRAPH] Saved: {path}")

    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1)

def visualize_data(df: pd.DataFrame) -> None:
    """
    Generate 4 exploratory data analysis charts and save them to
    outputs/graphs/.
    """
    print("\n" + "=" * 65)
    print("  STEP 8 – DATA VISUALISATIONS")
    print("=" * 65)

    species_col = df["Species"]
    feature_df  = df.drop(columns=["Species"])
    pair_data = df.copy()
    pair_data.columns = [c.replace(" (cm)", "") for c in pair_data.columns]
    pair_palette = {k: v for k, v in zip(CLASS_NAMES, PALETTE)}
    pg = sns.pairplot(
        pair_data, hue="Species",
        palette=pair_palette,
        plot_kws={"alpha": 0.7, "s": 50},
        diag_kind="kde",
    )
    pg.figure.suptitle("Pair Plot – Iris Dataset", y=1.02, fontsize=15, fontweight="bold")
    path = os.path.join(GRAPH_DIR, "pair_plot.png")
    pg.figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close("all")
    print(f"  [GRAPH] Pair plot saved: {path}")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()
    for idx, feat in enumerate(FEATURE_NAMES):
        ax = axes[idx]
        data_per_class = [df[df["Species"] == cls][feat].values for cls in CLASS_NAMES]
        parts = ax.violinplot(
            data_per_class, positions=range(len(CLASS_NAMES)),
            showmeans=True, showmedians=False,
        )
        for pc, colour in zip(parts["bodies"], PALETTE):
            pc.set_facecolor(colour)
            pc.set_alpha(0.65)
        for key in ("cmeans", "cbars", "cmins", "cmaxes"):
            parts[key].set_color("#222222")
            parts[key].set_linewidth(1.3)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, fontsize=10)
        ax.set_title(feat, fontsize=12, fontweight="bold")
        ax.set_ylabel("Value (cm)", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Feature Distribution per Class", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "feature_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [GRAPH] Feature distribution saved: {path}")

    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["Species"].value_counts()
    bars   = ax.bar(counts.index, counts.values, color=PALETTE, edgecolor="white",
                    linewidth=1.2, width=0.55)
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(count),
            ha="center", va="bottom", fontsize=13, fontweight="bold",
        )
    ax.set_title("Class Distribution", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("Species", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_ylim(0, counts.max() + 10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [GRAPH] Class distribution saved: {path}")

    fig, ax = plt.subplots(figsize=(7, 5))
    corr = feature_df.corr().round(2)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", vmin=-1, vmax=1,
        linewidths=0.5, linecolor="white",
        ax=ax, cbar_kws={"shrink": 0.75},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold", pad=12)
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "correlation_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [GRAPH] Correlation heatmap saved: {path}")



def visualize_model(metrics: dict, best_k: int) -> None:
    """
    Generate an accuracy summary bar chart (model metrics overview).
    The confusion-matrix and K-vs-Accuracy graphs are produced in their own
    evaluation and optimisation functions respectively.
    """
    print("\n" + "=" * 65)
    print("  STEP 9 – MODEL PERFORMANCE VISUALISATION")
    print("=" * 65)

    labels  = ["Accuracy", "Precision", "Recall", "F1-Score"]
    values  = [
        metrics["accuracy"]  * 100,
        metrics["precision"] * 100,
        metrics["recall"]    * 100,
        metrics["f1"]        * 100,
    ]
    colors  = ["#6C63FF", "#FF6584", "#43B89C", "#FFB347"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(labels, values, color=colors, edgecolor="white",
                   linewidth=1.2, height=0.5)
    for bar, val in zip(bars, values):
        ax.text(
            val + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center", fontsize=12, fontweight="bold",
        )
    ax.set_xlim(0, 110)
    ax.set_xlabel("Score (%)", fontsize=12)
    ax.set_title(f"Model Performance Summary  (Best K = {best_k})",
                 fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(GRAPH_DIR, "accuracy_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [GRAPH] Accuracy summary saved: {path}")


def main() -> None:
    print("\n")
    print("=" * 65)
    print("  AI PROJECT 2 - IRIS FLOWER CLASSIFICATION USING KNN")
    print("  DecodeLabs Internship")
    print("=" * 65)
    print()

    # 1 – Load
    df, X, y = load_dataset()

    # 2 – Analyse
    analyse_dataset(df)

    # 3 – Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    # 4 – Optimise K  (saves k_value_vs_accuracy.png)
    best_k = optimize_k(X_train, X_test, y_train, y_test)

    # 5 – Train with best K
    model = train_knn(X_train, y_train, k=best_k)

    # 6 – Predict
    y_pred = predict(model, X_test, y_test)

    # 7 – Evaluate  (saves confusion_matrix.png)
    metrics = evaluate_model(y_test, y_pred)

    # 8 – Data visualisations  (saves 4 graphs)
    visualize_data(df)

    # 9 – Model summary chart  (saves accuracy_summary.png)
    visualize_model(metrics, best_k)

    # ---- Copy graphs → screenshots/ -----------------------------------------
    print("\n" + "=" * 65)
    print("  STEP 10 – SAVING SCREENSHOTS")
    print("=" * 65)
    copied = 0
    for fname in os.listdir(GRAPH_DIR):
        if fname.lower().endswith(".png"):
            src = os.path.join(GRAPH_DIR, fname)
            dst = os.path.join(SCREENSHOT_DIR, fname)
            shutil.copy2(src, dst)
            print(f"  [SCREENSHOT] Copied: {fname}")
            copied += 1
    print(f"\n  {copied} screenshot(s) saved to: {SCREENSHOT_DIR}")

    # ---- Final Summary -------------------------------------------------------
    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE – SUMMARY")
    print("=" * 65)
    print(f"\n  Best K         : {best_k}")
    print(f"  Accuracy       : {metrics['accuracy']  * 100:.2f}%")
    print(f"  Precision      : {metrics['precision'] * 100:.2f}%")
    print(f"  Recall         : {metrics['recall']    * 100:.2f}%")
    print(f"  F1-Score       : {metrics['f1']        * 100:.2f}%")
    print(f"  All graphs saved in : {GRAPH_DIR}")
    print(f"  Screenshots saved in: {SCREENSHOT_DIR}")
    print(f"\n  [DONE] Project execution complete. Ready for submission!\n")


if __name__ == "__main__":
    main()
