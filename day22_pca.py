
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


def load_data():
    digits = load_digits()
    return digits.data, digits.target


def build_model(n_components=None):
    if n_components is None:
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000)
        )

    return make_pipeline(
        StandardScaler(),
        PCA(n_components=n_components),
        LogisticRegression(max_iter=2000)
    )


def evaluate(model, X_test, y_test, name):
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    print(f"\n===== {name} =====")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-macro: {f1:.4f}")

    return accuracy, f1


def main():
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # So sánh các số chiều bằng Cross-validation
    results = []

    for n_components in [2, 5, 10, 20, 30, 40]:
        model = build_model(n_components)

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro"
        )

        results.append({
            "n_components": n_components,
            "cv_f1": scores.mean(),
            "cv_std": scores.std()
        })

    results_df = pd.DataFrame(results)

    print("===== PCA CROSS-VALIDATION =====")
    print(results_df.round(4).to_string(index=False))

    # Chọn số chiều theo CV, không dùng test
    best_row = results_df.loc[
        results_df["cv_f1"].idxmax()
    ]

    best_k = int(best_row["n_components"])

    print("\nBest number of components:", best_k)

    # Huấn luyện lại trên toàn bộ train
    pca_model = build_model(best_k)
    pca_model.fit(X_train, y_train)

    # Mô hình cơ sở không dùng PCA
    baseline = build_model()
    baseline.fit(X_train, y_train)

    evaluate(
        baseline, X_test, y_test,
        "BASELINE - 64 FEATURES"
    )

    evaluate(
        pca_model, X_test, y_test,
        f"PCA - {best_k} COMPONENTS"
    )

    # Xem lượng phương sai mô hình PCA giữ lại
    pca = pca_model.named_steps["pca"]

    retained_variance = pca.explained_variance_ratio_.sum()

    print(
        "\nExplained variance retained:",
        round(retained_variance, 4)
    )

    # Biểu đồ CV F1 theo số thành phần PCA
    plt.figure(figsize=(7, 4))

    plt.errorbar(
        results_df["n_components"],
        results_df["cv_f1"],
        yerr=results_df["cv_std"],
        marker="o",
        capsize=4
    )

    plt.xlabel("Number of PCA components")
    plt.ylabel("CV F1-macro")
    plt.title("PCA Dimensions vs Model Performance")
    plt.grid(alpha=0.3)
    plt.show()


if __name__ == "__main__":
    main()
