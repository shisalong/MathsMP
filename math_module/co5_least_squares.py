"""
Math CO5 — Least Squares: Spam Classifier
Trains a linear classifier using the least squares method.

Normal Equation: w = (XᵀX)⁻¹Xᵀy
  X: feature matrix (N × d)
  y: label vector (N × 1), spam=1, ham=0
  w: weight vector (d × 1)

Prediction: ŷ = Xw  →  spam if ŷ ≥ 0.5

Least squares minimizes: ||Xw - y||²
Solution via pseudoinverse: w = X⁺y = (XᵀX)⁻¹Xᵀy
"""

from dataclasses import dataclass

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from config.settings import LEAST_SQUARES_THRESHOLD


@dataclass
class LeastSquaresResult:
    weights: np.ndarray  # (d,) weight vector
    bias: float  # intercept term
    train_predictions: np.ndarray  # (N,) predicted probabilities on train set
    train_labels: np.ndarray  # (N,) true labels
    accuracy: float
    confusion: np.ndarray  # 2x2 confusion matrix
    report: str  # sklearn classification report
    residuals: np.ndarray  # (N,) y - ŷ
    n_features: int
    n_samples: int


class LeastSquaresClassifier:
    """
    Spam classifier using the least squares normal equation.
    Explicitly computes w = (XᵀX)⁻¹Xᵀy — no sklearn black box.
    """

    def __init__(self, threshold: float = LEAST_SQUARES_THRESHOLD, regularize: float = 1e-4):
        self.threshold = threshold
        self.regularize = regularize  # ridge regularization: (XᵀX + λI)⁻¹
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LeastSquaresClassifier":
        """
        Solve normal equation: w = (XᵀX + λI)⁻¹Xᵀy
        λI is ridge regularization to handle near-singular XᵀX.
        """
        N, d = X.shape

        # Add bias column (column of ones)
        X_aug = np.hstack([np.ones((N, 1), dtype=X.dtype), X])

        # Normal equation with ridge regularization
        # w = (XᵀX + λI)⁻¹ Xᵀy
        XtX = X_aug.T @ X_aug  # (d+1, d+1)
        XtX_reg = XtX + self.regularize * np.eye(d + 1)  # regularize
        Xty = X_aug.T @ y.astype(np.float32)  # (d+1,)

        w_full = np.linalg.solve(XtX_reg, Xty)  # more stable than inv()

        self.bias = float(w_full[0])
        self.weights = w_full[1:]
        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Classifier not fitted. Call fit() first.")
        raw = X @ self.weights + self.bias
        return np.clip(raw, 0.0, 1.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> LeastSquaresResult:
        proba = self.predict_proba(X)
        preds = (proba >= self.threshold).astype(int)
        accuracy = float(np.mean(preds == y))
        present_labels = sorted(set(y) | set(preds))
        cm = confusion_matrix(y, preds, labels=[0, 1])
        label_names = ["Ham", "Spam"]
        report = classification_report(
            y, preds, labels=present_labels,
            target_names=[label_names[i] for i in present_labels],
            zero_division=0,
        )
        residuals = y.astype(np.float32) - proba

        return LeastSquaresResult(
            weights=self.weights,
            bias=self.bias,
            train_predictions=proba,
            train_labels=y,
            accuracy=accuracy,
            confusion=cm,
            report=report,
            residuals=residuals,
            n_features=X.shape[1],
            n_samples=X.shape[0],
        )


def plot_least_squares_result(result: LeastSquaresResult) -> matplotlib.figure.Figure:
    """3-panel: prediction distribution, confusion matrix, residuals."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        f"CO5: Least Squares Classifier  |  Accuracy: {result.accuracy:.1%}",
        color="#0d9488",
        fontsize=13,
    )

    for ax in axes:
        ax.set_facecolor("#f8f9fa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#e5e7eb")
        ax.tick_params(colors="#6b7280")

    # Panel 1: Prediction score distribution
    spam_scores = result.train_predictions[result.train_labels == 1]
    ham_scores = result.train_predictions[result.train_labels == 0]
    axes[0].hist(ham_scores, bins=30, color="#2563eb", alpha=0.7, label="Ham", density=True)
    axes[0].hist(spam_scores, bins=30, color="#dc2626", alpha=0.7, label="Spam", density=True)
    axes[0].axvline(
        LEAST_SQUARES_THRESHOLD,
        color="#d97706",
        linestyle="--",
        label=f"Threshold={LEAST_SQUARES_THRESHOLD}",
    )
    axes[0].set_title("Prediction Score Distribution", color="#0d9488")
    axes[0].set_xlabel("Predicted Score (ŷ = Xw)", color="#6b7280")
    axes[0].set_ylabel("Density", color="#6b7280")
    axes[0].legend(facecolor="#f8f9fa", labelcolor="#6b7280", fontsize=8)

    # Panel 2: Confusion matrix
    cm = result.confusion
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Confusion Matrix", color="#0d9488")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Ham", "Spam"], color="#6b7280")
    axes[1].set_yticklabels(["Ham", "Spam"], color="#6b7280")
    axes[1].set_xlabel("Predicted", color="#6b7280")
    axes[1].set_ylabel("Actual", color="#6b7280")
    for i in range(2):
        for j in range(2):
            axes[1].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white",
                fontsize=14,
                fontweight="bold",
            )

    # Panel 3: Residuals
    axes[2].scatter(
        range(len(result.residuals)),
        result.residuals,
        c=["#dc2626" if lbl == 1 else "#2563eb" for lbl in result.train_labels],
        alpha=0.3,
        s=5,
    )
    axes[2].axhline(0, color="#d97706", linestyle="--", alpha=0.8)
    axes[2].set_title("Residuals (y - ŷ)", color="#0d9488")
    axes[2].set_xlabel("Sample index", color="#6b7280")
    axes[2].set_ylabel("Residual", color="#6b7280")

    plt.tight_layout()
    return fig


# ── Shared singleton ───────────────────────────────────────────────────────────
_classifier: LeastSquaresClassifier | None = None


def get_classifier() -> LeastSquaresClassifier:
    global _classifier
    if _classifier is None:
        _classifier = LeastSquaresClassifier()
    return _classifier


def run(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
) -> LeastSquaresResult:
    """Entry point for dashboard and pipeline."""
    clf = LeastSquaresClassifier()
    clf.fit(X_train, y_train)
    X_eval = X_test if X_test is not None else X_train
    y_eval = y_test if y_test is not None else y_train
    return clf.evaluate(X_eval, y_eval)
