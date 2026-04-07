"""
Classifier Aggregator — combines outputs from Math CO5 (least squares score)
and Math CO4 (Laplace burst flag) into a final spam/ham decision.
This is the final stage of the pipeline before dashboard display.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClassificationResult:
    email_id: str
    spam_probability: float
    label: str  # "spam" or "ham"
    confidence: float
    burst_flag: bool = False
    co_outputs: dict = field(default_factory=dict)  # per-CO intermediate results

    @property
    def is_spam(self) -> bool:
        return self.label == "spam"

    def summary(self) -> str:
        burst = " [BURST ALERT]" if self.burst_flag else ""
        return (
            f"[{self.label.upper()}] {self.email_id} "
            f"| prob={self.spam_probability:.3f} "
            f"| conf={self.confidence:.3f}{burst}"
        )


class SpamClassifier:
    """
    Aggregates outputs from all math module COs into a final decision.
    Weights can be tuned — least squares score is primary signal.
    """

    def __init__(
        self,
        ls_weight: float = 0.8,
        burst_weight: float = 0.2,
        threshold: float = 0.5,
    ):
        self.ls_weight = ls_weight
        self.burst_weight = burst_weight
        self.threshold = threshold

    def classify(
        self,
        email_id: str,
        ls_score: float,
        burst_flag: bool = False,
        co_outputs: dict | None = None,
    ) -> ClassificationResult:
        """
        ls_score: output from CO5 least squares (0.0 = ham, 1.0 = spam)
        burst_flag: output from CO4 Laplace burst detection
        """
        burst_contribution = self.burst_weight if burst_flag else 0.0
        spam_prob = np.clip(self.ls_weight * ls_score + burst_contribution, 0.0, 1.0)
        label = "spam" if spam_prob >= self.threshold else "ham"
        confidence = abs(spam_prob - 0.5) * 2  # 0 = uncertain, 1 = certain

        return ClassificationResult(
            email_id=email_id,
            spam_probability=float(spam_prob),
            label=label,
            confidence=float(confidence),
            burst_flag=burst_flag,
            co_outputs=co_outputs or {},
        )

    def classify_batch(
        self,
        email_ids: list[str],
        ls_scores: np.ndarray,
        burst_flags: list[bool] | None = None,
    ) -> list[ClassificationResult]:
        if burst_flags is None:
            burst_flags = [False] * len(email_ids)
        return [
            self.classify(eid, float(score), burst)
            for eid, score, burst in zip(email_ids, ls_scores, burst_flags, strict=False)
        ]


# ── Shared singleton ───────────────────────────────────────────────────────────
_classifier: SpamClassifier | None = None


def get_classifier() -> SpamClassifier:
    global _classifier
    if _classifier is None:
        _classifier = SpamClassifier()
    return _classifier
