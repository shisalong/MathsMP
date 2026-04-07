"""
Feature Extractor — TF-IDF vectorization + pytesseract OCR for image emails.
Outputs dense numpy arrays ready for the math pipeline.
"""

import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from config.settings import PROCESSED_DIR, TFIDF_MAX_FEATURES
from pipeline.preprocessor import ProcessedEmail


class FeatureExtractor:
    """
    Fits a TF-IDF vectorizer on training data and transforms emails
    into dense feature vectors for the math pipeline.
    """

    def __init__(self, max_features: int = TFIDF_MAX_FEATURES):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
        self._fitted = False
        self._vocab_size = 0

    def fit(self, texts: list[str]) -> "FeatureExtractor":
        self.vectorizer.fit(texts)
        self._fitted = True
        self._vocab_size = len(self.vectorizer.vocabulary_)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeatureExtractor not fitted. Call fit() first.")
        sparse = self.vectorizer.transform(texts)
        return sparse.toarray().astype(np.float32)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        self.fit(texts)
        return self.transform(texts)

    def transform_email(self, email: ProcessedEmail) -> np.ndarray:
        """Transform a single ProcessedEmail — merges OCR text if image present."""
        text = email.body_text
        if email.has_image and email.image_paths:
            ocr_text = extract_text_from_images(email.image_paths)
            text = f"{text} {ocr_text}".strip()
        return self.transform([text])[0]

    def save(self, path: Path | None = None) -> Path:
        out = path or (PROCESSED_DIR / "tfidf_vectorizer.pkl")
        with open(out, "wb") as f:
            pickle.dump(self.vectorizer, f)
        return out

    def load(self, path: Path | None = None) -> "FeatureExtractor":
        src = path or (PROCESSED_DIR / "tfidf_vectorizer.pkl")
        with open(src, "rb") as f:
            self.vectorizer = pickle.load(f)
        self._fitted = True
        return self

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def feature_names(self) -> list[str]:
        return self.vectorizer.get_feature_names_out().tolist()


def extract_text_from_images(image_paths: list[Path]) -> str:
    """
    OCR text extraction from image attachments using pytesseract.
    Falls back gracefully if tesseract is not installed.
    """
    texts = []
    for path in image_paths:
        if not path.exists():
            continue
        try:
            import pytesseract
            from PIL import Image

            img = Image.open(path)
            text = pytesseract.image_to_string(img, config="--psm 6")
            texts.append(text.strip())
        except ImportError:
            texts.append("[OCR unavailable: pytesseract not installed]")
        except Exception as e:
            texts.append(f"[OCR error: {e}]")
    return " ".join(texts)


# ── Shared singleton ───────────────────────────────────────────────────────────
_extractor: FeatureExtractor | None = None


def get_extractor() -> FeatureExtractor:
    global _extractor
    if _extractor is None:
        _extractor = FeatureExtractor()
    return _extractor
