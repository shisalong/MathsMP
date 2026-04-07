"""
Tests for pipeline — preprocessor, feature_extractor, classifier.
"""

import typing
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import numpy as np
import pytest

# ── Preprocessor ──────────────────────────────────────────────────────────────


class TestPreprocessor:
    def _make_plain_email(self, subject: str, body: str) -> MIMEMultipart:
        msg = MIMEMultipart("mixed")
        msg["Subject"] = subject
        msg["From"] = "test@local"
        msg["To"] = "inbox@local"
        msg.attach(MIMEText(body, "plain"))
        return msg

    def _make_html_email(self, subject: str, html: str) -> MIMEMultipart:
        msg = MIMEMultipart("mixed")
        msg["Subject"] = subject
        msg["From"] = "test@local"
        msg["To"] = "inbox@local"
        msg.attach(MIMEText(html, "html"))
        return msg

    def test_plain_email_tokens_non_empty(self):
        from pipeline.preprocessor import preprocess

        msg = self._make_plain_email("Win a prize", "Click here to claim your free reward now")
        result = preprocess(msg, "e001")
        assert len(result.tokens) > 0

    def test_subject_included_in_body_text(self):
        from pipeline.preprocessor import preprocess

        msg = self._make_plain_email("Unique subject xyz", "body text")
        result = preprocess(msg, "e001")
        assert "unique" in result.body_text.lower() or "xyz" in result.body_text.lower()

    def test_html_stripped(self):
        from pipeline.preprocessor import preprocess

        msg = self._make_html_email("Test", "<h1>Hello</h1><p>World</p>")
        result = preprocess(msg, "e002")
        assert "<h1>" not in result.body_text
        assert "Hello" in result.body_text or "World" in result.body_text

    def test_links_extracted_from_html(self):
        from pipeline.preprocessor import preprocess

        html = '<a href="http://spam.com/click">click</a>'
        msg = self._make_html_email("Test", html)
        result = preprocess(msg, "e003")
        assert any("spam.com" in link for link in result.html_links)

    def test_no_image_flag_for_plain(self):
        from pipeline.preprocessor import preprocess

        msg = self._make_plain_email("Test", "plain text")
        result = preprocess(msg, "e004")
        assert result.has_image is False

    def test_stopwords_removed(self):
        from pipeline.preprocessor import preprocess

        msg = self._make_plain_email("", "the and or but is are was were")
        result = preprocess(msg, "e005")
        stopwords = {"the", "and", "or", "but", "is", "are", "was", "were"}
        assert not any(t in stopwords for t in result.tokens)

    def test_url_normalized(self):
        from pipeline.preprocessor import preprocess

        msg = self._make_plain_email("", "visit http://example.com for details")
        result = preprocess(msg, "e006")
        assert "url" in result.tokens

    def test_email_address_normalized(self):
        from pipeline.preprocessor import preprocess

        msg = self._make_plain_email("", "contact user@example.com today")
        result = preprocess(msg, "e007")
        assert "email" in result.tokens

    def test_preprocess_text_convenience(self):
        from pipeline.preprocessor import preprocess_text

        result = preprocess_text("Win free money now click here", "doc_0")
        assert result.id == "doc_0"
        assert len(result.tokens) > 0

    def test_raw_length_recorded(self):
        from pipeline.preprocessor import preprocess

        msg = self._make_plain_email("Test", "some body text")
        result = preprocess(msg, "e008")
        assert result.raw_length > 0


# ── Feature Extractor ─────────────────────────────────────────────────────────


class TestFeatureExtractor:
    TEXTS: typing.ClassVar = [
        "win free money click now",
        "hello how are you doing today",
        "claim your prize limited offer",
        "meeting tomorrow at three pm",
        "urgent action required account suspended",
    ]

    def _make_fe(self):
        """FeatureExtractor with min_df=1 — needed for small test corpus."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        from pipeline.feature_extractor import FeatureExtractor

        fe = FeatureExtractor(max_features=50)
        fe.vectorizer = TfidfVectorizer(
            max_features=50, ngram_range=(1, 2), min_df=1, sublinear_tf=True
        )
        return fe

    def test_fit_transform_shape(self):
        fe = self._make_fe()
        X = fe.fit_transform(self.TEXTS)
        assert X.shape[0] == 5
        assert X.shape[1] <= 50

    def test_transform_without_fit_raises(self):
        from pipeline.feature_extractor import FeatureExtractor

        fe = FeatureExtractor(max_features=50)
        with pytest.raises(RuntimeError):
            fe.transform(self.TEXTS)

    def test_output_dtype_float32(self):
        fe = self._make_fe()
        X = fe.fit_transform(self.TEXTS)
        assert X.dtype == np.float32

    def test_vocab_size_positive_after_fit(self):
        fe = self._make_fe()
        fe.fit(self.TEXTS)
        assert fe.vocab_size > 0

    def test_transform_consistent_shape(self):
        fe = self._make_fe()
        fe.fit(self.TEXTS)
        X1 = fe.transform(self.TEXTS[:2])
        X2 = fe.transform(self.TEXTS[2:4])
        assert X1.shape[1] == X2.shape[1]

    def test_feature_names_list(self):
        fe = self._make_fe()
        fe.fit(self.TEXTS)
        names = fe.feature_names
        assert isinstance(names, list)
        assert len(names) == fe.vocab_size

    def test_singleton_returns_same_instance(self):
        from pipeline.feature_extractor import get_extractor

        a = get_extractor()
        b = get_extractor()
        assert a is b


# ── Classifier ────────────────────────────────────────────────────────────────


class TestClassifier:
    def test_spam_above_threshold(self):
        from pipeline.classifier import SpamClassifier

        clf = SpamClassifier(threshold=0.5)
        result = clf.classify("e1", ls_score=0.9)
        assert result.label == "spam"
        assert result.is_spam is True

    def test_ham_below_threshold(self):
        from pipeline.classifier import SpamClassifier

        clf = SpamClassifier(threshold=0.5)
        result = clf.classify("e1", ls_score=0.1)
        assert result.label == "ham"
        assert result.is_spam is False

    def test_burst_flag_increases_probability(self):
        from pipeline.classifier import SpamClassifier

        clf = SpamClassifier(ls_weight=0.8, burst_weight=0.2)
        r_no_burst = clf.classify("e1", ls_score=0.3, burst_flag=False)
        r_burst = clf.classify("e1", ls_score=0.3, burst_flag=True)
        assert r_burst.spam_probability > r_no_burst.spam_probability

    def test_probability_clipped_to_0_1(self):
        from pipeline.classifier import SpamClassifier

        clf = SpamClassifier(ls_weight=0.8, burst_weight=0.2)
        result = clf.classify("e1", ls_score=1.0, burst_flag=True)
        assert 0.0 <= result.spam_probability <= 1.0

    def test_confidence_range(self):
        from pipeline.classifier import SpamClassifier

        clf = SpamClassifier()
        result = clf.classify("e1", ls_score=0.5)
        assert 0.0 <= result.confidence <= 1.0

    def test_batch_classify_length(self):
        from pipeline.classifier import SpamClassifier

        clf = SpamClassifier()
        scores = np.array([0.1, 0.9, 0.4, 0.7])
        results = clf.classify_batch(["e1", "e2", "e3", "e4"], scores)
        assert len(results) == 4

    def test_batch_classify_labels(self):
        from pipeline.classifier import SpamClassifier

        clf = SpamClassifier(threshold=0.5)
        scores = np.array([0.1, 0.9])
        results = clf.classify_batch(["e1", "e2"], scores)
        assert results[0].label == "ham"
        assert results[1].label == "spam"

    def test_summary_string(self):
        from pipeline.classifier import SpamClassifier

        clf = SpamClassifier()
        result = clf.classify("e1", ls_score=0.8)
        summary = result.summary()
        assert "e1" in summary
        assert "SPAM" in summary or "HAM" in summary

    def test_singleton_returns_same_instance(self):
        from pipeline.classifier import get_classifier

        a = get_classifier()
        b = get_classifier()
        assert a is b
