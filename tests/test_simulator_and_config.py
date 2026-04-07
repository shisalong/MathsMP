"""
Tests for simulator (email_builder) and config/data_loader.
"""

import numpy as np

# ── Email Builder ─────────────────────────────────────────────────────────────


class TestEmailBuilder:
    def test_plain_spam_type_header(self):
        from simulator.email_builder import build_plain_spam

        msg = build_plain_spam()
        assert msg["X-Email-Type"] == "plain_spam"

    def test_plain_ham_type_header(self):
        from simulator.email_builder import build_plain_ham

        msg = build_plain_ham()
        assert msg["X-Email-Type"] == "plain_ham"

    def test_html_spam_type_header(self):
        from simulator.email_builder import build_html_spam

        msg = build_html_spam()
        assert msg["X-Email-Type"] == "html_spam"

    def test_image_spam_type_header(self):
        from simulator.email_builder import build_image_spam

        msg = build_image_spam()
        assert msg["X-Email-Type"] == "image_spam"

    def test_image_spam_has_attachment(self):
        from simulator.email_builder import build_image_spam

        msg = build_image_spam()
        payloads = msg.get_payload()
        assert len(payloads) >= 2  # text + image

    def test_burst_spam_count(self):
        from simulator.email_builder import build_burst_spam

        emails = build_burst_spam(count=10)
        assert len(emails) == 10

    def test_batch_1000_count(self):
        from simulator.email_builder import build_batch_1000

        emails = build_batch_1000()
        assert len(emails) == 1000

    def test_batch_1000_mixed_types(self):
        from simulator.email_builder import build_batch_1000

        emails = build_batch_1000()
        types = {msg["X-Email-Type"] for msg in emails}
        assert "plain_spam" in types
        assert "plain_ham" in types

    def test_all_emails_have_from_to(self):
        from simulator.email_builder import build_plain_ham, build_plain_spam

        for builder in [build_plain_spam, build_plain_ham]:
            msg = builder()
            assert msg["From"] is not None
            assert msg["To"] is not None

    def test_synthetic_image_created(self, tmp_path):
        from simulator.email_builder import _generate_synthetic_image

        path = _generate_synthetic_image("WIN FREE MONEY", filename="test_img.png")
        assert path.exists()
        assert path.suffix == ".png"

    def test_get_email_type(self):
        from simulator.email_builder import build_plain_spam, get_email_type

        msg = build_plain_spam()
        assert get_email_type(msg) == "plain_spam"


# ── Config ────────────────────────────────────────────────────────────────────


class TestConfig:
    def test_compute_backend_valid(self):
        from config.settings import COMPUTE_BACKEND

        assert COMPUTE_BACKEND in ("numba", "numpy")

    def test_paths_exist(self):
        from config.settings import DATA_DIR, PROCESSED_DIR, RAW_DIR, SYNTHETIC_DIR

        assert DATA_DIR.exists()
        assert RAW_DIR.exists()
        assert PROCESSED_DIR.exists()
        assert SYNTHETIC_DIR.exists()

    def test_smtp_defaults(self):
        from config.settings import SMTP_HOST, SMTP_PORT

        assert SMTP_HOST == "localhost"
        assert SMTP_PORT == 1025

    def test_tfidf_features_positive(self):
        from config.settings import TFIDF_MAX_FEATURES

        assert TFIDF_MAX_FEATURES > 0

    def test_pca_components_positive(self):
        from config.settings import PCA_N_COMPONENTS

        assert PCA_N_COMPONENTS > 0

    def test_laplace_threshold_positive(self):
        from config.settings import LAPLACE_BURST_THRESHOLD

        assert LAPLACE_BURST_THRESHOLD > 0

    def test_least_squares_threshold_in_range(self):
        from config.settings import LEAST_SQUARES_THRESHOLD

        assert 0.0 < LEAST_SQUARES_THRESHOLD < 1.0


# ── Data Loader ───────────────────────────────────────────────────────────────


class TestDataLoader:
    def test_demo_data_shape(self):
        from dashboard.data_loader import load_demo_data

        X, y = load_demo_data(n_samples=100)
        assert X.shape == (100, 500)
        assert y.shape == (100,)

    def test_demo_data_dtype(self):
        from dashboard.data_loader import load_demo_data

        X, _y = load_demo_data(n_samples=50)
        assert X.dtype == np.float32

    def test_demo_labels_binary(self):
        from dashboard.data_loader import load_demo_data

        _, y = load_demo_data(n_samples=100)
        assert set(y).issubset({0, 1})

    def test_demo_data_reproducible(self):
        from dashboard.data_loader import load_demo_data

        X1, y1 = load_demo_data(n_samples=50, seed=42)
        X2, y2 = load_demo_data(n_samples=50, seed=42)
        assert np.array_equal(X1, X2)
        assert np.array_equal(y1, y2)

    def test_demo_data_different_seeds(self):
        from dashboard.data_loader import load_demo_data

        X1, _ = load_demo_data(n_samples=50, seed=1)
        X2, _ = load_demo_data(n_samples=50, seed=2)
        assert not np.array_equal(X1, X2)

    def test_demo_has_both_classes(self):
        from dashboard.data_loader import load_demo_data

        _, y = load_demo_data(n_samples=200)
        assert 0 in y and 1 in y
