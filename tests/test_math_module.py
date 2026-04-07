"""
Tests for math_module — all 5 COs.
"""

import numpy as np
import pytest

# ── CO1: PDE Image Denoising ──────────────────────────────────────────────────


class TestCO1PDE:
    def test_run_generates_synthetic_image_if_none(self):
        from math_module.co1_pde_image import run

        result = run(iterations=3)
        assert result is not None

    def test_result_shapes_match(self):
        from math_module.co1_pde_image import run

        result = run(iterations=3)
        assert result.original.shape == result.denoised.shape
        assert result.original.ndim == 3  # H x W x 3

    def test_convergence_length_matches_iterations(self):
        from math_module.co1_pde_image import run

        result = run(iterations=5)
        assert len(result.convergence) == 5

    def test_convergence_values_are_non_negative(self):
        from math_module.co1_pde_image import run

        result = run(iterations=5)
        assert all(v >= 0 for v in result.convergence)

    def test_denoised_pixel_range(self):
        from math_module.co1_pde_image import run

        result = run(iterations=3)
        assert result.denoised.min() >= 0
        assert result.denoised.max() <= 255

    def test_plot_returns_figure(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.figure

        from math_module.co1_pde_image import plot_pde_result, run

        result = run(iterations=3)
        fig = plot_pde_result(result)
        assert isinstance(fig, matplotlib.figure.Figure)


# ── CO2: Linear Transformation ────────────────────────────────────────────────


class TestCO2LinearTransform:
    def test_output_shape(self, small_feature_matrix):
        from math_module.co2_linear_transform import run

        result = run(small_feature_matrix)
        N = small_feature_matrix.shape[0]
        assert result.transformed_vectors.shape[0] == N
        assert result.output_dim == result.transformed_vectors.shape[1]

    def test_input_dim_recorded(self, small_feature_matrix):
        from math_module.co2_linear_transform import run

        result = run(small_feature_matrix)
        assert result.input_dim == small_feature_matrix.shape[1]

    def test_transform_matrix_shape(self, small_feature_matrix):
        from math_module.co2_linear_transform import run

        result = run(small_feature_matrix)
        assert result.transform_matrix.shape[1] == small_feature_matrix.shape[1]

    def test_labels_stored(self, small_feature_matrix, binary_labels):
        from math_module.co2_linear_transform import run

        result = run(small_feature_matrix, labels=binary_labels)
        assert result.labels is not None
        assert len(result.labels) == len(binary_labels)

    def test_orthogonal_transform_preserves_norm(self):
        from math_module.co2_linear_transform import build_orthogonal_transform

        Q = build_orthogonal_transform(10)
        # QᵀQ ≈ I
        product = Q.T @ Q
        assert np.allclose(product, np.eye(10), atol=1e-5)

    def test_plot_returns_figure(self, small_feature_matrix):
        import matplotlib.figure

        from math_module.co2_linear_transform import plot_transform_result, run

        result = run(small_feature_matrix)
        fig = plot_transform_result(result)
        assert isinstance(fig, matplotlib.figure.Figure)


# ── CO3: PCA ──────────────────────────────────────────────────────────────────


class TestCO3PCA:
    def test_reduced_shape(self, small_feature_matrix, binary_labels):
        from math_module.co3_pca import run

        result = run(small_feature_matrix, n_components=10, labels=binary_labels)
        assert result.reduced_matrix.shape == (50, 10)

    def test_cumulative_variance_ends_at_one(self, small_feature_matrix):
        from math_module.co3_pca import run

        result = run(small_feature_matrix, n_components=10)
        assert result.cumulative_variance[-1] <= 1.0 + 1e-6

    def test_cumulative_variance_is_monotonic(self, small_feature_matrix):
        from math_module.co3_pca import run

        result = run(small_feature_matrix, n_components=10)
        diffs = np.diff(result.cumulative_variance)
        assert np.all(diffs >= -1e-9)

    def test_explained_variance_sums_to_cumulative(self, small_feature_matrix):
        from math_module.co3_pca import run

        result = run(small_feature_matrix, n_components=10)
        assert np.allclose(
            np.cumsum(result.explained_variance_ratio),
            result.cumulative_variance,
            atol=1e-6,
        )

    def test_components_are_orthonormal(self, small_feature_matrix):
        from math_module.co3_pca import run

        result = run(small_feature_matrix, n_components=5)
        V = result.components  # (k, d)
        product = V @ V.T
        assert np.allclose(product, np.eye(5), atol=1e-4)

    def test_n_components_capped_at_min_n_d(self):
        from math_module.co3_pca import run

        rng = np.random.default_rng(1)
        X = rng.standard_normal((10, 200)).astype(np.float32)
        result = run(X, n_components=50)
        assert result.n_components <= min(10, 200, 50)

    def test_plot_returns_figure(self, small_feature_matrix, binary_labels):
        import matplotlib.figure

        from math_module.co3_pca import plot_pca_result, run

        result = run(small_feature_matrix, n_components=5, labels=binary_labels)
        fig = plot_pca_result(result)
        assert isinstance(fig, matplotlib.figure.Figure)


# ── CO4: Laplace Transform ────────────────────────────────────────────────────


class TestCO4Laplace:
    def test_burst_detected_on_burst_simulation(self):
        from math_module.co4_laplace import run

        result = run(simulate_burst=True)
        assert result.burst_detected is True

    def test_normal_traffic_no_burst(self):
        from math_module.co4_laplace import analyze_arrivals

        result = analyze_arrivals(simulate_normal=True)
        assert result.burst_detected is False

    def test_laplace_transform_length_matches_s_values(self):
        from math_module.co4_laplace import run

        result = run(simulate_burst=True)
        assert len(result.laplace_transform) == len(result.s_values)

    def test_laplace_values_are_non_negative(self):
        from math_module.co4_laplace import run

        result = run(simulate_burst=True)
        assert np.all(result.laplace_transform >= 0)

    def test_custom_timestamps(self):
        from math_module.co4_laplace import analyze_arrivals

        ts = np.array([0.0, 0.1, 0.2, 10.0, 20.0])
        result = analyze_arrivals(timestamps=ts)
        assert result.timestamps is not None
        assert result.burst_rate >= 0

    def test_arrival_tracker_records(self):
        from math_module.co4_laplace import ArrivalTracker

        tracker = ArrivalTracker(window_seconds=60)
        tracker.record(t=0.0)
        tracker.record(t=1.0)
        ts = tracker.get_timestamps()
        assert len(ts) == 2

    def test_plot_returns_figure(self):
        import matplotlib.figure

        from math_module.co4_laplace import plot_laplace_result, run

        result = run(simulate_burst=True)
        fig = plot_laplace_result(result)
        assert isinstance(fig, matplotlib.figure.Figure)


# ── CO5: Least Squares ────────────────────────────────────────────────────────


class TestCO5LeastSquares:
    def test_accuracy_is_valid_probability(self, train_test_split):
        from math_module.co5_least_squares import run

        X_tr, y_tr, X_te, y_te = train_test_split
        result = run(X_tr, y_tr, X_te, y_te)
        assert 0.0 <= result.accuracy <= 1.0

    def test_weights_shape(self, train_test_split):
        from math_module.co5_least_squares import run

        X_tr, y_tr, X_te, y_te = train_test_split
        result = run(X_tr, y_tr, X_te, y_te)
        assert result.weights.shape == (X_tr.shape[1],)

    def test_confusion_matrix_shape(self, train_test_split):
        from math_module.co5_least_squares import run

        X_tr, y_tr, X_te, y_te = train_test_split
        result = run(X_tr, y_tr, X_te, y_te)
        assert result.confusion.shape == (2, 2)

    def test_confusion_matrix_sums_to_n_test(self, train_test_split):
        from math_module.co5_least_squares import run

        X_tr, y_tr, X_te, y_te = train_test_split
        result = run(X_tr, y_tr, X_te, y_te)
        assert result.confusion.sum() == len(y_te)

    def test_residuals_length(self, train_test_split):
        from math_module.co5_least_squares import run

        X_tr, y_tr, X_te, y_te = train_test_split
        result = run(X_tr, y_tr, X_te, y_te)
        assert len(result.residuals) == len(y_te)

    def test_predictions_in_0_1(self, train_test_split):
        from math_module.co5_least_squares import LeastSquaresClassifier

        X_tr, y_tr, X_te, _y_te = train_test_split
        clf = LeastSquaresClassifier()
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert np.all(proba >= 0) and np.all(proba <= 1)

    def test_predict_returns_binary(self, train_test_split):
        from math_module.co5_least_squares import LeastSquaresClassifier

        X_tr, y_tr, X_te, _y_te = train_test_split
        clf = LeastSquaresClassifier()
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert set(preds).issubset({0, 1})

    def test_unfitted_raises(self, small_feature_matrix):
        from math_module.co5_least_squares import LeastSquaresClassifier

        clf = LeastSquaresClassifier()
        with pytest.raises(RuntimeError):
            clf.predict_proba(small_feature_matrix)

    def test_plot_returns_figure(self, train_test_split):
        import matplotlib.figure

        from math_module.co5_least_squares import plot_least_squares_result, run

        X_tr, y_tr, X_te, y_te = train_test_split
        result = run(X_tr, y_tr, X_te, y_te)
        fig = plot_least_squares_result(result)
        assert isinstance(fig, matplotlib.figure.Figure)
