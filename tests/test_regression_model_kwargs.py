import numpy as np
import pandas as pd
import pytest
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression

from cleanlab.regression.learn import CleanLearning


def _regression_data():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(30, 3))
    targets = features @ np.array([0.8, -2, 1.1]) + rng.normal(scale=0.4, size=30)
    targets[::9] += 5
    return features, targets


@pytest.mark.parametrize("coarse_search_range", [[0.15], [0.05, 0.15, 0.25]])
@pytest.mark.parametrize("fine_search_size", [0, 1, 3])
def test_model_kwargs_used_throughout_outlier_fraction_search(
    coarse_search_range, fine_search_size
):
    features, targets = _regression_data()
    kwargs = {"sample_weight": 10.0}
    weighted = CleanLearning(model=KernelRidge(alpha=20), cv_n_folds=3, n_boot=0, seed=31)
    actual = weighted.find_label_issues(
        features,
        targets,
        model_kwargs=kwargs,
        uncertainty=1.0,
        coarse_search_range=coarse_search_range,
        fine_search_size=fine_search_size,
    )

    # A constant sample weight of ten is equivalent to dividing ridge alpha by ten.
    reference = CleanLearning(model=KernelRidge(alpha=2), cv_n_folds=3, n_boot=0, seed=31)
    expected = reference.find_label_issues(
        features,
        targets,
        uncertainty=1.0,
        coarse_search_range=coarse_search_range,
        fine_search_size=fine_search_size,
    )

    assert weighted.k == reference.k
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)
    assert kwargs == {"sample_weight": 10.0}


@pytest.mark.parametrize("include_aleatoric", [False, True])
def test_model_kwargs_used_during_uncertainty_estimation(include_aleatoric):
    features, targets = _regression_data()
    settings = dict(
        cv_n_folds=3, n_boot=2, include_aleatoric_uncertainty=include_aleatoric, seed=31
    )
    weighted = CleanLearning(model=KernelRidge(alpha=20), **settings)
    actual = weighted.find_label_issues(
        features, targets, model_kwargs={"sample_weight": 10.0}, coarse_search_range=[0.0]
    )

    reference = CleanLearning(model=KernelRidge(alpha=2), **settings)
    expected = reference.find_label_issues(features, targets, coarse_search_range=[0.0])

    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", ["get_epistemic_uncertainty", "get_aleatoric_uncertainty"])
def test_public_uncertainty_methods_accept_model_kwargs(method):
    features, targets = _regression_data()
    weighted = CleanLearning(model=KernelRidge(alpha=20), cv_n_folds=3, n_boot=2, seed=31)
    actual = getattr(weighted, method)(features, targets, model_kwargs={"sample_weight": 10.0})

    reference = CleanLearning(model=KernelRidge(alpha=2), cv_n_folds=3, n_boot=2, seed=31)
    expected = getattr(reference, method)(features, targets)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


class LegacyUncertaintyCleanLearning(CleanLearning):
    def get_epistemic_uncertainty(self, X, y, predictions=None):
        self.epistemic_called = True
        return super().get_epistemic_uncertainty(X, y, predictions)

    def get_aleatoric_uncertainty(self, X, residual):
        self.aleatoric_called = True
        return super().get_aleatoric_uncertainty(X, residual)


@pytest.mark.parametrize("fit_options", [{}, {"model_kwargs": None}, {"model_kwargs": {}}])
@pytest.mark.parametrize("include_aleatoric", [False, True])
def test_empty_model_kwargs_preserve_legacy_uncertainty_overrides(fit_options, include_aleatoric):
    features, targets = _regression_data()
    settings = dict(
        cv_n_folds=3, n_boot=2, include_aleatoric_uncertainty=include_aleatoric, seed=31
    )
    legacy = LegacyUncertaintyCleanLearning(model=KernelRidge(alpha=2), **settings)
    actual = legacy.find_label_issues(features, targets, coarse_search_range=[0.0], **fit_options)

    reference = CleanLearning(model=KernelRidge(alpha=2), **settings)
    expected = reference.find_label_issues(features, targets, coarse_search_range=[0.0])

    assert legacy.epistemic_called
    assert getattr(legacy, "aleatoric_called", False) == include_aleatoric
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.fixture
def recorded_weight_fits(monkeypatch):
    fits = []
    original_fit = LinearRegression.fit

    def record_fit(self, X, y, sample_weight=None):
        rows = np.asarray(X)[:, 0].astype(int)
        fits.append((rows, np.asarray(sample_weight).copy()))
        return original_fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(LinearRegression, "fit", record_fit)
    return fits


def _row_weight_data(kind):
    rows = np.arange(30)
    features = np.column_stack((rows, np.sin(rows)))
    targets = np.cos(rows)
    weights = (rows + 1.0) ** 2 + 0.5
    if kind == "list":
        supplied = weights.tolist()
    elif kind == "series":
        supplied = pd.Series(weights, index=np.arange(100, 130)[::-1])
    else:
        supplied = weights.copy()
    return features, targets, weights, supplied


@pytest.mark.parametrize("kind", ["array", "list", "series"])
@pytest.mark.parametrize("method", ["get_epistemic_uncertainty", "get_aleatoric_uncertainty"])
def test_public_uncertainty_sample_weight_rows(method, kind, recorded_weight_fits):
    features, targets, weights, supplied = _row_weight_data(kind)
    kwargs = {"sample_weight": supplied}
    learner = CleanLearning(model=LinearRegression(), cv_n_folds=3, n_boot=2, seed=0)

    getattr(learner, method)(features, targets, model_kwargs=kwargs)

    expected_fits = 4 if method == "get_epistemic_uncertainty" else 3
    assert len(recorded_weight_fits) == expected_fits
    for rows, passed_weights in recorded_weight_fits:
        assert 0 < len(rows) < len(weights)
        np.testing.assert_array_equal(passed_weights, weights[rows])
    assert kwargs["sample_weight"] is supplied
    np.testing.assert_array_equal(supplied, weights)
    if kind == "series":
        np.testing.assert_array_equal(supplied.index, np.arange(100, 130)[::-1])


@pytest.mark.parametrize("kind", ["array", "list", "series"])
def test_cv_sample_weight_rows_after_label_error_exclusion(kind, recorded_weight_fits):
    features, targets, weights, supplied = _row_weight_data(kind)
    sorted_index = np.roll(np.arange(len(targets))[::-1], 7)
    retained_rows = sorted_index[:-6]
    learner = CleanLearning(model=LinearRegression(), cv_n_folds=3, n_boot=2, seed=0)
    kwargs = {"sample_weight": supplied}

    predictions = learner._get_cv_predictions(
        features, targets, sorted_index=sorted_index, k=0.2, seed=0, model_kwargs=kwargs
    )

    assert np.isfinite(predictions).all()
    assert len(recorded_weight_fits) == 3
    for rows, passed_weights in recorded_weight_fits:
        assert len(rows) == 16
        assert set(rows).issubset(retained_rows)
        np.testing.assert_array_equal(passed_weights, weights[rows])
    np.testing.assert_array_equal(
        np.unique(np.concatenate([rows for rows, _ in recorded_weight_fits])),
        np.sort(retained_rows),
    )
    assert kwargs["sample_weight"] is supplied
    np.testing.assert_array_equal(supplied, weights)


@pytest.mark.parametrize("method", ["get_epistemic_uncertainty", "get_aleatoric_uncertainty"])
@pytest.mark.parametrize("sample_weight", [np.ones(29), np.ones((30, 1))])
def test_public_uncertainty_rejects_invalid_weight_shapes(method, sample_weight):
    features, targets, _, _ = _row_weight_data("array")
    learner = CleanLearning(model=LinearRegression(), cv_n_folds=3, n_boot=2, seed=0)
    with pytest.raises(ValueError, match="sample_weight in model_kwargs must be a scalar or a 1D"):
        getattr(learner, method)(features, targets, model_kwargs={"sample_weight": sample_weight})
