"""BRBRegressor inside scikit-learn's model selection and pipeline tools."""

import numpy as np
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from desdeo_brb import BRBRegressor

# Enough iterations for a fair fit of a smooth function, few enough for CI.
OPTIONS = {"optimizer_options": {"maxiter": 60}}


def _xsinx2(n=90, seed=0):
    """The x * sin(x**2) example of the README, on [0, 3]."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 3.0, size=(n, 1))
    return X, X[:, 0] * np.sin(X[:, 0] ** 2)


def test_cross_validation():
    """Five-fold cross-validation fits and scores without help."""
    X, y = _xsinx2()
    scores = cross_val_score(
        BRBRegressor(n_referential_values=7, n_consequent_values=5, **OPTIONS),
        X,
        y,
        cv=KFold(5, shuffle=True, random_state=0),
    )
    assert scores.shape == (5,)
    # R^2 on held-out data; the function is smooth, so a fair model scores well.
    assert scores.mean() > 0.8


def test_pipeline_with_a_scaler():
    """BRBRegressor works as the last step of a Pipeline."""
    X, y = _xsinx2()
    pipeline = make_pipeline(StandardScaler(), BRBRegressor(n_referential_values=7, **OPTIONS))
    pipeline.fit(X, y)
    assert pipeline.predict(X).shape == y.shape
    assert pipeline.score(X, y) > 0.8


def test_grid_search_over_brb_parameters():
    """GridSearchCV can tune model parameters and training options alike."""
    X, y = _xsinx2()
    search = GridSearchCV(
        BRBRegressor(n_consequent_values=5, **OPTIONS),
        {"n_referential_values": [2, 7], "normalize_rule_weights": [True, False]},
        cv=KFold(3, shuffle=True, random_state=0),
    )
    search.fit(X, y)

    assert set(search.best_params_) == {"n_referential_values", "normalize_rule_weights"}
    # Two referential values cannot follow x * sin(x**2); seven can.
    assert search.best_params_["n_referential_values"] == 7
    assert search.best_estimator_.predict(X).shape == y.shape


def test_cross_validation_with_several_outputs():
    X, y = _xsinx2()
    Y = np.column_stack([y, 100.0 + 300.0 * X[:, 0] ** 2])
    scores = cross_val_score(
        BRBRegressor(n_referential_values=7, n_consequent_values=5, **OPTIONS),
        X,
        Y,
        cv=KFold(3, shuffle=True, random_state=0),
    )
    assert scores.shape == (3,)
    assert scores.mean() > 0.8
