"""Tests for desdeo_brb.sklearn.BRBRegressor."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from desdeo_brb import BRBModel, BRBRegressor

# Few iterations keep these tests fast; they check the contract, not accuracy.
FAST = {"optimizer_options": {"maxiter": 20}}


def _data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 3.0, size=(n, 1))
    y = X[:, 0] * np.sin(X[:, 0] ** 2)
    return X, y


def test_constructor_stores_arguments_unchanged():
    """clone() needs every argument stored as given, under its own name."""
    values = [np.array([0.0, 1.5, 3.0])]
    regressor = BRBRegressor(precedent_referential_values=values, n_restarts=3)
    assert regressor.precedent_referential_values is values
    assert regressor.n_restarts == 3
    assert clone(regressor).get_params()["n_restarts"] == 3


def test_predict_before_fit_raises():
    X, _ = _data()
    with pytest.raises(NotFittedError):
        BRBRegressor().predict(X)


def test_referential_values_are_derived_from_the_data():
    """Without explicit values, fit spaces them over the training range."""
    X, y = _data()
    regressor = BRBRegressor(n_referential_values=4, n_consequent_values=5, **FAST).fit(X, y)

    (precedent,) = regressor.precedent_referential_values_
    assert len(precedent) == 4
    assert precedent[0] == pytest.approx(X.min())
    assert precedent[-1] == pytest.approx(X.max())
    consequent = regressor.consequent_referential_values_
    assert len(consequent) == 5
    assert consequent[0] == pytest.approx(y.min())
    assert consequent[-1] == pytest.approx(y.max())


def test_explicit_referential_values_are_used():
    X, y = _data()
    precedent = [np.array([0.0, 1.0, 2.0, 3.0])]
    consequent = np.array([-3.0, 0.0, 3.0])
    regressor = BRBRegressor(
        precedent_referential_values=precedent, consequent_referential_values=consequent, **FAST
    ).fit(X, y)
    assert_allclose(regressor.precedent_referential_values_[0], precedent[0])
    assert_allclose(regressor.consequent_referential_values_, consequent)


def test_given_values_must_match_the_number_of_features():
    X, y = _data()
    regressor = BRBRegressor(precedent_referential_values=[np.array([0.0, 3.0])] * 2)
    with pytest.raises(ValueError, match="X has 1 features but 2 sets"):
        regressor.fit(X, y)


def test_fit_starts_afresh_every_time():
    """Fitting twice gives the same model as fitting once."""
    X, y = _data()
    regressor = BRBRegressor(**FAST)
    once = regressor.fit(X, y).predict(X)
    twice = regressor.fit(X, y).predict(X)
    assert_allclose(once, twice)


def test_a_starting_rule_base_is_not_modified():
    """A rule base passed in is a starting point; training works on a copy."""
    X, y = _data()
    start = BRBModel([np.linspace(0.0, 3.0, 4)], np.linspace(-3.0, 3.0, 3)).rule_base
    before = start.belief_degrees.copy()

    regressor = BRBRegressor(rule_base=start, **FAST).fit(X, y)

    assert_allclose(start.belief_degrees, before)
    assert regressor.rule_base_ is not start
    # Referential values not given explicitly come from the rule base.
    assert_allclose(regressor.precedent_referential_values_[0], np.linspace(0.0, 3.0, 4))
    assert_allclose(regressor.consequent_referential_values_, np.linspace(-3.0, 3.0, 3))


def test_several_outputs():
    X, y = _data()
    Y = np.column_stack([y, 100.0 + 50.0 * X[:, 0]])
    regressor = BRBRegressor(**FAST).fit(X, Y)
    assert regressor.n_outputs_ == 2
    assert regressor.predict(X[:5]).shape == (5, 2)
    assert len(regressor.consequent_referential_values_) == 2


def test_a_single_target_column_is_a_single_output():
    X, y = _data()
    regressor = BRBRegressor(**FAST).fit(X, y.reshape(-1, 1))
    assert regressor.n_outputs_ == 1
    assert regressor.predict(X[:5]).shape == (5,)


def test_too_many_rules_are_refused():
    """The rule count is the product of the value counts; fit refuses a huge one."""
    X = np.random.default_rng(0).random((20, 4))
    y = X.sum(axis=1)
    regressor = BRBRegressor(n_referential_values=5, max_rules=100)
    with pytest.raises(ValueError, match="625 rules, more than max_rules=100"):
        regressor.fit(X, y)


def test_predict_checks_the_number_of_features():
    X, y = _data()
    regressor = BRBRegressor(**FAST).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        regressor.predict(np.zeros((3, 2)))


def test_the_trained_model_is_available_for_explanation():
    """model_ gives access to everything BRBModel offers, such as explain()."""
    X, y = _data()
    regressor = BRBRegressor(**FAST).fit(X, y)
    assert isinstance(regressor.model_, BRBModel)
    assert regressor.rule_base_ is regressor.model_.rule_base
    assert_allclose(regressor.predict(X[:3]), regressor.model_.predict_values(X[:3]))
    assert "Prediction" in regressor.model_.explain(X[:1])


# scikit-learn's own estimator checks. Several of them train on datasets with
# ten features. A full rule base over ten inputs has 2**10 = 1,024 rules even
# with two referential values each, which takes minutes to train; with the
# default three it has 59,049. That is the rule explosion inherent to belief
# rule bases, not a defect, so those checks are run against a low max_rules
# and are expected to stop at the guard.
_TEN_FEATURES = (
    "trains on ten features; a full rule base over ten inputs is too large to train in a test"
)
EXPECTED_FAILED_CHECKS = {
    "check_dtype_object": _TEN_FEATURES,
    "check_regressors_train": _TEN_FEATURES,
    "check_regressors_int": _TEN_FEATURES,
    "check_regressor_data_not_an_array": _TEN_FEATURES,
    "check_regressor_multioutput": _TEN_FEATURES,
}


def test_scikit_learn_estimator_checks():
    """BRBRegressor passes scikit-learn's estimator checks, apart from the above."""
    from sklearn.utils.estimator_checks import check_estimator

    regressor = BRBRegressor(n_referential_values=2, max_rules=100, **FAST)
    results = check_estimator(
        regressor, expected_failed_checks=EXPECTED_FAILED_CHECKS, on_fail=None
    )
    failed = [r["check_name"] for r in results if r["status"] == "failed"]
    assert not failed, f"unexpected failures: {failed}"
    # An expected failure that starts passing should be removed from the list.
    passing = {r["check_name"] for r in results if r["status"] == "passed"}
    assert not passing & set(EXPECTED_FAILED_CHECKS)
