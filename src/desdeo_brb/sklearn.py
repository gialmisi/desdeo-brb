"""A scikit-learn estimator built on :class:`~desdeo_brb.brb.BRBModel`.

:class:`BRBModel` is an expert system first: it can predict from a rule base
nobody has trained, and ``fit`` continues from whatever rule base it holds.
Neither fits scikit-learn's estimator contract, which expects an untrained
estimator to refuse to predict and every ``fit`` to start afresh.
:class:`BRBRegressor` provides that contract around a ``BRBModel``, so a belief
rule base can be used with ``clone``, ``Pipeline``, ``cross_val_score`` and
``GridSearchCV``. Use ``BRBModel`` directly to work with expert rule bases.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from desdeo_brb.brb import BRBModel
from desdeo_brb.models import RuleBase
from desdeo_brb.utils import count_rules, referential_values_from_data


class BRBRegressor(RegressorMixin, BaseEstimator):
    """Belief rule-based regressor with the scikit-learn estimator interface.

    Each call to :meth:`fit` builds a fresh :class:`~desdeo_brb.brb.BRBModel`
    from the parameters below and trains it, so fitting twice on the same data
    gives the same model as fitting once. The trained model is kept in
    ``model_`` for everything scikit-learn has no name for, such as
    ``model_.explain(X)`` or ``model_.rule_base.describe_rule(k)``.

    Referential values may be given, or left to ``fit``, which then spaces
    ``n_referential_values`` values evenly over the range of each input in the
    training data, and ``n_consequent_values`` over the range of each output.
    Values chosen from domain knowledge usually give a better and more
    readable rule base than evenly spaced ones.

    Args:
        precedent_referential_values: One sorted 1-D array per input, or
            ``None`` to derive them from the training data.
        consequent_referential_values: One sorted 1-D array for a single
            output, a list of arrays for several outputs, or ``None`` to
            derive them from the training targets.
        n_referential_values: Number of referential values per input when
            they are derived: one number for all inputs, or one per input.
        n_consequent_values: Number of referential values per output when they
            are derived: one number for all outputs, or one per output.
        rule_base: Optional rule base to start training from. It is not
            modified. When given, referential values not passed explicitly are
            taken from it instead of from the data.
        utility_fn: Optional utility function applied to the consequent
            values before computing the scalar output.
        initial_rule_fn: Optional callable giving the initial belief degrees
            of the default rule base; see :class:`~desdeo_brb.brb.BRBModel`.
        backend: ``"numpy"`` or ``"jax"``.
        method: Optimization method; see :meth:`BRBModel.fit
            <desdeo_brb.brb.BRBModel.fit>`. ``None`` uses the backend default.
        n_restarts: Number of optimization runs; the best is kept.
        fix_endpoints: Fix the first and last precedent referential values.
        fix_endpoint_beliefs: Also fix the beliefs of the boundary rules.
        normalize_rule_weights: Constrain rule weights to sum to one.
        allow_incomplete: Whether trained belief rows may sum to less than
            one. ``None`` follows the starting rule base.
        scale_outputs: Scale each output's residual by the span of its
            grades, so wider objectives do not dominate.
        optimizer_options: Options passed to the optimizer.
        max_rules: Largest rule base ``fit`` will build. The number of rules
            is the product of the referential value counts, so it grows
            quickly with the number of inputs.
        verbose: Print optimizer progress.

    Attributes:
        model_: The trained :class:`~desdeo_brb.brb.BRBModel`.
        rule_base_: The trained rule base, ``model_.rule_base``.
        precedent_referential_values_: Referential values used for the inputs.
        consequent_referential_values_: Referential values used for the
            outputs: an array for a single output, a list of arrays otherwise.
        n_outputs_: Number of outputs.
        n_features_in_: Number of inputs seen during ``fit``.
    """

    def __init__(
        self,
        precedent_referential_values: list[np.ndarray] | None = None,
        consequent_referential_values: np.ndarray | list[np.ndarray] | None = None,
        n_referential_values: int | Sequence[int] = 3,
        n_consequent_values: int | Sequence[int] = 3,
        rule_base: RuleBase | None = None,
        utility_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        initial_rule_fn: Callable[[np.ndarray], Any] | None = None,
        backend: str = "numpy",
        method: str | None = None,
        n_restarts: int = 1,
        fix_endpoints: bool = True,
        fix_endpoint_beliefs: bool = False,
        normalize_rule_weights: bool = True,
        allow_incomplete: bool | None = None,
        scale_outputs: bool = True,
        optimizer_options: dict | None = None,
        max_rules: int = 10_000,
        verbose: bool = False,
    ) -> None:
        # scikit-learn's contract: store every argument unchanged and do
        # nothing else, so that clone() and set_params() work.
        self.precedent_referential_values = precedent_referential_values
        self.consequent_referential_values = consequent_referential_values
        self.n_referential_values = n_referential_values
        self.n_consequent_values = n_consequent_values
        self.rule_base = rule_base
        self.utility_fn = utility_fn
        self.initial_rule_fn = initial_rule_fn
        self.backend = backend
        self.method = method
        self.n_restarts = n_restarts
        self.fix_endpoints = fix_endpoints
        self.fix_endpoint_beliefs = fix_endpoint_beliefs
        self.normalize_rule_weights = normalize_rule_weights
        self.allow_incomplete = allow_incomplete
        self.scale_outputs = scale_outputs
        self.optimizer_options = optimizer_options
        self.max_rules = max_rules
        self.verbose = verbose

    def fit(self, X: Any, y: Any) -> "BRBRegressor":
        """Build a fresh model from the parameters and train it on *X*, *y*.

        Args:
            X: Training inputs, shape ``(n_samples, n_features)``.
            y: Targets, shape ``(n_samples,)`` for a single output or
                ``(n_samples, n_outputs)`` for several.

        Returns:
            self

        Raises:
            ValueError: If the referential values do not match the data, or
                the rule base would have more than ``max_rules`` rules.
        """
        X, y = validate_data(self, X, y, multi_output=True, y_numeric=True, dtype=np.float64)
        # A single column is a single output, as for other scikit-learn regressors.
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        targets = y.reshape(len(y), -1)
        self.n_outputs_ = targets.shape[1]

        precedent = self._precedent_values(X)
        consequent = self._consequent_values(targets)

        if self.rule_base is None:
            n_rules = count_rules(precedent)
            if n_rules > self.max_rules:
                raise ValueError(
                    f"The rule base would have {n_rules} rules, more than max_rules="
                    f"{self.max_rules}: {X.shape[1]} inputs with "
                    f"{[len(v) for v in precedent]} referential values each. Use fewer "
                    "referential values, fewer inputs, or raise max_rules."
                )

        model = BRBModel(
            precedent_referential_values=precedent,
            consequent_referential_values=consequent if self.n_outputs_ > 1 else consequent[0],
            rule_base=None if self.rule_base is None else self.rule_base.model_copy(deep=True),
            utility_fn=self.utility_fn,
            initial_rule_fn=self.initial_rule_fn,
            backend=self.backend,
        )
        model.fit(
            X,
            y,
            fix_endpoints=self.fix_endpoints,
            fix_endpoint_beliefs=self.fix_endpoint_beliefs,
            normalize_rule_weights=self.normalize_rule_weights,
            allow_incomplete=self.allow_incomplete,
            scale_outputs=self.scale_outputs,
            method=self.method,
            optimizer_options=self.optimizer_options,
            n_restarts=self.n_restarts,
            verbose=self.verbose,
        )

        self.model_ = model
        self.rule_base_ = model.rule_base
        self.precedent_referential_values_ = precedent
        self.consequent_referential_values_ = consequent if self.n_outputs_ > 1 else consequent[0]
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict with the trained model.

        Args:
            X: Inputs, shape ``(n_samples, n_features)``.

        Returns:
            Shape ``(n_samples,)`` for a single output, ``(n_samples,
            n_outputs)`` otherwise.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.model_.predict_values(X)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Several outputs are fitted jointly, each with its own grades.
        tags.target_tags.multi_output = True
        return tags

    def _precedent_values(self, X: np.ndarray) -> list[np.ndarray]:
        """Return the input referential values: given, from the rule base, or from *X*."""
        if self.precedent_referential_values is not None:
            values = [np.asarray(v, dtype=float) for v in self.precedent_referential_values]
        elif self.rule_base is not None:
            values = [
                np.asarray(v, dtype=float) for v in self.rule_base.precedent_referential_values
            ]
        else:
            return referential_values_from_data(X, self.n_referential_values)
        if len(values) != X.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} features but {len(values)} sets of precedent "
                "referential values were given."
            )
        return values

    def _consequent_values(self, targets: np.ndarray) -> list[np.ndarray]:
        """Return one array of referential values per output."""
        given = self.consequent_referential_values
        if given is not None:
            if isinstance(given, (list, tuple)):
                values = [np.asarray(v, dtype=float) for v in given]
            else:
                values = [np.asarray(given, dtype=float)]
        elif self.rule_base is not None:
            values = [
                np.asarray(self.rule_base.consequent_values(i), dtype=float)
                for i in range(self.rule_base.n_outputs)
            ]
        else:
            return referential_values_from_data(targets, self.n_consequent_values)
        if len(values) != targets.shape[1]:
            raise ValueError(
                f"y has {targets.shape[1]} outputs but {len(values)} sets of consequent "
                "referential values were given."
            )
        return values
