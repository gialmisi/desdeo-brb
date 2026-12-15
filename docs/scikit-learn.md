# Using scikit-learn

`BRBModel` is built for expert knowledge first: it predicts from a rule base
nobody has trained, and each call to `fit` continues from the rule base it
holds. scikit-learn expects the opposite of both, so `BRBModel` is not itself
a scikit-learn estimator. [`BRBRegressor`][desdeo_brb.sklearn.BRBRegressor]
is: it wraps a `BRBModel` in scikit-learn's estimator contract, so a belief
rule base works with `clone`, `Pipeline`, `cross_val_score`, `GridSearchCV`
and the rest of scikit-learn's model selection tools. For a worked example
that moves between BRB and other scikit-learn models, see
`notebooks/06_scikit_learn.ipynb` in the repository.

Use `BRBRegressor` to learn a rule base from data. Use `BRBModel` to build a
rule base from expert knowledge, to predict without training, or to keep
training from where an earlier fit stopped.

## A regressor like any other

```python
import numpy as np
from sklearn.model_selection import cross_val_score
from desdeo_brb import BRBRegressor

rng = np.random.default_rng(0)
X = rng.uniform(0, 3, size=(90, 1))
y = X[:, 0] * np.sin(X[:, 0] ** 2)

regressor = BRBRegressor(n_referential_values=7, n_consequent_values=5)
print(cross_val_score(regressor, X, y, cv=5))   # R^2 per fold
```

`predict` returns an array, of shape `(n_samples,)` for a single output and
`(n_samples, n_outputs)` for several. `score` is R², as for every scikit-learn
regressor. (`BRBModel.score` returns the negative mean squared error instead.)

## Referential values

Give the referential values explicitly, as for `BRBModel`, or leave them out.
Without them, `fit` spaces `n_referential_values` values evenly over the range
of each input in the training data, and `n_consequent_values` over the range
of each output. Both counts take one number for all inputs (outputs) or one
per input (output), and both can be tuned like any other parameter.

Evenly spaced values are a starting point. Values chosen from knowledge of the
problem usually give a better and more readable rule base.

A full rule base has one rule for every combination of referential values, so
the number of rules is the product of the counts: three values on ten inputs
is already 59,049 rules. `fit` refuses a rule base larger than `max_rules`
(10,000 by default) with a message saying why, rather than starting a
training run that would not finish.

## Training options are parameters

Everything `BRBModel.fit` takes as a training option (`method`, `n_restarts`,
`allow_incomplete`, `optimizer_options`, ...) is a constructor parameter of
`BRBRegressor`, with the same name and default. That lets scikit-learn tune
them:

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    BRBRegressor(n_consequent_values=5),
    {"n_referential_values": [3, 5, 7], "n_restarts": [1, 3]},
    cv=3,
)
search.fit(X, y)
print(search.best_params_)
```

Each `fit` builds a fresh model from these parameters and trains it, so
fitting twice on the same data gives the same model as fitting once. To start
from a rule base of your own, pass it as `rule_base`; it is copied, not
modified, and its referential values are used unless others are given.

## Getting at the rule base

The trained `BRBModel` is kept in `model_`, and its rule base in
`rule_base_`, so everything `BRBModel` offers stays available after fitting:

```python
regressor.fit(X, y)
print(regressor.model_.explain(X[:1]))
print(regressor.rule_base_.describe_rule(0))
```

## Pipelines and several outputs

`BRBRegressor` works as the last step of a `Pipeline`, for example after a
`StandardScaler`. A two-dimensional `y` fits one output per column, each with
its own grades, as described in [Training](training.md).

## Compatibility

The test suite runs scikit-learn's own `check_estimator` on `BRBRegressor`.
The checks that train on ten-feature datasets are expected to stop at the
`max_rules` guard: a full rule base over ten inputs is too large to train in
a test. All other checks pass.
