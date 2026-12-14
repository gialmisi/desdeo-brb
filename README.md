# desdeo-brb

[![Tests](https://github.com/gialmisi/desdeo-brb/actions/workflows/test.yml/badge.svg)](https://github.com/gialmisi/desdeo-brb/actions/workflows/test.yml)
[![Documentation Status](https://readthedocs.org/projects/desdeo-brb/badge/?version=latest)](https://desdeo-brb.readthedocs.io/en/latest/)
[![PyPI version](https://img.shields.io/pypi/v/desdeo-brb.svg)](https://pypi.org/project/desdeo-brb/)
[![Python versions](https://img.shields.io/pypi/pyversions/desdeo-brb.svg)](https://pypi.org/project/desdeo-brb/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![codecov](https://codecov.io/gh/gialmisi/desdeo-brb/branch/master/graph/badge.svg)](https://codecov.io/gh/gialmisi/desdeo-brb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19731658.svg)](https://doi.org/10.5281/zenodo.19731658)

A trainable Belief Rule-Based (BRB) inference system with an sklearn-compatible API.

> **Note:** `desdeo` is part of the package name for historical reasons. This
> library is standalone and has no dependency on the [DESDEO
> framework](https://github.com/industrial-optimization-group/DESDEO).

## Overview

Belief Rule-Based (BRB) systems are a generalization of traditional IF-THEN rule
bases where each rule's consequent is expressed as a belief distribution over
possible outcomes rather than a single crisp value. Inference is performed using
the evidential reasoning (ER) algorithm, which analytically combines activated
rules into a final output distribution. Unlike black-box models, every
intermediate quantity: which rules fired, how strongly, and how beliefs were
combined; is directly inspectable and interpretable.

This library provides a BRB implementation that is trainable from data (belief
degrees, rule weights, attribute weights, and referential values are all
optimizable), supports varying-length referential values per attribute,
predicts one or several consequent attributes, allows rules to leave belief
unassigned as ignorance, and offers an optional JAX backend for JIT-compiled
inference and exact-gradient training via autodiff. `BRBRegressor` follows the
[scikit-learn estimator interface](https://scikit-learn.org/stable/developers/develop.html),
so a rule base learned from data works in pipelines, cross-validation and
grid searches, while `BRBModel` keeps the expert-knowledge workflow of
building, inspecting and refining a rule base directly.

## Installation

```bash
pip install desdeo-brb          # Core (NumPy, SciPy, scikit-learn)
pip install desdeo-brb[jax]     # + JAX backend
pip install desdeo-brb[pyomo]   # + Pyomo/IPOPT backend
pip install desdeo-brb[all]     # Everything
```

The IPOPT backend requires IPOPT binaries installed separately:

```bash
apt install coinor-libipopt-dev   # Debian/Ubuntu
conda install -c conda-forge ipopt  # conda
```

## Quick start

```python
import numpy as np
from desdeo_brb import BRBModel

# Define the function to model: f(x) = x * sin(x^2) on [0, 3]
f = lambda x: x[0] * np.sin(x[0] ** 2)

# Discretize input and output spaces
prv = [np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])]
crv = np.array([-2.5, -1.0, 1.0, 2.0, 3.0])

# Construct model (initial beliefs computed from f at referential values)
model = BRBModel(prv, crv, initial_rule_fn=f)

# Generate training data
rng = np.random.default_rng(42)
X_train = rng.uniform(0, 3, size=(1000, 1))
y_train = X_train[:, 0] * np.sin(X_train[:, 0] ** 2)

# Train (multiple restarts for reliable results)
model.fit(X_train, y_train, n_restarts=5)

# Predict
X_test = np.linspace(0, 3, 100).reshape(-1, 1)
result = model.predict(X_test)

print("Outputs:", result.output[:5])
print("Top-3 rules for first sample:", result.dominant_rules(top_k=3)[0])
```

See `notebooks/01_getting_started.ipynb` for a full walkthrough with plots.

## API reference

`BRBModel` is the main class for building, training and explaining a rule base. For use with scikit-learn, `BRBRegressor` wraps it in the [scikit-learn estimator interface](https://scikit-learn.org/stable/developers/develop.html), so it can be used anywhere a scikit-learn estimator is expected (e.g., `cross_val_score`, `GridSearchCV`, pipelines); see [Using scikit-learn](https://desdeo-brb.readthedocs.io/en/latest/scikit-learn/) and below.

| Symbol                                                          | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `BRBModel(prv, crv, ...)`                                       | Constructor. Pass referential values and optionally a `RuleBase`, `initial_rule_fn`, `utility_fn`, or `backend="jax"`. Give `crv` as a list of arrays, one per output, for several consequent attributes.                                                                                                                                                                                                                                                                                                                                                   |
| `.fit(X, y, method=..., optimizer_options=..., n_restarts=...)` | Train by minimizing MSE. NumPy backend supports `"SLSQP"` (default), `"trust-constr"`, `"DE"` (differential evolution), `"DE+SLSQP"` (global search then local polish), and `"ipopt"` (requires `desdeo-brb[pyomo]`); JAX backend uses `"L-BFGS-B"` with exact gradients. `"DE+SLSQP"` is recommended for reliable training without needing `n_restarts`. Pass `optimizer_options` to override defaults; for `"DE+SLSQP"` use sub-dicts `{"de": {...}, "slsqp": {...}}`. `allow_incomplete=True` lets rules leave belief unassigned; `scale_outputs=False` stops each output's residual being scaled by its own grade span. |
| `.fit_custom(loss_fn)`                                          | Train with a user-supplied loss function.                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `.predict(X)`                                                   | Full inference. Returns an `InferenceResult` with all intermediate quantities.                                                                                                                                                                                                                                                                                                                                                                                           |
| `.predict_values(X)`                                            | Scalar outputs only, shape `(n_samples,)`, or `(n_samples, n_outputs)` with several outputs.                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `.score(X, y)`                                                  | Negative MSE (sklearn convention: higher is better).                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `.get_params()` / `.set_params()`                               | Parameter access in the style of scikit-learn.                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `.rule_base`                                                    | The current `RuleBase` (belief degrees, weights, referential values, and either `rule_antecedent_indices` or `antecedent_beliefs`).                                                                                                                                                                                                                                                                                                                                                                                                    |

**`InferenceResult` fields:**

| Field                        | Description                                                    |
| ---------------------------- | -------------------------------------------------------------- |
| `output`                     | Scalar predictions, shape `(n_samples,)`, or `(n_samples, n_outputs)` |
| `utility_bounds`             | Lower and upper bound on `output` when the assessment is incomplete; equal to it when complete |
| `ignorance`                  | Belief the combination left unassigned, shape as `output`      |
| `activation_weights`         | Per-rule activation, shape `(n_samples, n_rules)`              |
| `combined_belief_degrees`    | Output belief distribution, shape `(n_samples, n_consequents)` |
| `input_belief_distributions` | Per-attribute input beliefs (list of arrays)                   |
| `dominant_rules(top_k)`      | Indices of the top-k most activated rules per sample           |
| `to_dict()`                  | JSON-serializable summary                                      |

**`BRBRegressor`** (a scikit-learn estimator wrapping `BRBModel`):

| Symbol | Description |
| ------ | ----------- |
| `BRBRegressor(...)` | Takes `BRBModel`'s arguments and all of its training options (`method`, `n_restarts`, ...) as parameters, so scikit-learn can tune them. Referential values are optional: when left out, `fit` spaces `n_referential_values` values over each input's range in the data (and `n_consequent_values` over each output's). `max_rules` (default 10,000) caps the rule base size. |
| `.fit(X, y)` | Builds a fresh `BRBModel` from the parameters and trains it. |
| `.predict(X)` | Array of predictions, shape `(n_samples,)` or `(n_samples, n_outputs)`. |
| `.score(X, y)` | R², as for every scikit-learn regressor. |
| `.model_` / `.rule_base_` | The trained `BRBModel` and its `RuleBase`, for `explain()`, `describe_rule()` and the rest. |

See source docstrings for full details.

## Key concepts

**Referential values** are the discrete anchor points that define the input and output spaces. Each input attribute has its own set of referential values (which may differ in number), and each output has its own set of consequent referential values. The Cartesian product of all input referential values defines the set of rules.

**Several outputs** are declared by passing a list of consequent referential value arrays, one per output. Each output keeps its own grades, since objectives generally have their own scales and units. The activation weights depend only on the antecedents, so they are computed once and the combination runs once per output.

**Belief degrees** express each rule's consequent as a distribution over the consequent referential values. For example, a rule might say "if temperature is High, then risk is {Low: 0.1, Medium: 0.7, High: 0.2}." A rule's belief degrees sum to at most 1 for each output. A shortfall is the rule's *ignorance* about that consequent, which the evidential reasoning combination carries through to the result rather than discarding.

**Activation weights** measure how strongly each rule matches a given input. When the input falls exactly on a rule's antecedent referential values, that rule gets full activation. Between referential values, adjacent rules share activation proportionally.

**Extended antecedents** let a rule's antecedent be a belief distribution over each attribute's referential values rather than a single one, so a rule may sit between referential values instead of only at them. Pass `antecedent_beliefs` to `RuleBase` in place of `rule_antecedent_indices`; supply one or the other, never both. Matching then compares the input's belief distribution with the rule's by distance, which means a rule is normally activated to some degree by every input rather than only by inputs near its own cell. An antecedent must be complete: unlike a consequent it may not carry ignorance, because distance-based matching assumes equal mass and a rule holding less of it would match everything better. This is the extended belief rule base of Liu et al. (2013); rules are usually read off data points, one per sample, rather than enumerated over the Cartesian product. NumPy backend only. Training works and adjusts belief degrees and weights, but holds the referential values where they are, since the antecedent distributions were computed against them.

**Combined belief degrees** are computed by the evidential reasoning algorithm, which analytically aggregates the activated rules' belief distributions into an output distribution. The scalar output is the *average expected utility* of that distribution: for a complete assessment this is the plain weighted average of the consequent values, and for an incomplete one it is the midpoint of the interval the unassigned belief could produce. `InferenceResult.utility_bounds` gives that interval and `.ignorance` the unassigned mass.

**Training** optimizes belief degrees, rule weights, attribute weights, and optionally the referential value positions themselves. All parameters are subject to constraints: each rule's belief degrees sum to 1 for every output, rule weights sum to 1, attribute weights are non-negative, and referential values remain sorted. Pass `allow_incomplete=True` to cap the belief sum at 1 instead of fixing it there, so training may leave a rule vague.

See the notebooks for worked examples with mathematical context.

## Training methods

| Method            | Type                  | Best for                         | Requires                    |
| ----------------- | --------------------- | -------------------------------- | --------------------------- |
| `SLSQP` (default) | Local, constrained    | Small models with `n_restarts`   | NumPy, SciPy                |
| `trust-constr`    | Local, constrained    | Alternative to SLSQP             | NumPy, SciPy                |
| `DE`              | Global, evolutionary  | Large models, complex landscapes | NumPy, SciPy                |
| `DE+SLSQP`        | Global + local polish | Reliable single-run training     | NumPy, SciPy                |
| `ipopt`           | Local, interior-point | Custom Pyomo objectives          | `desdeo-brb[pyomo]` + IPOPT |
| JAX backend       | Local, autodiff       | Fast iteration, large datasets   | `desdeo-brb[jax]`           |

For most problems, `method="SLSQP"` with `n_restarts=10` provides the best balance of speed and solution quality. BRB training is a non-convex optimization problem with multiple local minima, so multiple restarts are strongly recommended.

## References

The implementation follows the RIMER (Rule-base Inference Methodology using the
Evidential Reasoning approach) framework. Key papers:

1. Yang, J.-B., Liu, J., Wang, J., Sii, H.-S., & Wang, H.-W. (2006). Belief
   rule-base inference methodology using the evidential reasoning approach — RIMER.
   _IEEE Transactions on Systems, Man, and Cybernetics — Part A_, 36(2), 266-285.
2. Yang, J.-B., Liu, J., Xu, D.-L., Wang, J., & Wang, H.-W. (2007). Optimization
   models for training belief-rule-based systems. _IEEE Transactions on Systems,
   Man, and Cybernetics — Part A_, 37(4), 569-585.
3. Chen, Y.-W., Yang, J.-B., Xu, D.-L., Zhou, Z.-J., & Tang, D.-W. (2011).
   Inference analysis and adaptive training for belief rule based systems. _Expert
   Systems with Applications_, 38(10), 12845-12860.
4. Xu, D.-L., Liu, J., Yang, J.-B., Liu, G.-P., Wang, J., Jenkinson, I., & Ren,
   J. (2007). Inference and learning methodology of belief-rule-based expert system
   for pipeline leak detection. _Expert Systems with Applications_, 32(1), 103-113.
5. Misitano, G. (2020). Interactively learning the preferences of a decision
   maker in multi-objective optimization utilizing belief-rules. _IEEE SSCI 2020_,
   133-140.
6. Liu, J., Martinez, L., Calzada, A., & Wang, H. (2013). A novel belief rule
   base representation, generation and its inference methodology.
   _Knowledge-Based Systems_, 53, 129-141.
7. Zhuang, J., Ye, J., Chen, N., Fang, W., Fan, X., & Fu, Y. (2021). Extended
   belief rule-base optimization based on clustering tree and parameter
   optimization. _IEEE Access_, 9, 12533-12544.
8. Yang, J.-B., & Xu, D.-L. (2002). On the evidential reasoning algorithm for
   multiple attribute decision analysis under uncertainty. _IEEE Transactions on
   Systems, Man, and Cybernetics — Part A_, 32(3), 289-304.
9. Wang, Y.-M., Yang, J.-B., & Xu, D.-L. (2006). Environmental impact assessment
   using the evidential reasoning approach. _European Journal of Operational
   Research_, 174(3), 1885-1913.
10. Yang, J.-B., & Xu, D.-L. (2013). Evidential reasoning rule for evidence
    combination. _Artificial Intelligence_, 205, 1-29.

## Citation

If using this software in academic work, please cite the following sources.

**The library** (until the JOSS paper is published):

> Misitano, G. (2020). Interactively Learning the Preferences of a Decision Maker
> in Multi-objective Optimization Utilizing Belief-rules. _IEEE SSCI 2020_, 133–140.

**Belief Rule-Based systems (RIMER methodology)**:

> Yang, J.-B., Liu, J., Wang, J., Sii, H.-S., & Wang, H.-W. (2006).
> Belief rule-base inference methodology using the evidential reasoning approach — RIMER.
> _IEEE Transactions on Systems, Man, and Cybernetics — Part A_, 36(2), 266–285.

**Evidential Reasoning approach**:

> Yang, J.-B. & Xu, D.-L. (2002). On the evidential reasoning algorithm for
> multiattribute decision analysis under uncertainty.
> _IEEE Transactions on Systems, Man, and Cybernetics — Part A_, 32(3), 289–304.

### BibTeX

```bibtex
@inproceedings{Misitano2020,
  author    = {Misitano, Giovanni},
  title     = {Interactively Learning the Preferences of a Decision Maker
               in Multi-objective Optimization Utilizing Belief-rules},
  booktitle = {2020 IEEE Symposium Series on Computational Intelligence (SSCI)},
  pages     = {133--140},
  year      = {2020},
  doi       = {10.1109/SSCI47803.2020.9308316}
}

@article{YangEtAl2006,
  author  = {Yang, Jian-Bo and Liu, Jun and Wang, Jin and Sii, How-Sing and Wang, Hong-Wei},
  title   = {Belief rule-base inference methodology using the evidential
             reasoning approach -- {RIMER}},
  journal = {IEEE Transactions on Systems, Man, and Cybernetics -- Part A:
             Systems and Humans},
  volume  = {36},
  number  = {2},
  pages   = {266--285},
  year    = {2006},
  doi     = {10.1109/TSMCA.2005.851270}
}

@article{YangXu2002,
  author  = {Yang, Jian-Bo and Xu, Dong-Ling},
  title   = {On the evidential reasoning algorithm for multiattribute
             decision analysis under uncertainty},
  journal = {IEEE Transactions on Systems, Man, and Cybernetics -- Part A:
             Systems and Humans},
  volume  = {32},
  number  = {3},
  pages   = {289--304},
  year    = {2002},
  doi     = {10.1109/TSMCA.2002.802746}
}
```

## Maintainer

Giovanni Misitano (@gialmisi)

## License

MIT
