"""Tests for desdeo_brb.jax_backend."""

from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

from desdeo_brb.inference import (
    compute_activation_weights,
    compute_combined_belief_degrees,
    compute_output,
    input_transform,
)
from desdeo_brb.jax_backend import JAX_AVAILABLE
from desdeo_brb.utils import build_rule_antecedent_indices, pad_referential_values

pytestmark = pytest.mark.requires_jax

if JAX_AVAILABLE:
    import jax
    import jax.numpy as jnp

    from desdeo_brb.jax_backend import (
        compute_activation_weights_jax,
        compute_combined_belief_degrees_jax,
        full_inference_jax,
        full_inference_jax_unconstrained,
        full_inference_jax_unconstrained_jit,
        input_transform_jax,
    )


def _make_test_data():
    """Create consistent test data for NumPy/JAX comparison."""
    rng = np.random.default_rng(123)
    ref_values = [np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.0, 0.5, 1.0])]
    X = rng.uniform(-1, 4, size=(7, 2))  # includes out-of-range values
    X[:, 1] = np.clip(X[:, 1], -0.5, 1.5)  # some out-of-range for attr 1 too

    rule_indices = build_rule_antecedent_indices(ref_values)
    n_rules = len(rule_indices)
    n_consequents = 4
    thetas = np.full(n_rules, 1.0 / n_rules)
    deltas = np.ones((n_rules, 2))

    # Random valid belief degrees (rows sum to 1)
    bd_raw = rng.random((n_rules, n_consequents))
    belief_degrees = bd_raw / bd_raw.sum(axis=1, keepdims=True)

    consequent_rv = np.array([0.0, 1.0, 2.0, 3.0])

    return {
        "ref_values": ref_values,
        "X": X,
        "rule_indices": rule_indices,
        "thetas": thetas,
        "deltas": deltas,
        "belief_degrees": belief_degrees,
        "consequent_rv": consequent_rv,
        "n_rules": n_rules,
        "n_consequents": n_consequents,
    }


def test_input_transform_jax_matches_numpy():
    """JAX and NumPy input_transform produce identical results."""
    d = _make_test_data()
    padded_rv, rv_lengths = pad_referential_values(d["ref_values"])

    alphas_np = input_transform(d["X"], d["ref_values"])
    alphas_jax = np.asarray(
        input_transform_jax(
            jnp.asarray(d["X"]),
            jnp.asarray(padded_rv),
            tuple(int(x) for x in rv_lengths),
        )
    )

    for i, rv_len in enumerate(rv_lengths):
        assert_allclose(
            alphas_jax[:, i, :rv_len],
            alphas_np[i],
            atol=1e-6,
            err_msg=f"Mismatch for attribute {i}",
        )


def test_activation_weights_jax_matches_numpy():
    """JAX and NumPy activation weights produce identical results."""
    d = _make_test_data()
    padded_rv, rv_lengths = pad_referential_values(d["ref_values"])

    alphas_np = input_transform(d["X"], d["ref_values"])
    w_np = compute_activation_weights(alphas_np, d["rule_indices"], d["thetas"], d["deltas"])

    alphas_jax = input_transform_jax(
        jnp.asarray(d["X"]),
        jnp.asarray(padded_rv),
        tuple(int(x) for x in rv_lengths),
    )
    w_jax = np.asarray(
        compute_activation_weights_jax(
            alphas_jax,
            jnp.asarray(d["rule_indices"]),
            jnp.asarray(d["thetas"]),
            jnp.asarray(d["deltas"]),
        )
    )

    assert_allclose(w_jax, w_np, atol=1e-6)


def test_combined_belief_degrees_jax_matches_numpy():
    """JAX and NumPy combined belief degrees produce identical results."""
    d = _make_test_data()
    padded_rv, rv_lengths = pad_referential_values(d["ref_values"])

    alphas_np = input_transform(d["X"], d["ref_values"])
    w_np = compute_activation_weights(alphas_np, d["rule_indices"], d["thetas"], d["deltas"])
    beta_np = compute_combined_belief_degrees(d["belief_degrees"], w_np)

    beta_jax = np.asarray(
        compute_combined_belief_degrees_jax(
            jnp.asarray(d["belief_degrees"]),
            jnp.asarray(w_np),
        )
    )

    assert_allclose(beta_jax, beta_np, atol=1e-6)


def test_full_inference_jax_matches_numpy():
    """End-to-end JAX prediction matches NumPy prediction."""
    d = _make_test_data()
    rv_lengths_tuple = tuple(len(rv) for rv in d["ref_values"])

    flat_params = np.concatenate(
        [
            d["belief_degrees"].ravel(),
            d["thetas"],
            d["deltas"].ravel(),
            *d["ref_values"],
        ]
    )

    output_jax = np.asarray(
        full_inference_jax(
            jnp.asarray(flat_params),
            jnp.asarray(d["X"]),
            jnp.asarray(d["consequent_rv"]),
            jnp.asarray(d["rule_indices"]),
            d["n_rules"],
            d["n_consequents"],
            2,
            rv_lengths_tuple,
        )
    )

    # NumPy path
    alphas = input_transform(d["X"], d["ref_values"])
    weights = compute_activation_weights(alphas, d["rule_indices"], d["thetas"], d["deltas"])
    combined = compute_combined_belief_degrees(d["belief_degrees"], weights)
    output_np = compute_output(combined, d["consequent_rv"])

    assert_allclose(output_jax, output_np, atol=1e-5)


def test_full_inference_jax_is_jittable():
    """jax.jit(full_inference_jax) compiles and runs without error."""
    d = _make_test_data()
    rv_lengths_tuple = tuple(len(rv) for rv in d["ref_values"])

    flat_params = jnp.concatenate(
        [
            jnp.array(d["belief_degrees"].ravel()),
            jnp.array(d["thetas"]),
            jnp.array(d["deltas"].ravel()),
            *[jnp.array(rv) for rv in d["ref_values"]],
        ]
    )

    jitted = jax.jit(
        full_inference_jax,
        static_argnames=("n_rules", "n_consequents", "n_attributes", "rv_lengths"),
    )

    output = jitted(
        flat_params,
        jnp.asarray(d["X"]),
        jnp.asarray(d["consequent_rv"]),
        jnp.asarray(d["rule_indices"]),
        d["n_rules"],
        d["n_consequents"],
        2,
        rv_lengths_tuple,
    )
    assert output.shape == (7,)
    assert jnp.all(jnp.isfinite(output))


def test_full_inference_jax_is_differentiable():
    """jax.grad produces finite gradients through the full inference."""
    d = _make_test_data()
    rv_lengths_tuple = tuple(len(rv) for rv in d["ref_values"])

    flat_params = jnp.concatenate(
        [
            jnp.array(d["belief_degrees"].ravel()),
            jnp.array(d["thetas"]),
            jnp.array(d["deltas"].ravel()),
            *[jnp.array(rv) for rv in d["ref_values"]],
        ]
    )

    X_jax = jnp.asarray(d["X"])
    crv_jax = jnp.asarray(d["consequent_rv"])
    rai_jax = jnp.asarray(d["rule_indices"])

    def loss(params):
        y = full_inference_jax(
            params,
            X_jax,
            crv_jax,
            rai_jax,
            d["n_rules"],
            d["n_consequents"],
            2,
            rv_lengths_tuple,
        )
        return jnp.sum(y)

    grad = jax.grad(loss)(flat_params)
    assert grad.shape == flat_params.shape
    assert jnp.all(jnp.isfinite(grad))


def test_unconstrained_inference_uses_independent_rule_weights():
    """At the midpoint both rules fire, so their relative weights affect the output."""
    inputs = {
        "X": jnp.array([[0.5]]),
        "consequent_rv": jnp.array([0.0, 1.0]),
        "rule_antecedent_indices": jnp.array([[0], [1]]),
        "n_rules": 2,
        "n_consequents": 2,
        "n_attributes": 1,
        "rv_lengths": (2,),
    }
    # Rule logits log(3) and 0 give weights (3/4, 1/2) under sigmoid,
    # versus (3/4, 1/4) under softmax. The attribute logits are both zero.
    flat = jnp.array([np.log(4), 0, 0, np.log(3), np.log(3), 0, 0, 0, 1, 0])
    constrained = jnp.array([0.8, 0.2, 0.25, 0.75, 0.75, 0.5, np.log(2), np.log(2), 0, 1])
    actual = full_inference_jax_unconstrained(flat, normalize_rule_weights=False, **inputs)
    normalized = full_inference_jax_unconstrained(flat, normalize_rule_weights=True, **inputs)
    assert_allclose(actual, full_inference_jax(constrained, **inputs), atol=1e-9)
    assert not np.allclose(actual, normalized)


def _unconstrained_case():
    """Six rules, two attributes with unsorted reference values, and five grades."""
    rng = np.random.default_rng(42)
    rv = [np.array([1.0, -1.0]), np.array([2.0, 0.0, 1.0])]
    indices = build_rule_antecedent_indices(rv)
    flat = jnp.asarray(np.concatenate([rng.normal(size=len(indices) * (5 + 1 + 2)), *rv]))
    return flat, {
        "X": jnp.array([[-0.5, 0.25], [0.25, 1.5]]),
        "consequent_rv": jnp.arange(5.0),
        "rule_antecedent_indices": jnp.asarray(indices),
        "n_rules": len(indices),
        "n_consequents": 5,
        "n_attributes": 2,
        "rv_lengths": (2, 3),
    }


@pytest.mark.parametrize("group_sizes", [None, (2, 3)])
@pytest.mark.parametrize("allow_incomplete", [False, True])
@pytest.mark.parametrize("normalize_rule_weights", [False, True])
def test_unconstrained_inference_constraints(group_sizes, allow_incomplete, normalize_rule_weights):
    """Inspect the parameters passed to inference before activation normalizes the weights."""
    flat, inputs = _unconstrained_case()
    with patch("desdeo_brb.jax_backend.full_inference_jax", wraps=full_inference_jax) as infer:
        full_inference_jax_unconstrained(
            flat,
            **inputs,
            group_sizes=group_sizes,
            allow_incomplete=allow_incomplete,
            normalize_rule_weights=normalize_rule_weights,
        )

    n, grades = inputs["n_rules"], inputs["n_consequents"]
    cuts = np.cumsum([n * grades, n, n * inputs["n_attributes"]])
    logits, raw_rules, raw_attributes, _ = np.split(np.asarray(flat), cuts)
    beliefs, rules, attributes, refs = np.split(np.asarray(infer.call_args.args[0]), cuts)

    start = 0
    for size in group_sizes or (grades,):
        block = beliefs.reshape(n, grades)[:, start : start + size]
        assert np.all(block > 0)
        if allow_incomplete:
            # The missing mass is the probability of a hidden grade with logit zero.
            raw = logits.reshape(n, grades)[:, start : start + size]
            assert np.all(block.sum(axis=1) < 1)
            assert_allclose(1 - block.sum(axis=1), 1 / (1 + np.exp(raw).sum(axis=1)))
        else:
            assert_allclose(block.sum(axis=1), 1.0, atol=1e-9)
        start += size

    assert np.all((rules > 0) & (rules < 1))
    if normalize_rule_weights:
        assert_allclose(rules.sum(), 1.0, atol=1e-9)
    else:
        assert_allclose(rules, 1 / (1 + np.exp(-raw_rules)))
    assert np.all(attributes > 0)
    assert_allclose(attributes, np.logaddexp(0, raw_attributes))
    assert_allclose(refs, [-1, 1, 0, 1, 2])


def test_unconstrained_inference_jit_and_grad():
    """The optimizer can differentiate through the compiled multi-output prediction."""
    flat, inputs = _unconstrained_case()
    inputs.update(group_sizes=(2, 3), normalize_rule_weights=False, allow_incomplete=True)
    output = full_inference_jax_unconstrained_jit(flat, **inputs)
    assert output.shape == (2, 2)
    assert_allclose(output, full_inference_jax_unconstrained(flat, **inputs), atol=1e-9)

    def loss(params):
        return jnp.sum(full_inference_jax_unconstrained_jit(params, **inputs) ** 2)

    grad = jax.grad(loss)(flat)
    assert grad.shape == flat.shape
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.any(grad != 0)


def test_backends_agree_when_a_utility_function_is_given():
    """A utility function must not change which backend you happen to use.

    The JAX output path takes utilities rather than raw referential values,
    because an arbitrary Python callable cannot be traced. Before that was
    wired up, passing utility_fn together with backend="jax" was silently
    ignored and the two backends disagreed.
    """
    from desdeo_brb.brb import BRBModel
    from desdeo_brb.models import RuleBase

    precedent_rv = [np.array([0.0, 1.0])]
    consequent_rv = np.array([0.0, 0.5, 1.0])
    rule_base = RuleBase(
        precedent_referential_values=precedent_rv,
        consequent_referential_values=consequent_rv,
        belief_degrees=np.array([[0.6, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        rule_weights=np.array([0.5, 0.5]),
        attribute_weights=np.ones((2, 1)),
        rule_antecedent_indices=np.array([[0], [1]]),
    )
    X = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])

    # An offset utility, so that ignoring it is visible in the output.
    def utility(d):
        return 10.0 * d + 5.0

    outputs = {}
    for backend in ("numpy", "jax"):
        model = BRBModel(
            precedent_rv,
            consequent_rv,
            rule_base=rule_base,
            backend=backend,
            utility_fn=utility,
        )
        result = model.predict(X)
        outputs[backend] = result.output
        lower, upper = result.utility_bounds
        assert np.all(lower <= result.output + 1e-9)
        assert np.all(result.output <= upper + 1e-9)

    assert_allclose(outputs["numpy"], outputs["jax"], atol=1e-6)
