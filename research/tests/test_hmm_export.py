"""The exported JSON must reproduce hmmlearn's posterior without hmmlearn.

The cBot runs ForwardFilter's logic in C#; if this test passes, the Python
side of that bridge is right.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from core.regime.hmm_export import HMM_FEATURE_COLS, ForwardFilter, export_params, filter_sequence
from core.regime.hmm_model import HMMRegimeModel


def _regime_data(seed: int = 7, n: int = 1500) -> np.ndarray:
    """Four blocks with different return/volatility profiles."""
    rng = np.random.default_rng(seed)
    blocks = []
    for mu, sd, atr, vol in [(0.002, 0.004, 1.0, 1.0), (0.0, 0.002, 0.7, 0.8),
                             (-0.002, 0.004, 1.1, 1.1), (0.0, 0.012, 1.8, 1.9)]:
        m = n // 4
        blocks.append(np.column_stack([
            rng.normal(mu, sd, m),
            rng.normal(atr, 0.08, m),
            np.abs(rng.normal(sd * 40, sd * 5, m)),
            np.abs(rng.normal(vol, 0.2, m)),
        ]))
    return np.vstack(blocks)


@pytest.fixture(scope="module")
def trained():
    X = _regime_data()
    model = HMMRegimeModel(n_states=4, symbol="TEST_M15", n_iter=100)
    model.train(X, feature_names=list(HMM_FEATURE_COLS))
    return model, X


def test_export_is_json_round_trippable(trained):
    model, _ = trained
    params = json.loads(json.dumps(export_params(model)))
    assert params["n_states"] == 4
    assert len(params["state_labels"]) == 4
    assert np.allclose(np.sum(params["transmat"], axis=1), 1.0)
    assert np.array(params["covars"]).shape == (4, 4, 4)


def test_forward_filter_matches_hmmlearn_last_row(trained):
    """At the latest bar, hmmlearn's smoothed posterior equals the filtered one."""
    model, X = trained
    params = export_params(model)
    for end in (50, 400, 900, len(X)):
        ref = model._hmm.predict_proba(model._scaler.transform(X[:end]))[-1]
        ours = filter_sequence(params, X[:end])[-1]
        assert np.allclose(ours, ref, atol=1e-6), (end, ours, ref)


def test_incremental_steps_equal_batch(trained):
    model, X = trained
    params = export_params(model)
    batch = filter_sequence(params, X[:300])
    f = ForwardFilter(params)
    for i, row in enumerate(X[:300]):
        assert np.allclose(f.step(row), batch[i])


def test_label_probs_sum_to_one(trained):
    model, X = trained
    f = ForwardFilter(export_params(model))
    post = f.step(X[0])
    probs = f.label_probs(post)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
