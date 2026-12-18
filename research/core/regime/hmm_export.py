"""Export a trained HMM to JSON and run its forward filter without hmmlearn.

The cTrader cBot cannot load a pickled hmmlearn model, so ``export_params``
writes everything it needs (scaler, start/transition probabilities, Gaussian
means and full covariances, and the state -> regime mapping) to plain JSON.

``ForwardFilter`` is the same causal filter the cBot runs in C#: on each new
closed bar it updates P(state | bars so far). Its posterior for the latest bar
equals the last row of hmmlearn's ``predict_proba`` over the same sequence,
which the tests check.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

HMM_FEATURE_COLS: list[str] = ["log_return", "atr_ratio", "realised_vol_20", "volume_ratio"]


def export_params(hmm_model) -> dict:
    """Return a JSON-safe dict describing a trained ``HMMRegimeModel``."""
    if not hmm_model._is_trained or hmm_model._hmm is None or hmm_model._scaler is None:
        raise RuntimeError("HMM is not trained; train it before exporting.")

    hmm = hmm_model._hmm
    if hmm.covariance_type != "full":
        raise ValueError("Only full-covariance HMMs can be exported.")

    n = int(hmm.n_components)
    return {
        "n_states": n,
        "features": list(HMM_FEATURE_COLS),
        "scaler_mean": hmm_model._scaler.mean_.tolist(),
        "scaler_scale": hmm_model._scaler.scale_.tolist(),
        "startprob": hmm.startprob_.tolist(),
        "transmat": hmm.transmat_.tolist(),
        "means": hmm.means_.tolist(),
        "covars": hmm.covars_.tolist(),
        "state_labels": [hmm_model.state_mapping.get(i, "RANGE") for i in range(n)],
    }


class ForwardFilter:
    """Incremental HMM forward filter over raw (unscaled) feature rows."""

    def __init__(self, params: dict) -> None:
        self.n = int(params["n_states"])
        self.mean = np.asarray(params["scaler_mean"], dtype=float)
        self.scale = np.asarray(params["scaler_scale"], dtype=float)
        self.log_start = np.log(np.maximum(np.asarray(params["startprob"], dtype=float), 1e-300))
        self.log_trans = np.log(np.maximum(np.asarray(params["transmat"], dtype=float), 1e-300))
        self.means = np.asarray(params["means"], dtype=float)
        covars = np.asarray(params["covars"], dtype=float)
        self.labels: list[str] = list(params["state_labels"])

        d = self.means.shape[1]
        self._chol = []
        self._log_norm = np.empty(self.n)
        for k in range(self.n):
            L = np.linalg.cholesky(covars[k])
            self._chol.append(L)
            self._log_norm[k] = -0.5 * d * math.log(2 * math.pi) - np.log(np.diag(L)).sum()

        self.log_alpha: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.log_alpha = None

    def _log_emission(self, z: np.ndarray) -> np.ndarray:
        out = np.empty(self.n)
        for k in range(self.n):
            y = np.linalg.solve(self._chol[k], z - self.means[k])
            out[k] = self._log_norm[k] - 0.5 * float(y @ y)
        return out

    def step(self, x_raw) -> np.ndarray:
        """Feed one raw feature row; return the filtered state posterior."""
        z = (np.asarray(x_raw, dtype=float) - self.mean) / self.scale
        log_b = self._log_emission(z)
        if self.log_alpha is None:
            la = self.log_start + log_b
        else:
            m = self.log_alpha[:, None] + self.log_trans
            mx = m.max(axis=0)
            la = mx + np.log(np.exp(m - mx).sum(axis=0)) + log_b
        mx = la.max()
        la = la - (mx + math.log(np.exp(la - mx).sum()))
        self.log_alpha = la
        return np.exp(la)

    def label_probs(self, posterior: np.ndarray) -> dict[str, float]:
        """Sum state probabilities that share a regime label."""
        out: dict[str, float] = {}
        for k, p in enumerate(posterior):
            out[self.labels[k]] = out.get(self.labels[k], 0.0) + float(p)
        return out


def filter_sequence(params: dict, X_raw: np.ndarray) -> np.ndarray:
    """Run the forward filter over every row of *X_raw*; return all posteriors."""
    f = ForwardFilter(params)
    return np.vstack([f.step(row) for row in np.asarray(X_raw, dtype=float)])
