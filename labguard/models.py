"""Three seeded baselines with one common causal-window interface."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from sklearn.ensemble import IsolationForest


class Detector(Protocol):
    def fit(self, x: np.ndarray) -> None: ...
    def score(self, x: np.ndarray) -> np.ndarray: ...


class Forest:
    def __init__(self, seed: int):
        self.model = IsolationForest(
            n_estimators=100, max_samples=256, random_state=seed, n_jobs=1
        )

    def fit(self, x: np.ndarray) -> None:
        self.model.fit(x.reshape(len(x), -1))

    def score(self, x: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(x.reshape(len(x), -1))


class RollingMAD:
    """Score the current point relative to the preceding samples only."""

    def fit(self, x: np.ndarray) -> None:
        return None

    def score(self, x: np.ndarray) -> np.ndarray:
        before = x[:, :-1, :]
        median = np.median(before, axis=1, keepdims=True)
        mad = np.median(np.abs(before - median), axis=1)
        scale = np.maximum(1.4826 * mad, 0.15)
        return np.max(np.abs(x[:, -1] - median[:, 0]) / scale, axis=1)


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 0.003):
        self.params = params
        self.first = [np.zeros_like(p) for p in params]
        self.second = [np.zeros_like(p) for p in params]
        self.step = 0
        self.lr = lr

    def update(self, gradients: list[np.ndarray]) -> None:
        self.step += 1
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in gradients))
        scale = min(1.0, 5.0 / max(norm, 1e-12))
        for p, m, v, g in zip(
            self.params, self.first, self.second, gradients, strict=True
        ):
            g = g * scale
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            p -= (
                self.lr
                * (m / (1 - 0.9**self.step))
                / (np.sqrt(v / (1 - 0.999**self.step)) + 1e-8)
            )


def train(
    x: np.ndarray,
    params: list[np.ndarray],
    grad: Callable,
    rng: np.random.Generator,
    epochs: int,
) -> None:
    optimizer = Adam(params)
    for _ in range(epochs):
        indices = rng.permutation(len(x))
        for start in range(0, len(indices), 64):
            optimizer.update(grad(x[indices[start : start + 64]]))
    if not all(np.isfinite(v).all() for v in params):
        raise ValueError("Non-finite model parameters.")


class DenseAE:
    """One tanh bottleneck and a linear decoder; score endpoint residual."""

    def __init__(self, seed: int, epochs: int):
        self.seed, self.epochs = seed, epochs

    def fit(self, x: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n = int(np.prod(x.shape[1:]))
        k = min(12, max(2, n // 3))
        self.params = [
            rng.normal(0, 1 / np.sqrt(n), (n, k)),
            np.zeros(k),
            rng.normal(0, 1 / np.sqrt(k), (k, n)),
            np.zeros(n),
        ]

        def grad(batch: np.ndarray) -> list[np.ndarray]:
            value = batch.reshape(len(batch), n)
            w, a, v, b = self.params
            h = np.tanh(value @ w + a)
            e = 2 * (h @ v + b - value) / value.size
            d = (e @ v.T) * (1 - h**2)
            return [value.T @ d, d.sum(axis=0), h.T @ e, e.sum(axis=0)]

        train(x, self.params, grad, rng, self.epochs)

    def score(self, x: np.ndarray) -> np.ndarray:
        w, a, v, b = self.params
        z = x.reshape(len(x), -1)
        reconstructed = (np.tanh(z @ w + a) @ v + b).reshape(x.shape)
        return np.mean((reconstructed[:, -1] - x[:, -1]) ** 2, axis=1)


class LSTM:
    """Single-layer one-step forecaster, trained by full BPTT through each window."""

    def __init__(self, seed: int, epochs: int, hidden: int = 12):
        self.seed, self.epochs, self.hidden = seed, epochs, hidden

    def _init(self, features: int, rng: np.random.Generator) -> None:
        k = self.hidden
        self.params = [
            rng.normal(0, 1 / np.sqrt(features + k), (features, 4 * k)),
            rng.normal(0, 1 / np.sqrt(features + k), (k, 4 * k)),
            np.concatenate((np.zeros(k), np.ones(k), np.zeros(2 * k))),
            rng.normal(0, 1 / np.sqrt(k), (k, features)),
            np.zeros(features),
        ]

    def _forward(
        self, sequence: np.ndarray, cache: bool = False
    ) -> tuple[np.ndarray, list, np.ndarray]:
        w, u, b, v, a = self.params
        h = np.zeros((len(sequence), self.hidden))
        c = np.zeros_like(h)
        history = []
        for x in sequence.swapaxes(0, 1):
            h_old, c_old = h, c
            iz, fz, oz, gz = np.split(x @ w + h @ u + b, 4, axis=1)
            i, f, o = (1 / (1 + np.exp(-np.clip(z, -35, 35))) for z in (iz, fz, oz))
            g = np.tanh(gz)
            c = f * c + i * g
            tanhc = np.tanh(c)
            h = o * tanhc
            if cache:
                history.append((x, h_old, c_old, i, f, o, g, tanhc))
        return h @ v + a, history, h

    def _gradient(self, batch: np.ndarray) -> list[np.ndarray]:
        w, u, b, v, _ = self.params
        target = batch[:, -1]
        y, history, hidden = self._forward(batch[:, :-1], cache=True)
        dy = 2 * (y - target) / target.size
        dv, da = hidden.T @ dy, dy.sum(axis=0)
        dh, dc = dy @ v.T, np.zeros_like(hidden)
        dw, du, db = np.zeros_like(w), np.zeros_like(u), np.zeros_like(b)
        for x, h_old, c_old, i, f, o, g, tanhc in reversed(history):
            dc = dc + dh * o * (1 - tanhc**2)
            gates = np.concatenate(
                (
                    dc * g * i * (1 - i),
                    dc * c_old * f * (1 - f),
                    dh * tanhc * o * (1 - o),
                    dc * i * (1 - g**2),
                ),
                axis=1,
            )
            dw += x.T @ gates
            du += h_old.T @ gates
            db += gates.sum(axis=0)
            dh, dc = gates @ u.T, dc * f
        return [dw, du, db, dv, da]

    def fit(self, x: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        self._init(x.shape[2], rng)
        train(x, self.params, self._gradient, rng, self.epochs)

    def score(self, x: np.ndarray) -> np.ndarray:
        y, _, _ = self._forward(x[:, :-1])
        return np.mean((y - x[:, -1]) ** 2, axis=1)


def detectors(seed: int, epochs: int) -> dict[str, Detector]:
    return {
        "isolation_forest": Forest(seed),
        "dense_autoencoder": DenseAE(seed, epochs),
        "lstm_forecaster": LSTM(seed, epochs),
        "rolling_mad": RollingMAD(),
    }
