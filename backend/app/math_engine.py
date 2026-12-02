"""Reference NumPy LSTM mathematical engine matching the TypeScript canonical convention."""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def lstm_step_numpy(
    x_t: list[float],
    h_prev: list[float],
    c_prev: list[float],
    W_f: list[list[float]],
    b_f: list[float],
    W_i: list[list[float]],
    b_i: list[float],
    W_c: list[list[float]],
    b_c: list[float],
    W_o: list[list[float]],
    b_o: list[float],
) -> dict:
    x = np.asarray(x_t, dtype=np.float64)
    h = np.asarray(h_prev, dtype=np.float64)
    c = np.asarray(c_prev, dtype=np.float64)
    z = np.concatenate([h, x])

    a_f = np.asarray(W_f, dtype=np.float64) @ z + np.asarray(b_f, dtype=np.float64)
    f_t = sigmoid(a_f)

    a_i = np.asarray(W_i, dtype=np.float64) @ z + np.asarray(b_i, dtype=np.float64)
    i_t = sigmoid(a_i)

    a_c = np.asarray(W_c, dtype=np.float64) @ z + np.asarray(b_c, dtype=np.float64)
    c_tilde = np.tanh(a_c)

    retained = f_t * c
    added = i_t * c_tilde
    c_t = retained + added

    a_o = np.asarray(W_o, dtype=np.float64) @ z + np.asarray(b_o, dtype=np.float64)
    o_t = sigmoid(a_o)

    tanh_c = np.tanh(c_t)
    h_t = o_t * tanh_c

    return {
        "z_t": z.tolist(),
        "a_f": a_f.tolist(),
        "f_t": f_t.tolist(),
        "a_i": a_i.tolist(),
        "i_t": i_t.tolist(),
        "a_C": a_c.tolist(),
        "C_tilde": c_tilde.tolist(),
        "retainedMemory": retained.tolist(),
        "addedMemory": added.tolist(),
        "C_t": c_t.tolist(),
        "a_o": a_o.tolist(),
        "o_t": o_t.tolist(),
        "tanhC": tanh_c.tolist(),
        "h_t": h_t.tolist(),
    }
