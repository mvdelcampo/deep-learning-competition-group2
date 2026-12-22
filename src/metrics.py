"""Métricas de la competición.

Todas reciben:
    probs: array (n, 40) con las probabilidades de cada clase
    y:     array (n,) con la clase correcta
"""
import numpy as np


def accuracy(probs, y):
    """Acierto si la clase más probable es la correcta."""
    return float((probs.argmax(axis=1) == y).mean())


def top3_accuracy(probs, y):
    """Acierto si la clase correcta está entre las 3 más probables."""
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return float((top3 == y[:, None]).any(axis=1).mean())


def m1(probs, y):
    """M1 = 0,7 · accuracy + 0,3 · top-3 accuracy (más alto = mejor)."""
    return 0.7 * accuracy(probs, y) + 0.3 * top3_accuracy(probs, y)


def m2(probs, y):
    """M2 = -media(log p de la clase correcta) (más bajo = mejor).
    Si alguna probabilidad correcta es 0, da infinito."""
    p_correct = probs[np.arange(len(y)), y]
    with np.errstate(divide="ignore"):
        return float(-np.log(p_correct).mean())


def all_metrics(probs, y):
    return {
        "acc": accuracy(probs, y),
        "top3": top3_accuracy(probs, y),
        "M1": m1(probs, y),
        "M2": m2(probs, y),
    }
