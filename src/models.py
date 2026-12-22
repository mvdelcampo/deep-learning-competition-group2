"""Arquitecturas de red. Solo redes totalmente conectadas (MLP)."""
from torch import nn

from src.config import N_CLASSES, N_FEATURES


class MLP(nn.Module):
    """MLP configurable.

    hidden_sizes: neuronas de cada capa oculta, por ejemplo (512, 256).
    dropout:      probabilidad de dropout después de cada capa oculta.

    Cada capa oculta es: Linear -> ReLU -> Dropout.
    La salida son 40 logits (sin softmax: CrossEntropyLoss ya lo aplica).
    """

    def __init__(self, hidden_sizes=(256,), dropout=0.3):
        super().__init__()
        layers = []
        n_in = N_FEATURES
        for n_out in hidden_sizes:
            layers.append(nn.Linear(n_in, n_out))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            n_in = n_out
        layers.append(nn.Linear(n_in, N_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
