"""Arquitecturas de red. Solo redes totalmente conectadas (MLP)."""
from torch import nn

from src.config import N_CLASSES, N_FEATURES


class MLP(nn.Module):
    """MLP configurable.

    hidden_sizes: neuronas de cada capa oculta, por ejemplo (512, 256).
    dropout:      probabilidad de dropout después de cada capa oculta.
    norm:         None, "batch" (BatchNorm) o "layer" (LayerNorm), después de cada Linear.
    input_norm:   si True, cada imagen se normaliza con su propia media y desviación
                  antes de entrar en la red.

    Cada capa oculta es: Linear -> [Norm] -> ReLU -> Dropout.
    """

    def __init__(self, hidden_sizes=(256,), dropout=0.3, norm=None, input_norm=False, residual=False):
        super().__init__()
        self.input_norm = input_norm
        self.residual = residual
        self.block_size = 3 if norm is None else 4
        layers = []
        n_in = N_FEATURES
        for n_out in hidden_sizes:
            layers.append(nn.Linear(n_in, n_out))
            if norm == "batch":
                layers.append(nn.BatchNorm1d(n_out))
            elif norm == "layer":
                layers.append(nn.LayerNorm(n_out))
            elif norm is not None:
                raise ValueError(f"norm desconocida: {norm}")
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            n_in = n_out
        layers.append(nn.Linear(n_in, N_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if self.input_norm:   # media 0 y desviación 1 dentro de cada imagen
            x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)

        # 1. Without residual connections: same network as before
        if not self.residual:
            return self.net(x)

        # 2. With residual connections: go through the hidden layers block by block
        layers = list(self.net)
        hidden, output = layers[:-1], layers[-1]
        for i in range(0, len(hidden), self.block_size):
            out = x
            for layer in hidden[i:i + self.block_size]:   # Linear -> [Norm] -> ReLU -> Dropout
                out = layer(out)
            if out.shape == x.shape:   # same size -> the input can be added
                out = x + out
            x = out

        # 3. Output layer (logits)
        return output(x)