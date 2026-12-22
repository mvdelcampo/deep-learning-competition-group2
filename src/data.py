"""Cargar los datos, separar train/validación y normalizar."""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import DATA_DIR


def _load_npz(name):
    """Un .npz es como un diccionario de arrays: devolvemos el primero (y único)."""
    file = np.load(DATA_DIR / name)
    return file[file.files[0]]


def load_data():
    """Devuelve X_train (240, 5600), Y_train (240,) y X_test (160, 5600)."""
    X_train = _load_npz("X_train.npz").astype(np.float32)
    Y_train = _load_npz("Y_train.npz").astype(np.int64)
    X_test = _load_npz("X_test.npz").astype(np.float32)
    return X_train, Y_train, X_test


def train_val_split(X, y, val_per_class=1, seed=0):
    """Separación estratificada: de cada persona se reservan `val_per_class`
    imágenes para validación y el resto se usa para entrenar.

    Con 6 imágenes por persona y val_per_class=1 -> 200 train y 40 validación.
    """
    rng = np.random.default_rng(seed)
    val_idx = []
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]                       # imágenes de la persona c
        val_idx.extend(rng.choice(idx_c, size=val_per_class, replace=False))
    val_idx = np.array(sorted(val_idx))
    train_idx = np.setdiff1d(np.arange(len(y)), val_idx)  # todas las demás
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def normalization_stats(X_train):
    """Media y desviación de cada píxel, calculadas SOLO con train.
    (La misma normalización que se usa en el ejemplo)"""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-6   # +1e-6 para no dividir entre 0
    return mean, std


def normalize(X, mean, std):
    return (X - mean) / std


def make_loader(X, y, batch_size, shuffle):
    """Convierte arrays de NumPy en un DataLoader de PyTorch."""
    dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
