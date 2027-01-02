"""Entrenamiento: una época, predicción y bucle completo con early stopping."""
import copy

import torch
from torch import nn

from src.data import make_loader
from src.metrics import all_metrics

from src.augment import augment


def train_one_epoch(model, loader, loss_fn, optimizer,
                    aug=None, mean=None, std=None):
    """Entrena el modelo durante una época y devuelve la pérdida media."""

    model.train()
    total_loss = 0.0

    for xb, yb in loader:
        ya, yb_mix, lam = yb, yb, 1.0

        # Data augmentation
        if aug:
            # Deshacer la normalización
            pixels = xb * std + mean

            # Aplicar las transformaciones
            pixels, ya, yb_mix, lam = augment(pixels, aug, yb)

            # Volver a normalizar
            xb = (pixels - mean) / std

        # Reiniciar gradientes
        optimizer.zero_grad()

        # Forward pass
        logits = model(xb)

        # Calcular la pérdida
        if lam == 1.0:
            loss = loss_fn(logits, ya)
        else:
            loss = (
                lam * loss_fn(logits, ya)
                + (1 - lam) * loss_fn(logits, yb_mix)
            )

        # Backpropagation
        loss.backward()

        # Actualizar parámetros
        optimizer.step()

        # Acumular pérdida
        total_loss += loss.item() * len(xb)

    return total_loss / len(loader.dataset)


def predict_proba(model, X):
    """Probabilidades (n, 40) para un array X ya normalizado."""
    model.eval()                        # desactiva dropout
    with torch.no_grad():
        logits = model(torch.tensor(X))
        return torch.softmax(logits, dim=1).numpy()


def fit(model, X_tr, y_tr, X_val, y_val,
        lr=1e-3, weight_decay=0.0, batch_size=32, epochs=200, patience=20,
        warmup_epochs=0, decay_epoch=None, decay_gamma=0.1,
        aug=None, mean=None, std=None):
    """Entrena con Adam y CrossEntropyLoss.

    Early stopping: nos quedamos con los pesos de la época con menor M2 en
    validación y paramos si pasan `patience` épocas sin mejorar.

    Devuelve el historial: una lista con un diccionario por época.
    """
    loader = make_loader(X_tr, y_tr, batch_size, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    if aug:
        mean, std = torch.tensor(mean), torch.tensor(std)

    # Learning rate scheduler (opcional): se puede usar uno, otro o los dos
    schedulers = []
    if warmup_epochs > 0:      # warm-up: empieza en lr*0.1 y sube hasta lr en `warmup_epochs` épocas
        schedulers.append(torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup_epochs))
    if decay_epoch:            # decay: en la época `decay_epoch` el lr se multiplica por `decay_gamma`
        schedulers.append(torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[decay_epoch], gamma=decay_gamma))

    history = []
    best_m2 = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, loader, loss_fn, optimizer, aug, mean, std)
        
        for scheduler in schedulers:   # una vez por época
            scheduler.step()

        val = all_metrics(predict_proba(model, X_val), y_val)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}})

        if val["M2"] < best_m2:
            best_m2 = val["M2"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)   # volvemos a los mejores pesos
    return history, best_epoch
