"""Lanzar un experimento completo y apuntarlo en un CSV de resultados.

Checkpoint 1: results/results_<author>.csv (pasando author=...).
Checkpoint 2: results/results_checkpoint2.csv (con run_seeds, sin author)."""
from datetime import datetime

import pandas as pd
import torch 
from torch import nn

from src.config import CHECKPOINT2_CSV, MODELS_DIR, RESULTS_DIR, set_seed
from src.data import load_data, normalization_stats, normalize, train_val_split, make_loader
from src.metrics import all_metrics
from src.models import MLP
from src.train import fit, predict_proba, train_one_epoch


def run_experiment(name, author=None, hidden_sizes=(256,), dropout=0.3,
                   lr=1e-3, weight_decay=0.0, batch_size=32,
                   epochs=200, patience=20, val_per_class=1, seed=0,
                   warmup_epochs=0, decay_epoch=None, decay_gamma=0.1,
                   aug=None, csv_path=None, norm=None, input_norm=False, residual=False):
    """Entrena un MLP con esta configuración y guarda:
      - los pesos en models/<name>.pt
      - una fila con la configuración y las métricas en `csv_path`
        (si no se indica: results/results_<author>.csv)
    Devuelve (model, history, val_metrics).
    """
    set_seed(seed)

    # 1. Datos
    X, y, _ = load_data()
    X_tr, y_tr, X_val, y_val = train_val_split(X, y, val_per_class, seed)
    mean, std = normalization_stats(X_tr)
    X_tr, X_val = normalize(X_tr, mean, std), normalize(X_val, mean, std)

    # 2. Modelo y entrenamiento
    model = MLP(hidden_sizes, dropout, norm=norm, input_norm=input_norm, residual=residual)
    history, best_epoch = fit(model, X_tr, y_tr, X_val, y_val,
                              lr=lr, weight_decay=weight_decay, batch_size=batch_size,
                              epochs=epochs, patience=patience,
                              warmup_epochs=warmup_epochs, decay_epoch=decay_epoch,
                              decay_gamma=decay_gamma,
                              aug=aug, mean=mean, std=std)

    # 3. Métricas en validación con los mejores pesos
    val_metrics = all_metrics(predict_proba(model, X_val), y_val)

    # 4. Guardar el modelo (con la normalización, que hace falta para exportar)
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "hidden_sizes": hidden_sizes, "dropout": dropout,
                "mean": mean, "std": std, 
                "norm": norm, "input_norm": input_norm,
                "residual": residual},
               MODELS_DIR / f"{name}.pt")

    # 5. Apuntar el experimento en el CSV de esta persona
    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "name": name,
           "hidden_sizes": str(hidden_sizes), "dropout": dropout, "lr": lr,
           "weight_decay": weight_decay, "batch_size": batch_size,
           "val_per_class": val_per_class, "seed": seed, "best_epoch": best_epoch,
            "warmup_epochs": warmup_epochs, "decay_epoch": decay_epoch, "decay_gamma": decay_gamma,
            "aug": str(aug),
            "norm": norm, "input_norm": input_norm, "residual": residual,
           **{f"val_{k}": round(v, 4) for k, v in val_metrics.items()}}
    RESULTS_DIR.mkdir(exist_ok=True)
    if csv_path is None:
        if author is None:
            raise ValueError("Indica author=... o csv_path=...")
        csv_path = RESULTS_DIR / f"results_{author}.csv"

    new_row = pd.DataFrame([row])
    if csv_path.exists():      # leer lo anterior y juntar: así se admiten columnas nuevas
        new_row = pd.concat([pd.read_csv(csv_path), new_row], ignore_index=True)
    new_row.to_csv(csv_path, index=False)

    print(f"[{name}] best epoch {best_epoch} | " +
          " | ".join(f"{k} {v:.3f}" for k, v in val_metrics.items()))
    return model, history, val_metrics

def run_seeds(name, seeds, **config):
    """Checkpoint 2: lanza run_experiment con la misma configuración para cada semilla.
    Cada ejecución se guarda como "<name>_s<semilla>" en results/results_checkpoint2.csv."""
    for seed in seeds:
        run_experiment(name=f"{name}_s{seed}", seed=seed, csv_path=CHECKPOINT2_CSV, **config)


def train_final(name, hidden_sizes, dropout, lr, weight_decay, batch_size, epochs,
                aug=None, seed=0, norm=None, input_norm=False, residual=False):
    """Entrena el modelo final con las 240 imágenes (sin validación), durante un
    número fijo de épocas, y lo guarda en models/<name>.pt para exportarlo."""
    set_seed(seed)

    # 1. Datos: todo train, normalizado con la media y la desviación de las 240 imágenes
    X, y, _ = load_data()
    mean, std = normalization_stats(X)
    loader = make_loader(normalize(X, mean, std), y, batch_size, shuffle=True)

    # 2. Modelo y entrenamiento (mismo bucle que fit, pero sin early stopping)
    model = MLP(hidden_sizes, dropout, norm=norm, input_norm=input_norm, residual=residual)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    mean_t, std_t = torch.tensor(mean), torch.tensor(std)
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, loader, loss_fn, optimizer, aug, mean_t, std_t)
    print(f"[{name}] {epochs} épocas | train_loss final {train_loss:.4f}")

    # 3. Guardar igual que run_experiment, para que export_model lo pueda leer
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "hidden_sizes": hidden_sizes, "dropout": dropout,
                "mean": mean, "std": std,
                "norm": norm, "input_norm": input_norm,
                "residual": residual},
               MODELS_DIR / f"{name}.pt")
    return model