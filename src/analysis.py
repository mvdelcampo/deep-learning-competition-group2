"""Leer y resumir los resultados del checkpoint 2 (results/results_checkpoint2.csv).

Cada configuración se entrena con varias semillas y se apunta como una fila por
semilla, con nombre "<config>_s<semilla>" (por ejemplo "base_s0", "base_s1"...).
Estas funciones agrupan esas filas por configuración para comparar medias.

Uso:
    summarize("base")                  # medias de M1 y M2 por configuración
    by_seed("base")                    # tabla configuración x semilla
    seeds_better(by_seed(), "base")    # en cuántas semillas mejora a "base"
"""
import pandas as pd

from src.config import CHECKPOINT2_CSV


def load_runs(prefix="", csv_path=CHECKPOINT2_CSV):
    """Lee el CSV y se queda con las ejecuciones cuyo nombre empieza por `prefix`."""
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates("name", keep="last")                      # si repetiste una ejecución, la última
    df["config"] = df["name"].str.replace(r"_s\d+$", "", regex=True)  # quita "_s0", "_s1"...
    return df[df["config"].str.startswith(prefix)]


def summarize(prefix="", csv_path=CHECKPOINT2_CSV):
    """Una fila por configuración: medias, desviación y la best_epoch más alta.
    Ordenada por M2 medio (más bajo = mejor)."""
    df = load_runs(prefix, csv_path)
    out = df.groupby("config").agg(
        acc=("val_acc", "mean"),
        acc_std=("val_acc", "std"),
        M1=("val_M1", "mean"),
        M1_std=("val_M1", "std"),
        M2=("val_M2", "mean"),
        M2_std=("val_M2", "std"),
        best_epoch_max=("best_epoch", "max"),
        n_seeds=("seed", "count"),
    )
    return out.sort_values("M2").round(3)


def by_seed(prefix="", metric="val_M2", csv_path=CHECKPOINT2_CSV):
    """Tabla configuración x semilla, para comparar semilla a semilla
    (con la misma semilla, las fotos de validación son las mismas)."""
    return load_runs(prefix, csv_path).pivot_table(index="config", columns="seed", values=metric).round(3)


def seeds_better(table, ref, lower_is_better=True):
    """En cuántas semillas cada configuración mejora a la configuración `ref`.

    `table` es una tabla de by_seed(). Para M2 (por defecto) mejorar es bajar;
    para M1 o accuracy, pasar lower_is_better=False.
    """
    ref_row = table.loc[ref]
    better = table.lt(ref_row) if lower_is_better else table.gt(ref_row)
    return better.sum(axis=1).sort_values(ascending=False)
