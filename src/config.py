"""Constantes, rutas y semillas que usa todo el proyecto."""
import random
from pathlib import Path

import numpy as np
import torch

# Datos
IMG_HEIGHT = 80      # alto de cada imagen en píxeles
IMG_WIDTH = 70       # ancho
N_FEATURES = IMG_HEIGHT * IMG_WIDTH   # 5600 valores por imagen
N_CLASSES = 40       # 40 personas

# Rutas (relativas a la carpeta raíz del proyecto, funcionen desde donde se ejecute)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models"
CHECKPOINT2_CSV = RESULTS_DIR / "results_checkpoint2.csv"   # resultados de todos los notebooks del checkpoint 2


def set_seed(seed):
    """Fija todas las semillas para que los resultados sean reproducibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
