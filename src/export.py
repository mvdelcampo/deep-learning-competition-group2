"""Exportar un modelo guardado (models/<name>.pt) a ONNX para Codabench.

Reutiliza el código (starter_kit/exportar_onnx.py):
  - ModeloParaEntrega: mete la normalización y el softmax dentro del modelo
  - exportar_a_onnx:   guarda todo en un único archivo .onnx

Uso (desde la carpeta raíz del proyecto):
    python -m src.export models/baseline.pt
"""
import sys
import zipfile

import torch

from src.config import MODELS_DIR, ROOT
from src.models import MLP

sys.path.append(str(ROOT / "starter_kit"))
from exportar_onnx import ModeloParaEntrega, exportar_a_onnx  # noqa: E402


def export_model(checkpoint_path):
    # 1. Reconstruir la red con la misma arquitectura y cargar los pesos
    ckpt = torch.load(checkpoint_path, weights_only=False)
    model = MLP(ckpt["hidden_sizes"], ckpt["dropout"],
            norm=ckpt.get("norm"), input_norm=ckpt.get("input_norm", False),
            residual=ckpt.get("residual", False))
    model.load_state_dict(ckpt["state_dict"])

    # 2. Envolverla con la normalización + softmax y exportar
    final = ModeloParaEntrega(model, ckpt["mean"], ckpt["std"])
    final.eval()
    onnx_path = MODELS_DIR / "modelo.onnx"     # el nombre tiene que ser exactamente este
    exportar_a_onnx(final, str(onnx_path))

    # 3. ZIP con SOLO modelo.onnx, sin carpetas (lo que pide Codabench)
    zip_path = MODELS_DIR / "modelo.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(onnx_path, arcname="modelo.onnx")

    print(f"Exportado: {onnx_path}\nZIP para Codabench: {zip_path}")
    return onnx_path


if __name__ == "__main__":
    export_model(sys.argv[1])
