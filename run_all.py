"""Script único que reproduce el modelo final y genera modelo.onnx.

Es lo que pediría el profesor si quiere comprobar el trabajo (sección 8 del PDF).
Ahora mismo entrena el baseline; cuando tengáis el modelo final, cambiad aquí
su configuración y añadid lo necesario para reproducir las tablas y figuras del informe.

Uso (desde la carpeta raíz del proyecto):
    python run_all.py
"""
from src.config import MODELS_DIR
from src.experiment import train_final
from src.export import export_model

FINAL_CONFIG = dict(
    name="final",
    hidden_sizes=(256, 256),
    dropout=0.5,
    lr=3e-4,
    weight_decay=1e-3,
    batch_size=32,
    epochs=140,          # media del best_epoch de las 5 semillas (100, 129, 170, 179, 111)
    aug=dict(shift=4),
    seed=0,
)

if __name__ == "__main__":
    train_final(**FINAL_CONFIG)
    export_model(MODELS_DIR / "final.pt")