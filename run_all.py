"""Script único que reproduce el modelo final y genera modelo.onnx.

Es lo que pediría el profesor si quiere comprobar el trabajo (sección 8 del PDF).
Ahora mismo entrena el baseline; cuando tengáis el modelo final, cambiad aquí
su configuración y añadid lo necesario para reproducir las tablas y figuras del informe.

Uso (desde la carpeta raíz del proyecto):
    python run_all.py
"""
from src.config import MODELS_DIR
from src.experiment import run_experiment
from src.export import export_model

FINAL_CONFIG = dict(
    name="final",
    author="final",
    hidden_sizes=(256,),
    dropout=0.3,
    lr=1e-3,
    weight_decay=0.0,
    batch_size=32,
    epochs=200,
    patience=20,
    seed=0,
)

if __name__ == "__main__":
    run_experiment(**FINAL_CONFIG)
    export_model(MODELS_DIR / "final.pt")
