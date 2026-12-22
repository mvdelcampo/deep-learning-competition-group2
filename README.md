# Deep Learning competition — MLP

Clasificación de caras (40 personas) con una red totalmente conectada (MLP).
Cada imagen es un vector de 5600 píxeles (80 alto × 70 ancho, escala de grises 0–255).

## Estructura

| Carpeta / archivo | Qué contiene |
|---|---|
| `data/` | `X_train.npz`, `Y_train.npz`, `X_test.npz` |
| `starter_kit/` | Código del profesor. **No se modifica.** |
| `src/config.py` | Constantes, rutas y `set_seed()` |
| `src/data.py` | Cargar datos, separar train/validación, normalizar |
| `src/models.py` | Clase `MLP` configurable |
| `src/metrics.py` | accuracy, top-3, M1 y M2 |
| `src/train.py` | Bucle de entrenamiento con early stopping |
| `src/experiment.py` | `run_experiment()`: entrena, evalúa y guarda una fila en el CSV |
| `src/export.py` | Exporta un modelo guardado a `modelo.onnx` + `.zip` |
| `notebooks/` | EDA, baseline y análisis de resultados |
| `results/` | `results_<nombre>.csv` (uno por persona) y `figures/` |
| `models/` | Pesos `.pt` y `modelo.onnx` (git los ignora) |
| `report/` | Informe final (máx. 3 páginas) |
| `run_all.py` | Script único que reproduce el modelo final |

## Instalación

```
pip install -r requirements.txt
```

## Uso rápido

1. Abrir `notebooks/02_baseline.ipynb` y ejecutarlo: entrena un MLP sencillo,
   guarda el modelo en `models/` y una fila en `results/results_<nombre>.csv`.
2. Exportar y validar el ONNX (desde la carpeta raíz):
   ```
   python -m src.export models/baseline.pt
   python starter_kit/validar_onnx.py models/modelo.onnx data/X_train.npz data/Y_train.npz
   ```
3. Subir `models/modelo.zip` a Codabench.

## Ramas

- `main`: solo código que funciona y todos usamos.
- `exp/<nombre>-<idea>`: una rama por persona y por idea (ej. `exp/ana-dropout`).
- Lo que mejora se lleva a `main` con un Pull Request que revisa otro compañero.
