"""Data augmentation: transformaciones aleatorias de las imágenes de entrenamiento.

Se aplican SOLO al entrenar, sobre los píxeles originales (0-255), antes de normalizar.
Cada vez que una imagen pasa por aquí sale un poco distinta, así la red ve más variedad.

Uso:
    AUG = dict(shift=4, rotate=8, zoom=0.08, flip=0.5, brightness=20, contrast=0.2, noise=5)
    xb = augment(xb, AUG)

Cualquier clave que no pongas (o que valga 0) no se aplica.
"""
import math

import torch
import torch.nn.functional as F

from src.config import IMG_HEIGHT, IMG_WIDTH


# ---------------------------------------------------------------------------
# Ayudante
# ---------------------------------------------------------------------------
def random_uniform(n, max_value):
    """n números al azar entre -max_value y +max_value."""
    return (torch.rand(n) * 2 - 1) * max_value


# ---------------------------------------------------------------------------
# Transformaciones. Todas reciben y devuelven imágenes de forma (B, 1, 80, 70).
# ---------------------------------------------------------------------------
def random_flip(images, prob):
    """Voltea horizontalmente (espejo) cada imagen con probabilidad `prob`.
    Una cara en espejo sigue siendo la misma persona."""
    flipped = images.flip(dims=[3])                   # dim 3 = ancho (izquierda <-> derecha)
    choose = torch.rand(len(images)) < prob           # True = esta imagen se voltea
    choose = choose.view(-1, 1, 1, 1)                 # forma compatible con las imágenes
    return torch.where(choose, flipped, images)


def random_rotate_shift_zoom(images, rotate=0, shift=0, zoom=0):
    """Gira, desplaza y amplía/reduce cada imagen un poco, al azar.

    rotate: grados máximos de giro (ej. 8 -> entre -8 y +8 grados)
    shift:  píxeles máximos de desplazamiento (ej. 4 -> entre -4 y +4 píxeles)
    zoom:   fracción máxima de zoom (ej. 0.08 -> entre 92 % y 108 % del tamaño)

    PyTorch hace esto con dos funciones:
      - affine_grid: calcula, para cada píxel de la imagen nueva, de qué punto de
        la imagen original tiene que coger el valor (según el giro/desplazamiento/zoom).
      - grid_sample: coge esos valores.
    """
    n = len(images)
    angle = random_uniform(n, rotate) * math.pi / 180     # grados -> radianes
    scale = 1 + random_uniform(n, zoom)
    # affine_grid mide las distancias de -1 a +1 (de un borde al otro),
    # así que un desplazamiento de `shift` píxeles es shift * 2 / tamaño
    dx = random_uniform(n, shift) * 2 / IMG_WIDTH
    dy = random_uniform(n, shift) * 2 / IMG_HEIGHT

    # Matriz de la transformación (una por imagen): giro + zoom en las 2 primeras
    # columnas, desplazamiento en la tercera. Dividir entre `scale` = hacer zoom.
    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale
    ratio = IMG_HEIGHT / IMG_WIDTH                        # corrige que la imagen no es cuadrada
    row1 = torch.stack([cos, -sin * ratio, dx], dim=1)
    row2 = torch.stack([sin / ratio, cos, dy], dim=1)
    matrix = torch.stack([row1, row2], dim=1)             # forma (n, 2, 3)

    grid = F.affine_grid(matrix, images.shape, align_corners=False)

    # Al girar o desplazar quedan huecos en los bordes. grid_sample los rellena
    # con 0, así que restamos el fondo (el píxel más oscuro de cada imagen) antes
    # y lo sumamos después: los huecos quedan del color del fondo, no negros.
    background = images.amin(dim=(1, 2, 3), keepdim=True)
    moved = F.grid_sample(images - background, grid, align_corners=False)
    return moved + background


def random_brightness_contrast(images, brightness=0, contrast=0):
    """Cambia la iluminación de cada imagen.

    brightness: cuánto se suma/resta a todos los píxeles (ej. 20 -> entre -20 y +20)
    contrast:   cuánto se multiplica (ej. 0.2 -> entre x0.8 y x1.2)
    """
    n = len(images)
    factor = 1 + random_uniform(n, contrast).view(-1, 1, 1, 1)
    offset = random_uniform(n, brightness).view(-1, 1, 1, 1)
    return images * factor + offset


def random_noise(images, std):
    """Suma ruido gaussiano a cada píxel (std en unidades de píxel, 0-255)."""
    return images + torch.randn_like(images) * std


# ---------------------------------------------------------------------------
# Función principal: la que se llama desde train.py
# ---------------------------------------------------------------------------
def augment(xb, aug):
    """xb: tensor (B, 5600) con píxeles originales. Devuelve otro (B, 5600) transformado."""
    images = xb.view(-1, 1, IMG_HEIGHT, IMG_WIDTH)        # vectores -> imágenes

    if aug.get("flip", 0):
        images = random_flip(images, aug["flip"])

    if aug.get("rotate", 0) or aug.get("shift", 0) or aug.get("zoom", 0):
        images = random_rotate_shift_zoom(images, aug.get("rotate", 0),
                                          aug.get("shift", 0), aug.get("zoom", 0))

    if aug.get("brightness", 0) or aug.get("contrast", 0):
        images = random_brightness_contrast(images, aug.get("brightness", 0),
                                            aug.get("contrast", 0))

    if aug.get("noise", 0):
        images = random_noise(images, aug["noise"])

    # El brillo y el ruido pueden sacar píxeles fuera de 0-255: los recortamos,
    # porque las imágenes reales (las de test) siempre están en ese rango.
    images = images.clamp(0, 255)

    return images.reshape(len(xb), -1)                    # imágenes -> vectores
