"""Data augmentation: transformaciones aleatorias de las imágenes de entrenamiento.

Se aplican SOLO al entrenar, sobre los píxeles originales (0-255), antes de normalizar.
Cada vez que una imagen pasa por aquí sale un poco distinta, así la red ve más variedad.

Uso:
    AUG = dict(shift=4, rotate=8, zoom=0.08, flip=0.5, brightness=20,
               contrast=0.2, noise=5, cutout=10, crop=4)
    xb = augment(xb, AUG)

    # CutMix necesita las etiquetas y la proporción real de cada imagen:
    AUG = dict(cutmix=1.0)
    xb, ya, yb_mix, lam = augment(xb, AUG, yb)
    # Después de normalizar xb y calcular logits = model(xb):
    # loss = lam * loss_fn(logits, ya) + (1 - lam) * loss_fn(logits, yb_mix)

Cualquier clave que no pongas (o que valga 0) no se aplica.
cutout: lado del cuadrado eliminado (en píxeles).
crop: número de píxeles que se reduce en cada dimensión antes de redimensionar.
cutmix: parámetro alpha de la distribución Beta(alpha, alpha).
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
# Transformaciones. Las imágenes tienen forma (B, 1, 80, 70).
# CutMix devuelve además las etiquetas y la proporción de mezcla.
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


def random_cutout(images, size):
    """Oculta un cuadrado de size x size píxeles en cada imagen.

    La posición cambia al azar y se rellena con 0 (negro).
    No modifica las etiquetas ni las dimensiones originales.
    """
    n, _, h, w = images.shape
    if int(size) != size or not 0 <= size <= min(h, w):
        raise ValueError("cutout debe ser un entero entre 0 y min(alto, ancho).")
    size = int(size)
    if size == 0:
        return images

    # Se elige una esquina superior izquierda distinta para cada imagen.
    tops = torch.randint(0, h - size + 1, (n,)).tolist()
    lefts = torch.randint(0, w - size + 1, (n,)).tolist()

    result = images.clone()
    for i, (top, left) in enumerate(zip(tops, lefts)):
        result[i, :, top:top + size, left:left + size] = 0

    return result


def random_crop(images, pixels):
    """Recorta cada imagen al azar y vuelve al tamaño original.

    pixels: reducción del alto y del ancho del recorte,
    ej. 4 -> recorte de 76 x 66 y resize a 80 x 70.
    """
    n, _, h, w = images.shape
    if int(pixels) != pixels or not 0 <= pixels < min(h, w):
        raise ValueError("crop debe ser un entero entre 0 y min(alto, ancho) - 1.")
    pixels = int(pixels)
    if pixels == 0 or n == 0:
        return images

    crop_h = h - pixels
    crop_w = w - pixels
    tops = torch.randint(0, pixels + 1, (n,)).tolist()
    lefts = torch.randint(0, pixels + 1, (n,)).tolist()

    # Todos los recortes tienen las mismas dimensiones; se redimensionan juntos.
    cropped = torch.stack([
        images[i, :, top:top + crop_h, left:left + crop_w]
        for i, (top, left) in enumerate(zip(tops, lefts))
    ])
    return F.interpolate(cropped, size=(h, w), mode="bilinear",
                         align_corners=False)


def random_cutmix(images, labels, alpha=1.0):
    """Sustituye una región rectangular por la de otra imagen del batch.

    alpha: parámetro de la distribución Beta(alpha, alpha).
    Devuelve imágenes mezcladas, etiquetas originales, etiquetas de las
    imágenes donantes y lam (fracción de píxeles de la imagen original).
    """
    n, _, h, w = images.shape
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("cutmix debe ser un alpha finito y no negativo.")
    if labels is None or len(labels) != n:
        raise ValueError("CutMix requiere una etiqueta por imagen.")
    if alpha == 0 or n < 2:
        return images, labels, labels, 1.0

    # Elegimos la proporción inicial y permutamos las imágenes del batch.
    lam = torch.distributions.Beta(float(alpha), float(alpha)).sample().item()
    perm = torch.randperm(n, device=images.device)
    ratio = math.sqrt(1 - lam)

    cut_h = int(h * ratio)
    cut_w = int(w * ratio)
    cy = torch.randint(0, h, (1,)).item()
    cx = torch.randint(0, w, (1,)).item()

    # Recortamos las coordenadas para no salir de la imagen.
    y1 = max(0, cy - cut_h // 2)
    y2 = min(h, cy + (cut_h - cut_h // 2))
    x1 = max(0, cx - cut_w // 2)
    x2 = min(w, cx + (cut_w - cut_w // 2))

    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]

    # Recalculamos lam según el área que realmente se ha sustituido.
    lam = 1.0 - (y2 - y1) * (x2 - x1) / (h * w)
    return mixed, labels, labels[perm.to(labels.device)], lam


# ---------------------------------------------------------------------------
# Función principal: la que se llama desde train.py
# ---------------------------------------------------------------------------
def augment(xb, aug, yb=None):
    """xb: tensor (B, 5600) con píxeles originales.

    Sin yb devuelve solo las imágenes transformadas (B, 5600), como antes.
    Con yb devuelve (xb, ya, yb_mix, lam), incluso si CutMix está desactivado.
    Para activar CutMix es obligatorio pasar las etiquetas del batch.
    """
    if aug.get("cutmix", 0) and yb is None:
        raise ValueError("Para usar CutMix llama a augment(xb, aug, yb).")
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

    if aug.get("crop", 0):
        images = random_crop(images, aug["crop"])

    if aug.get("cutout", 0):
        images = random_cutout(images, aug["cutout"])

    # CutMix se aplica al final, porque combina imágenes y etiquetas.
    ya, yb_mix, lam = yb, yb, 1.0
    if aug.get("cutmix", 0):
        images, ya, yb_mix, lam = random_cutmix(images, yb, aug["cutmix"])

    # El brillo y el ruido pueden sacar píxeles fuera de 0-255: los recortamos,
    # porque las imágenes reales (las de test) siempre están en ese rango.
    images = images.clamp(0, 255)

    xb = images.reshape(len(xb), IMG_HEIGHT * IMG_WIDTH)  # imágenes -> vectores
    if yb is None:
        return xb
    return xb, ya, yb_mix, lam
