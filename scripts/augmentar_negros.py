"""
Augmentación de imágenes de habaneros negros.
Genera múltiples variantes de las pocas imágenes existentes
para balancear el dataset antes de reentrenar.

Uso:
    python scripts/augmentar_negros.py

Las imágenes y labels aumentados se guardan directamente
en data/habanero_data/train/images/ y train/labels/
"""

import os
import glob
import uuid
import cv2
import numpy as np
import albumentations as A

# ── rutas ──────────────────────────────────────────────────
RUTA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
RUTA_RAIZ = os.path.dirname(RUTA_SCRIPT)
RUTA_TRAIN_IMG = os.path.join(RUTA_RAIZ, "data", "habanero_data", "train", "images")
RUTA_TRAIN_LBL = os.path.join(RUTA_RAIZ, "data", "habanero_data", "train", "labels")

# clase objetivo
CLASE_NEGRO = 2

# cuántas variantes generar por cada imagen original
VARIANTES_POR_IMAGEN = 25

# ── funciones auxiliares ───────────────────────────────────

def leer_label(ruta_txt):
    """Lee un archivo de labels YOLO segmentación.
    Retorna lista de (class_id, [(x1,y1), (x2,y2), ...])
    """
    objetos = []
    with open(ruta_txt, "r") as f:
        contenido = f.read().strip()
        if not contenido:
            return objetos
        for linea in contenido.split("\n"):
            partes = linea.strip().split()
            if len(partes) < 5:
                continue
            clase = int(partes[0])
            coords = list(map(float, partes[1:]))
            # agrupar en pares (x, y)
            puntos = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]
            objetos.append((clase, puntos))
    return objetos


def escribir_label(ruta_txt, objetos):
    """Escribe labels en formato YOLO segmentación."""
    with open(ruta_txt, "w") as f:
        for clase, puntos in objetos:
            coords_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in puntos)
            f.write(f"{clase} {coords_str}\n")


def encontrar_imagenes_negro():
    """Encuentra todas las imágenes de train que contienen habaneros negros."""
    imagenes = []
    for txt_path in glob.glob(os.path.join(RUTA_TRAIN_LBL, "*.txt")):
        objetos = leer_label(txt_path)
        tiene_negro = any(clase == CLASE_NEGRO for clase, _ in objetos)
        if tiene_negro:
            nombre_base = os.path.splitext(os.path.basename(txt_path))[0]
            img_path = os.path.join(RUTA_TRAIN_IMG, nombre_base + ".jpg")
            if os.path.exists(img_path):
                imagenes.append((img_path, txt_path))
    return imagenes


def crear_pipeline_augmentacion():
    """Crea el pipeline de augmentaciones variadas."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=30, border_mode=cv2.BORDER_REFLECT_101, p=0.7),
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.8
        ),
        A.HueSaturationValue(
            hue_shift_limit=15,
            sat_shift_limit=30,
            val_shift_limit=25,
            p=0.7
        ),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1),
            A.MedianBlur(blur_limit=5, p=1),
            A.GaussNoise(p=1),
        ], p=0.3),
        A.RandomScale(scale_limit=0.2, p=0.4),
        A.PadIfNeeded(
            min_height=640, min_width=640,
            border_mode=cv2.BORDER_REFLECT_101
        ),
        A.CenterCrop(height=640, width=640),
    ],
    keypoint_params=A.KeypointParams(
        format="xy",
        remove_invisible=False,
        check_each_transform=False
    ))


def augmentar_imagen(img, objetos, pipeline):
    """Aplica augmentación a una imagen y transforma los polígonos.

    Args:
        img: imagen BGR (numpy array)
        objetos: lista de (class_id, [(x_norm, y_norm), ...])
        pipeline: pipeline de albumentations

    Returns:
        (imagen_aug, objetos_aug) o None si la augmentación no es válida
    """
    h, w = img.shape[:2]

    # convertir coordenadas normalizadas a píxeles y registrar
    # a qué objeto pertenece cada punto
    todos_los_puntos = []
    mapa_objeto = []  # (indice_objeto, indice_punto)

    for idx_obj, (clase, puntos) in enumerate(objetos):
        for idx_pt, (xn, yn) in enumerate(puntos):
            px = xn * w
            py = yn * h
            todos_los_puntos.append((px, py))
            mapa_objeto.append((idx_obj, idx_pt))

    if not todos_los_puntos:
        return None

    # aplicar augmentación
    try:
        resultado = pipeline(
            image=img,
            keypoints=todos_los_puntos
        )
    except Exception:
        return None

    img_aug = resultado["image"]
    kps_aug = resultado["keypoints"]
    h_aug, w_aug = img_aug.shape[:2]

    # reconstruir objetos con nuevas coordenadas
    objetos_reconstruidos = {}
    for kp, (idx_obj, idx_pt) in zip(kps_aug, mapa_objeto):
        px, py = kp[0], kp[1]
        # normalizar y clampear a [0, 1]
        xn = max(0.0, min(1.0, px / w_aug))
        yn = max(0.0, min(1.0, py / h_aug))
        if idx_obj not in objetos_reconstruidos:
            clase = objetos[idx_obj][0]
            objetos_reconstruidos[idx_obj] = (clase, {})
        objetos_reconstruidos[idx_obj][1][idx_pt] = (xn, yn)

    # armar lista final, descartando objetos con pocos puntos
    objetos_aug = []
    for idx_obj in sorted(objetos_reconstruidos.keys()):
        clase, puntos_dict = objetos_reconstruidos[idx_obj]
        n_original = len(objetos[idx_obj][1])
        # requerir al menos 60% de los puntos originales
        if len(puntos_dict) < n_original * 0.6:
            continue
        # ordenar por índice original para mantener el orden del polígono
        puntos_ordenados = [puntos_dict[i] for i in sorted(puntos_dict.keys())]
        if len(puntos_ordenados) >= 3:
            objetos_aug.append((clase, puntos_ordenados))

    # solo guardar si quedó al menos un habanero negro
    tiene_negro = any(c == CLASE_NEGRO for c, _ in objetos_aug)
    if not tiene_negro:
        return None

    return img_aug, objetos_aug


# ── ejecución principal ────────────────────────────────────

def main():
    print("Buscando imágenes con habaneros negros en train/...")
    imagenes = encontrar_imagenes_negro()
    print(f"  Encontradas: {len(imagenes)} imágenes\n")

    if not imagenes:
        print("No se encontraron imágenes con clase 2 (negro). Abortando.")
        return

    pipeline = crear_pipeline_augmentacion()

    total_generadas = 0
    total_anotaciones = 0

    for img_path, lbl_path in imagenes:
        nombre = os.path.basename(img_path)
        img = cv2.imread(img_path)
        objetos = leer_label(lbl_path)
        print(f"  Procesando: {nombre}")
        print(f"    Objetos originales: {len(objetos)}")

        generadas_esta = 0
        intentos = 0
        max_intentos = VARIANTES_POR_IMAGEN * 3

        while generadas_esta < VARIANTES_POR_IMAGEN and intentos < max_intentos:
            intentos += 1
            resultado = augmentar_imagen(img, objetos, pipeline)
            if resultado is None:
                continue

            img_aug, objetos_aug = resultado

            # generar nombre único
            uid = uuid.uuid4().hex[:12]
            nombre_nuevo = f"aug_negro_{uid}"

            ruta_img_nueva = os.path.join(RUTA_TRAIN_IMG, nombre_nuevo + ".jpg")
            ruta_lbl_nueva = os.path.join(RUTA_TRAIN_LBL, nombre_nuevo + ".txt")

            cv2.imwrite(ruta_img_nueva, img_aug)
            escribir_label(ruta_lbl_nueva, objetos_aug)

            n_negros = sum(1 for c, _ in objetos_aug if c == CLASE_NEGRO)
            total_anotaciones += n_negros
            generadas_esta += 1

        total_generadas += generadas_esta
        print(f"    Variantes generadas: {generadas_esta}")

    print(f"\n{'='*50}")
    print(f"Total imágenes nuevas: {total_generadas}")
    print(f"Total anotaciones de negro nuevas: {total_anotaciones}")
    print(f"Guardadas en:")
    print(f"  {RUTA_TRAIN_IMG}")
    print(f"  {RUTA_TRAIN_LBL}")
    print(f"\nListo. Ya puedes reentrenar con entrenamiento.py")


if __name__ == "__main__":
    main()
