"""
Descarga imágenes de habaneros negros de internet,
las auto-anota usando segmentación por color y las agrega al dataset.

Uso:
    python scripts/descargar_negros.py

Las imágenes y labels se guardan directamente en
data/habanero_data/train/images/ y train/labels/

Si la descarga automática no funciona, puedes descargar
fotos manualmente y ponerlas en data/temp_negros/
y luego correr este script otra vez.
"""

import os
import re
import uuid
import cv2
import numpy as np
import requests

# ── rutas ──────────────────────────────────────────────────
RUTA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
RUTA_RAIZ = os.path.dirname(RUTA_SCRIPT)
RUTA_TRAIN_IMG = os.path.join(RUTA_RAIZ, "data", "habanero_data", "train", "images")
RUTA_TRAIN_LBL = os.path.join(RUTA_RAIZ, "data", "habanero_data", "train", "labels")
RUTA_TEMP = os.path.join(RUTA_RAIZ, "data", "temp_negros")

CLASE_NEGRO = 2
TAMANO_FINAL = 640

# ── búsquedas para encontrar imágenes ──────────────────────
QUERIES = [
    "chocolate+habanero+pepper",
    "black+habanero+chile",
    "habanero+negro+chile+fruto",
    "congo+black+pepper+habanero",
    "brown+habanero+pepper+plant",
    "chocolate+habanero+harvest",
    "dark+habanero+pepper+ripe",
    "habanero+chocolate+maduro",
]


def descargar_imagenes():
    """Descarga imágenes de habaneros negros de DuckDuckGo."""
    os.makedirs(RUTA_TEMP, exist_ok=True)

    # si ya hay imágenes en temp (puestas manualmente), no descargar
    existentes = [f for f in os.listdir(RUTA_TEMP) if f.endswith((".jpg", ".png", ".jpeg"))]
    if existentes:
        print(f"  Ya hay {len(existentes)} imágenes en {RUTA_TEMP}, usando esas.")
        return len(existentes)

    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    descargadas = 0
    urls_vistas = set()

    for q in QUERIES:
        try:
            # obtener token de DuckDuckGo
            token_url = f"https://duckduckgo.com/?q={q}&iax=images&ia=images"
            r = requests.get(token_url, headers=headers, timeout=10)
            vqd = re.search(r'vqd="([\d-]+)"', r.text)
            if not vqd:
                vqd = re.search(r"vqd=([\d-]+)", r.text)
            if not vqd:
                continue

            # buscar imágenes
            img_url = (
                f"https://duckduckgo.com/i.js?q={q}&o=json&p=1"
                f"&s=0&u=bing&f=,,,&l=us-en&vqd={vqd.group(1)}"
            )
            r2 = requests.get(img_url, headers=headers, timeout=10)
            data = r2.json()

            for item in data.get("results", [])[:8]:
                url = item.get("image", "")
                if url in urls_vistas or not url:
                    continue
                urls_vistas.add(url)
                try:
                    resp = requests.get(url, timeout=8, headers=headers)
                    if resp.status_code == 200 and len(resp.content) > 10000:
                        path = os.path.join(RUTA_TEMP, f"dl_{descargadas:03d}.jpg")
                        with open(path, "wb") as f:
                            f.write(resp.content)
                        img = cv2.imread(path)
                        if img is not None and min(img.shape[:2]) > 100:
                            descargadas += 1
                        else:
                            os.remove(path)
                except Exception:
                    continue
        except Exception:
            continue

    print(f"  Imágenes descargadas: {descargadas}")
    return descargadas


def segmentar_habanero_negro(img):
    """Segmenta objetos oscuros/café en la imagen (habaneros negros).
    Retorna lista de contornos válidos.
    """
    h, w = img.shape[:2]
    area_minima = h * w * 0.01  # mínimo 1% de la imagen
    area_maxima = h * w * 0.85  # máximo 85%

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # rango 1: tonos café/marrón oscuro (hue 0-25, sat medio, val bajo-medio)
    mask1 = cv2.inRange(hsv, (0, 30, 15), (25, 255, 130))

    # rango 2: tonos muy oscuros casi negros
    mask2 = cv2.inRange(hsv, (0, 0, 10), (180, 150, 60))

    # rango 3: tonos chocolate/rojizo oscuro
    mask3 = cv2.inRange(hsv, (0, 40, 20), (15, 255, 150))

    # combinar máscaras
    mask = cv2.bitwise_or(mask1, mask2)
    mask = cv2.bitwise_or(mask, mask3)

    # limpiar ruido
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=4)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # encontrar contornos
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # filtrar por área, forma y solidez
    validos = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < area_minima or area > area_maxima:
            continue

        # solidez: área del contorno / área del convex hull
        # los chiles son relativamente compactos (>0.4)
        # los fondos oscuros irregulares tienen solidez baja
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        solidez = area / hull_area
        if solidez < 0.4:
            continue

        # descartar contornos que tocan mucho los bordes (probablemente fondo)
        x, y, bw, bh = cv2.boundingRect(c)
        toca_bordes = (x <= 2) + (y <= 2) + (x + bw >= w - 2) + (y + bh >= h - 2)
        if toca_bordes >= 3:  # toca 3 o más bordes = es el fondo
            continue

        # simplificar polígono
        epsilon = 0.02 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, epsilon, True)
        if len(approx) >= 4:  # mínimo 4 puntos para ser un polígono útil
            validos.append(approx)

    return validos


def contorno_a_yolo(contorno, h, w):
    """Convierte un contorno de OpenCV a formato YOLO normalizado."""
    puntos = []
    for pt in contorno.reshape(-1, 2):
        x_norm = max(0.0, min(1.0, pt[0] / w))
        y_norm = max(0.0, min(1.0, pt[1] / h))
        puntos.append(f"{x_norm:.6f} {y_norm:.6f}")
    return " ".join(puntos)


def procesar_y_agregar():
    """Procesa las imágenes descargadas, las anota y las agrega al dataset."""
    os.makedirs(RUTA_TRAIN_IMG, exist_ok=True)
    os.makedirs(RUTA_TRAIN_LBL, exist_ok=True)

    archivos = sorted(
        f for f in os.listdir(RUTA_TEMP)
        if f.endswith((".jpg", ".png", ".jpeg"))
    )

    agregadas = 0
    anotaciones = 0

    for archivo in archivos:
        path = os.path.join(RUTA_TEMP, archivo)
        img = cv2.imread(path)
        if img is None:
            continue

        # redimensionar a 640x640
        img = cv2.resize(img, (TAMANO_FINAL, TAMANO_FINAL))
        h, w = img.shape[:2]

        # segmentar
        contornos = segmentar_habanero_negro(img)
        if not contornos:
            continue

        # generar nombre único
        uid = uuid.uuid4().hex[:12]
        nombre = f"web_negro_{uid}"

        # guardar imagen
        ruta_img = os.path.join(RUTA_TRAIN_IMG, nombre + ".jpg")
        cv2.imwrite(ruta_img, img)

        # guardar label
        ruta_lbl = os.path.join(RUTA_TRAIN_LBL, nombre + ".txt")
        with open(ruta_lbl, "w") as f:
            for c in contornos:
                coords = contorno_a_yolo(c, h, w)
                f.write(f"{CLASE_NEGRO} {coords}\n")

        agregadas += 1
        anotaciones += len(contornos)

    print(f"  Imágenes anotadas y agregadas: {agregadas}")
    print(f"  Anotaciones de negro nuevas: {anotaciones}")
    return agregadas


def limpiar_temp():
    """Elimina la carpeta temporal."""
    import shutil
    if os.path.exists(RUTA_TEMP):
        shutil.rmtree(RUTA_TEMP)


def main():
    print("=" * 50)
    print("Descarga y anotación de habaneros negros")
    print("=" * 50)

    print("\n1. Descargando imágenes de internet...")
    descargadas = descargar_imagenes()

    if descargadas == 0:
        print("\nNo se pudieron descargar imágenes.")
        print("Alternativa: descarga manualmente fotos de habaneros negros")
        print(f"y ponlas en: {RUTA_TEMP}/")
        print("Luego vuelve a correr este script.")
        return

    print("\n2. Auto-anotando y agregando al dataset...")
    agregadas = procesar_y_agregar()

    print("\n3. Limpiando archivos temporales...")
    limpiar_temp()

    print(f"\n{'=' * 50}")
    print(f"Listo. Se agregaron {agregadas} imágenes al dataset.")
    print(f"Ahora corre: python scripts/augmentar_negros.py")
    print(f"Y luego:     python scripts/entrenamiento.py")


if __name__ == "__main__":
    main()
