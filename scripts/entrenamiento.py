import os
import shutil
import yaml
from ultralytics import YOLO

# obtener ruta del directorio del script actual
ruta_script_actual = os.path.dirname(os.path.abspath(__file__))

# posicionarse en la raiz del proyecto
ruta_raiz_proyecto = os.path.dirname(ruta_script_actual)

# construir ruta hacia el dataset de habaneros
ruta_carpeta_datos = os.path.join(ruta_raiz_proyecto, "data", "habanero_data")

# crear diccionario de configuracion 
configuracion_dataset = {
    'path': ruta_carpeta_datos,
    'train': 'train/images',
    'val': 'valid/images',
    'test': 'test/images',
    'nc': 5,
    'names': ['habaneros_amarillo', 'habaneros_naranja', 'habaneros_negro', 'habaneros_rojo', 'habaneros_verdes']
}

# definir ubicacion del nuevo archivo yaml 
ruta_yaml_dinamico = os.path.join(ruta_carpeta_datos, "data_portable.yaml")

# escribir configuracion en el archivo yaml de manera automatica
with open(ruta_yaml_dinamico, 'w') as archivo_yaml:
    yaml.dump(configuracion_dataset, archivo_yaml, default_flow_style=False)

# construir ruta para almacenar los resultados del entrenamiento
ruta_carpeta_resultados = os.path.join(ruta_raiz_proyecto, "resultados")

# cargar arquitectura base del modelo yolo
modelo_base = YOLO("yolov8n.pt")

# iniciar entrenamiento 
resultados_entrenamiento = modelo_base.train(
    # indicar archivo yaml con rutas de imagenes
    data=ruta_yaml_dinamico,
    # definir ciclos totales de aprendizaje (mas epocas para aprender la clase negro)
    epochs=30,
    # detener si no mejora en 10 epocas seguidas
    patience=10,
    # reducir resolucion para mayor velocidad
    imgsz=320,
    # procesar imagenes en pequeños grupos
    batch=8,
    # forzar uso exclusivo del procesador (compatible con cualquier sistema)
    device="cpu",
    # limitar nucleos para evitar bloqueos
    workers=2,
    # optimizador AdamW converge mejor en datasets con clases desbalanceadas
    optimizer="AdamW",
    # learning rate inicial mas bajo para aprendizaje estable
    lr0=0.001,
    # learning rate final (proporcion del inicial)
    lrf=0.01,
    # cosine annealing para un decay mas suave
    cos_lr=True,
    # mosaic: combina 4 imagenes en una, ayuda con clases raras como negro
    mosaic=1.0,
    # mixup: mezcla 2 imagenes con transparencia, mejora generalizacion
    mixup=0.15,
    # copy_paste: copia objetos de una imagen a otra, multiplica apariciones de negro
    copy_paste=0.1,
    # rotacion ligera para mas variedad
    degrees=15.0,
    # flip vertical adicional
    flipud=0.1,
    # definir carpeta destino de resultados
    project=ruta_carpeta_resultados,
    # nombrar subcarpeta de este entrenamiento
    name="modelo_habaneros",
    # sobreescribir resultados anteriores
    exist_ok=True,
)

# copiar automaticamente el mejor modelo a modelos/best.pt
ruta_mejor_modelo = os.path.join(ruta_carpeta_resultados, "modelo_habaneros", "weights", "best.pt")
ruta_destino = os.path.join(ruta_raiz_proyecto, "modelos", "best.pt")
if os.path.exists(ruta_mejor_modelo):
    shutil.copy2(ruta_mejor_modelo, ruta_destino)
    print(f"\nModelo copiado a: {ruta_destino}")
