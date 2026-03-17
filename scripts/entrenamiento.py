import os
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
    # definir ciclos totales de aprendizaje
    epochs=10,
    # reducir resolucion para mayor velocidad
    imgsz=320,
    # procesar imagenes en pequeños grupos
    batch=8,
    # forzar uso exclusivo del procesador
    device="cpu",
    # limitar nucleos para evitar bloqueos
    workers=2,
    # definir carpeta destino de resultados
    project=ruta_carpeta_resultados,
    # nombrar subcarpeta de este entrenamiento
    name="modelo_habaneros"
)