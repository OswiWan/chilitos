# importar librerias necesarias
import os
import yaml
from ultralytics import YOLO

# obtener ruta absoluta del directorio actual de trabajo
ruta_directorio_actual = os.path.dirname(os.path.abspath(__file__))

# definir configuracion del dataset de manera dinamica
configuracion_dataset = {
    'path': ruta_directorio_actual,
    'train': 'train/images',
    'val': 'valid/images',
    'test': 'test/images',
    'nc': 5,
    'names': ['habaneros_amarillo', 'habaneros_naranja', 'habaneros_negro', 'habaneros_rojo', 'habaneros_verdes']
}

# definir ruta destino para el archivo yaml
ruta_yaml_dinamico = os.path.join(ruta_directorio_actual, 'data_portable.yaml')

# escribir configuracion generada en el archivo yaml
with open(ruta_yaml_dinamico, 'w') as archivo_yaml:
    yaml.dump(configuracion_dataset, archivo_yaml, default_flow_style=False)

# cargar modelo base en su version mas pequeña
modelo_base_yolo = YOLO("yolov8n.pt")

# iniciar entrenamiento con configuracion restrictiva para cpu
resultados_entrenamiento = modelo_base_yolo.train(
    data=ruta_yaml_dinamico,
    epochs=10,          # reducir iteraciones al minimo indispensable
    imgsz=320,          # reducir resolucion a la mitad para acelerar procesamiento
    batch=8,            # procesar grupos mas pequenos de imagenes
    device="cpu",       # forzar uso exclusivo del procesador local
    workers=2,          # limitar hilos paralelos para no bloquear la computadora
    name="yolo_ultra_ligero"
)