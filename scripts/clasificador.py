import os
import cv2
from ultralytics import YOLO

# obtener ruta del directorio del script actual
ruta_script_actual = os.path.dirname(os.path.abspath(__file__))

# posicionarse en la raiz del proyecto
ruta_raiz_proyecto = os.path.dirname(ruta_script_actual)

# construir ruta hacia el modelo 
ruta_modelo = os.path.join(ruta_raiz_proyecto, "modelos", "best.pt")

# construir ruta hacia la imagen de prueba 
ruta_imagen = os.path.join(ruta_raiz_proyecto, "imagenes", "plantachiles5.jpg")

# cargar red neuronal con los pesos aprendidos
modelo_clasificador = YOLO(ruta_modelo)

# ejecutar deteccion y clasificacion sobre la imagen
resultados_prediccion = modelo_clasificador(ruta_imagen)

# extraer imagen final con cajas y etiquetas
imagen_resultado = resultados_prediccion[0].plot()

# mostrar resultado en pantalla
cv2.imshow("clasificacion de habaneros", imagen_resultado)

# pausar ejecucion hasta presionar una tecla
cv2.waitKey(0)

cv2.destroyAllWindows()