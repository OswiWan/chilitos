import os
import cv2
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
from ultralytics import YOLO

# --- CONFIGURACIÓN DE RUTAS Y MODELO ---
ruta_script_actual = os.path.dirname(os.path.abspath(__file__))
ruta_raiz_proyecto = os.path.dirname(ruta_script_actual)
ruta_modelo = os.path.join(ruta_raiz_proyecto, "modelos", "best.pt")

# Cargar el modelo YOLO
modelo_clasificador = YOLO(ruta_modelo)

# --- CONFIGURACIÓN DE CUSTOMTKINTER ---
ctk.set_appearance_mode("Dark") 
ctk.set_default_color_theme("blue")

class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Configuración de la ventana principal
        self.title("Clasificador de Chiles Habaneros")
        self.geometry("1000x700")

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # -- Panel Lateral (Menú) --
        self.sidebar_frame = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(4, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="Clasificador\nde Chiles\nHabaneros", 
                                       font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 30))

        self.sidebar_button_load = ctk.CTkButton(self.sidebar_frame, text="Cargar Imagen", 
                                                 command=self.cargar_y_clasificar)
        self.sidebar_button_load.grid(row=1, column=0, padx=20, pady=10)

        # -- Área Principal (Visualización) --
        # Usar Frame contenedor para que el label de imagen tenga espacio definido
        self.container_display = ctk.CTkFrame(self, fg_color="transparent")
        self.container_display.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.container_display.grid_columnconfigure(0, weight=1)
        self.container_display.grid_rowconfigure(0, weight=1)

        self.image_label = ctk.CTkLabel(self.container_display, text="Carga una imagen para ver el resultado", 
                                       font=ctk.CTkFont(size=16))
        self.image_label.grid(row=0, column=0, sticky="nsew")

    def cargar_y_clasificar(self):
        self.ruta_imagen_actual = filedialog.askopenfilename(
            title="Selecciona la foto del chile habanero",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if self.ruta_imagen_actual:
            # 1. Ejecutar detección
            resultados_prediccion = modelo_clasificador(self.ruta_imagen_actual)
            
            # 2. Extraer imagen con resultados (OpenCV BGR)
            imagen_bgr = resultados_prediccion[0].plot(line_width=1, font_size=1, conf=False)
            
            # 3. Convertir BGR -> RGB -> PIL Image
            imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
            imagen_pil = Image.fromarray(imagen_rgb)
            
            # 4. Calcular redimensionamiento óptimo
            # Obtener el tamaño del contenedor principal
            self.update_idletasks() # Forzar actualización de geometría de la ventana
            ancho_max = self.container_display.winfo_width()
            alto_max = self.container_display.winfo_height()

            # Evitar tamaños minúsculos si la ventana no ha renderizado
            if ancho_max < 100: ancho_max = 700
            if alto_max < 100: alto_max = 500

            # Redimensionar la imagen PIL manteniendo el aspecto
            # Usar margen de 20px para que no toque los bordes
            ratio = min(ancho_max / imagen_pil.width, alto_max / imagen_pil.height)
            nuevo_ancho = int(imagen_pil.width * ratio) - 20
            nuevo_alto = int(imagen_pil.height * ratio) - 20

            # 5. Mostrar usando CTkImage con el tamaño calculado
            ctk_image = ctk.CTkImage(light_image=imagen_pil, 
                                     dark_image=imagen_pil, 
                                     size=(nuevo_ancho, nuevo_alto))
            
            self.image_label.configure(image=ctk_image, text="") 

if __name__ == "__main__":
    app = App()
    app.mainloop()