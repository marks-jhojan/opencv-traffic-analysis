import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from pathlib import Path


class SistemaTrafico:
    def __init__(self):
        self.output_dir = Path("resultados_analisis")
        self.output_dir.mkdir(exist_ok=True)

        # Rangos de color del primer código que funcionaban bien
        self.rangos_color = {
            'rojo': [
                ((0, 50, 50), (10, 255, 255)),  # Rojo inferior
                ((170, 50, 50), (180, 255, 255))  # Rojo superior
            ],
            'azul': [((100, 50, 50), (130, 255, 255))],
            'amarillo': [((20, 50, 50), (40, 255, 255))]
        }

    def detectar_color(self, imagen_roi):
        """Detecta el color predominante en una región de interés"""
        hsv = cv2.cvtColor(imagen_roi, cv2.COLOR_RGB2HSV)

        # Contador para cada color
        conteos = {
            'rojo': 0,
            'azul': 0,
            'amarillo': 0
        }

        # Contar píxeles de cada color
        for color, rangos in self.rangos_color.items():
            for rango in rangos:
                mascara = cv2.inRange(hsv, np.array(rango[0]), np.array(rango[1]))
                conteos[color] += cv2.countNonZero(mascara)

        # Si no hay suficientes píxeles de color, clasificar como "otro"
        total_pixels = sum(conteos.values())
        if total_pixels < (imagen_roi.shape[0] * imagen_roi.shape[1] * 0.1):
            return 'otro'

        # Retornar el color con más píxeles
        return max(conteos, key=conteos.get)

    def detectar_vehiculos(self, imagen):
        """Detecta vehículos usando la lógica del primer código"""
        # Convertir a escala de grises
        gray = cv2.cvtColor(imagen, cv2.COLOR_RGB2GRAY)

        # Aplicar desenfoque para reducir ruido
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Detectar bordes
        edges = cv2.Canny(blur, 50, 150)

        # Dilatar los bordes
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=2)

        # Encontrar contornos
        contornos, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        vehiculos = []
        detecciones = []

        for contorno in contornos:
            if cv2.contourArea(contorno) > 1000:
                x, y, w, h = cv2.boundingRect(contorno)
                area = w * h

                aspect_ratio = w / float(h)
                if 0.2 < aspect_ratio < 4.0:
                    # Obtener ROI para detección de color
                    roi = imagen[y:y + h, x:x + w]
                    color = self.detectar_color(roi)

                    # Clasificar por tamaño
                    if area < 10000:
                        categoria = "pequeño"
                    elif area < 20000:
                        categoria = "mediano"
                    else:
                        categoria = "grande"

                    vehiculos.append({
                        'x': x,
                        'y': y,
                        'ancho': w,
                        'alto': h,
                        'area': area,
                        'categoria': categoria,
                        'color': color
                    })

                    detecciones.append((x, y, w, h, color))

        return vehiculos, detecciones

    def generar_graficos(self, df):
        """Genera visualizaciones combinadas en subplots"""
        fig = plt.figure(figsize=(15, 10))

        # Gráfico 1: Distribución por categoría
        ax1 = plt.subplot(221)
        df['categoria'].value_counts().plot(kind='bar', ax=ax1)
        ax1.set_title('Distribución por Categoría')
        ax1.set_ylabel('Cantidad')

        # Gráfico 2: Distribución por color
        ax2 = plt.subplot(222)
        df['color'].value_counts().plot(kind='bar', ax=ax2)
        ax2.set_title('Distribución por Color')
        ax2.set_ylabel('Cantidad')

        # Gráfico 3: Dispersión de posiciones por color y tamaño
        ax3 = plt.subplot(212)
        colores_plot = {'rojo': 'red', 'azul': 'blue', 'amarillo': 'yellow', 'otro': 'gray'}
        for color in df['color'].unique():
            mask = df['color'] == color
            ax3.scatter(df[mask]['x'], df[mask]['y'],
                        c=colores_plot.get(color, 'gray'),
                        label=f"{color}", alpha=0.6,
                        s=df[mask]['area'] / 50)  # Tamaño del punto proporcional al área
        ax3.set_title('Posición de Vehículos (tamaño del punto indica área real)')
        ax3.set_xlabel('Posición X')
        ax3.set_ylabel('Posición Y')
        ax3.legend()

        plt.tight_layout()
        plt.savefig(str(self.output_dir / 'analisis_completo.png'))
        plt.close()

    def analizar(self, ruta_imagen):
        """Método principal para ejecutar el análisis completo"""
        print("=" * 100)
        print("INICIANDO ANÁLISIS DE TRÁFICO VEHICULAR")
        print("=" * 100)

        # Cargar imagen
        imagen = cv2.cvtColor(cv2.imread(ruta_imagen), cv2.COLOR_BGR2RGB)

        # Detectar vehículos
        vehiculos, detecciones = self.detectar_vehiculos(imagen)

        # Crear DataFrame
        df = pd.DataFrame(vehiculos)

        # Generar gráficos
        self.generar_graficos(df)

        # Guardar imagen con detecciones
        imagen_resultado = imagen.copy()
        colores_bbox = {
            'rojo': (255, 0, 0),
            'azul': (0, 0, 255),
            'amarillo': (255, 255, 0),
            'otro': (128, 128, 128)
        }

        for x, y, w, h, color in detecciones:
            cv2.rectangle(imagen_resultado, (x, y), (x + w, y + h),
                        colores_bbox.get(color, (0, 255, 0)), 2)

        cv2.imwrite(str(self.output_dir / 'detecciones_resultado.jpg'),
                    cv2.cvtColor(imagen_resultado, cv2.COLOR_RGB2BGR))

        # Guardar datos
        df.to_csv(self.output_dir / 'datos_vehiculos.csv', index=False)

        # Imprimir resultados
        print("\nRESUMEN DE DETECCIÓN:")
        print("=" * 100)
        print(f"Total de vehículos detectados: {len(df)}")
        print("=" * 100)

        print("\nDISTRIBUCIÓN POR CATEGORÍA:")
        print("=" * 100)
        print(df['categoria'].value_counts())
        print("=" * 100)

        print("\nDISTRIBUCIÓN POR COLOR:")
        print("=" * 100)
        print(df['color'].value_counts())
        print("=" * 100)

        print("\nESTADÍSTICAS DE TAMAÑOS:")
        print("=" * 100)
        print(df['area'].describe())
        print("=" * 100)

        print("\nARCHIVOS GENERADOS:")
        print("=" * 100)
        print(f"- Gráficos: {self.output_dir}/analisis_completo.png")
        print(f"- Imagen con detecciones: {self.output_dir}/detecciones_resultado.jpg")
        print(f"- Datos: {self.output_dir}/datos_vehiculos.csv")
        print("=" * 100)

        return df


sistema = SistemaTrafico()
df_resultado = sistema.analizar("cars.jpg")