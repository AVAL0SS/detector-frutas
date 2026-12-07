"""
Extracción de características de una imagen.

La red neuronal no recibe la foto "cruda", sino un vector de números que resume:
  - el COLOR (histograma en espacio HSV): lo que más distingue a una manzana de un plátano.
  - la FORMA (HOG, histograma de gradientes orientados): bordes y contornos.
"""

import cv2
import numpy as np

TAMANO = (64, 64)  # todas las imágenes se reducen a 64x64 píxeles
CELDA = 8          # HOG: la imagen se divide en celdas de 8x8 píxeles
ORIENTACIONES = 9  # HOG: 9 direcciones posibles del borde (0° a 180°)


def hog(gris: np.ndarray) -> np.ndarray:
    """
    HOG simple: en cada celda de 8x8 cuenta hacia dónde apuntan los bordes,
    ponderado por qué tan fuertes son. Devuelve 8x8 celdas x 9 orientaciones = 576 valores.
    """
    gx = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=1)
    magnitud, angulo = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angulo = angulo % 180  # bordes sin signo: 10° y 190° son la misma dirección

    bins = (angulo / (180 / ORIENTACIONES)).astype(int) % ORIENTACIONES
    alto, ancho = gris.shape
    histogramas = []
    for y in range(0, alto, CELDA):
        for x in range(0, ancho, CELDA):
            b = bins[y:y + CELDA, x:x + CELDA].ravel()
            m = magnitud[y:y + CELDA, x:x + CELDA].ravel()
            histogramas.append(np.bincount(b, weights=m, minlength=ORIENTACIONES))

    vector = np.concatenate(histogramas)
    return vector / (np.linalg.norm(vector) + 1e-6)


def extraer_caracteristicas(imagen_bgr: np.ndarray) -> np.ndarray:
    """Recibe una imagen BGR (como la entrega OpenCV) y devuelve un vector 1D de características."""
    img = cv2.resize(imagen_bgr, TAMANO)

    # 1) Color: histograma 3D en HSV (16 tonos x 4 saturaciones x 4 brillos = 256 valores)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    # 2) Forma: HOG sobre la imagen en escala de grises
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    forma = hog(gris)

    return np.concatenate([hist, forma]).astype(np.float32)


def recuadro_central(frame: np.ndarray, proporcion: float = 0.5):
    """Devuelve las coordenadas (x1, y1, x2, y2) de un cuadrado centrado en el frame."""
    alto, ancho = frame.shape[:2]
    lado = int(min(alto, ancho) * proporcion)
    x1 = (ancho - lado) // 2
    y1 = (alto - lado) // 2
    return x1, y1, x1 + lado, y1 + lado
