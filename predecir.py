"""
Reconoce frutas en vivo con la cámara usando el modelo entrenado.

Uso:
    python predecir.py                    -> usa la webcam
    python predecir.py --imagen foto.jpg  -> clasifica una imagen (sin cámara)

Pon la fruta dentro del recuadro y mira la consola:
    80% manzana
Presiona Q para salir.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import joblib

from caracteristicas import extraer_caracteristicas, recuadro_central

ARCHIVO_MODELO = Path("modelo.pkl")
UMBRAL_CONFIANZA = 0.50  # bajo esto, el modelo dice que no está seguro


def clasificar(modelo, imagen):
    """Devuelve (fruta, probabilidad) de la clase más probable."""
    probabilidades = modelo.predict_proba([extraer_caracteristicas(imagen)])[0]
    indice = probabilidades.argmax()
    return modelo.classes_[indice], probabilidades[indice]


def texto_resultado(fruta, prob):
    if prob < UMBRAL_CONFIANZA:
        return f"{prob:.0%} {fruta} (no estoy seguro)"
    return f"{prob:.0%} {fruta}"


def modo_imagen(modelo, ruta):
    img = cv2.imread(ruta)
    if img is None:
        print(f"No se pudo leer la imagen: {ruta}")
        sys.exit(1)
    print(texto_resultado(*clasificar(modelo, img)))


def modo_camara(modelo):
    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        print("No se pudo abrir la cámara.")
        sys.exit(1)

    print("Muestra una fruta dentro del recuadro. Q / ESC / X para salir.\n")
    ventana = "Detector de frutas - Q para salir"
    ultimo_print = 0.0

    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                print("No llegan imágenes de la cámara. ¿Otro programa la está usando?")
                break

            x1, y1, x2, y2 = recuadro_central(frame)
            fruta, prob = clasificar(modelo, frame[y1:y2, x1:x2])
            texto = texto_resultado(fruta, prob)

            # Consola: una línea por segundo para no saturarla
            if time.time() - ultimo_print >= 1.0:
                print(texto)
                ultimo_print = time.time()

            # Ventana: recuadro verde si está seguro, naranjo si no
            color = (0, 200, 0) if prob >= UMBRAL_CONFIANZA else (0, 140, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, texto, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow(ventana, frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):  # 27 = ESC
                break
            # Si el usuario cerró la ventana con la X, terminar
            if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:  # Ctrl+C en la terminal
        pass
    finally:
        camara.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Detector de frutas con red neuronal")
    parser.add_argument("--imagen", help="ruta a una imagen para clasificar sin cámara")
    args = parser.parse_args()

    if not ARCHIVO_MODELO.exists():
        print("No existe modelo.pkl. Primero ejecuta: python entrenar.py")
        sys.exit(1)

    modelo = joblib.load(ARCHIVO_MODELO)
    print(f"Modelo cargado. Frutas conocidas: {', '.join(modelo.classes_)}")

    if args.imagen:
        modo_imagen(modelo, args.imagen)
    else:
        modo_camara(modelo)


if __name__ == "__main__":
    main()
