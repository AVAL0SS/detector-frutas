"""
Captura fotos de entrenamiento con la webcam.

Uso:
    python capturar.py manzana

Pon la fruta dentro del recuadro verde y presiona:
    ESPACIO -> guarda una foto en dataset/manzana/
    Q       -> salir

Consejo: toma ~50 fotos por fruta, girándola y cambiando un poco la distancia y la luz.
"""

import sys
import time
from pathlib import Path

import cv2

from caracteristicas import recuadro_central


def main():
    if len(sys.argv) < 2:
        print("Uso: python capturar.py <nombre_fruta>   (ej: python capturar.py manzana)")
        sys.exit(1)

    fruta = sys.argv[1].lower()
    carpeta = Path("dataset") / fruta
    carpeta.mkdir(parents=True, exist_ok=True)
    contador = len(list(carpeta.glob("*.jpg")))

    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        print("No se pudo abrir la cámara.")
        sys.exit(1)

    print(f"Capturando '{fruta}'. ESPACIO = guardar foto, Q / ESC / X = salir. Ya hay {contador} fotos.")
    ventana = "Capturar - ESPACIO guarda, Q sale"

    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                print("No llegan imágenes de la cámara. ¿Otro programa la está usando?")
                break

            x1, y1, x2, y2 = recuadro_central(frame)
            vista = frame.copy()
            cv2.rectangle(vista, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vista, f"{fruta}: {contador} fotos", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(ventana, vista)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord(" "):
                recorte = frame[y1:y2, x1:x2]
                nombre = carpeta / f"{fruta}_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(nombre), recorte)
                contador += 1
                print(f"Guardada: {nombre}")
            elif tecla in (ord("q"), 27):  # 27 = ESC
                break
            # Si el usuario cerró la ventana con la X, terminar
            if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:  # Ctrl+C en la terminal
        pass
    finally:
        camara.release()
        cv2.destroyAllWindows()

    print(f"Listo. Total de fotos de '{fruta}': {contador}")


if __name__ == "__main__":
    main()
