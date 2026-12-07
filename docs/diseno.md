# Diseño — Detector de frutas con cámara

## Intención
Recrear un proyecto universitario perdido para publicarlo en GitHub: entrenar un modelo con
imágenes de frutas y luego mostrar una fruta a la cámara para que la consola diga, por ejemplo,
`80% manzana`.

## Objetivos
- Python + scikit-learn, simple y fácil de leer.
- Red neuronal (`MLPClassifier` de scikit-learn) que entrega probabilidades por clase.
- Flujo completo: capturar fotos → entrenar → predecir en vivo.
- Todo en español (código, mensajes, README).

## No-objetivos
- Detección de objetos con cajas (YOLO, etc.).
- Redes convolucionales con TensorFlow/PyTorch.

## Enfoques considerados
- **SVM (scikit-learn):** simple y con buena precisión, pero el usuario recuerda que había redes neuronales.
- **CNN con Keras/PyTorch:** más precisa, pero se sale de "Python + scikit-learn" y es más pesada.
- **Elegido: MLPClassifier (scikit-learn)**, una red neuronal, con características de color (histograma HSV) y forma (HOG).

## Diseño
- `dataset/<fruta>/*.jpg`: una carpeta por clase.
- `capturar.py <fruta>`: abre la cámara y guarda una foto del recuadro central con ESPACIO.
- `entrenar.py`: extrae características, separa en entrenamiento y prueba (80/20), entrena un pipeline
  `StandardScaler + MLPClassifier`, imprime la precisión y el reporte, y guarda `modelo.pkl`.
- `predecir.py`: cámara en vivo; clasifica el recuadro central, imprime `80% manzana` en consola y lo
  dibuja sobre el video. Bajo el 50% muestra "no estoy seguro". `predecir.py --imagen foto.jpg` sirve para
  probar sin cámara.
- `caracteristicas.py`: extracción de características compartida (64×64, histograma HSV + HOG).

## Decisiones mías (el usuario puede corregirlas)
- Red de 2 capas ocultas (128, 64), `early_stopping=True`.
- Umbral de confianza: 50%.
- Ventana de cámara + consola (impresión cada ~1 s para no saturarla).
