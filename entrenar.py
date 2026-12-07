"""
Entrena una red neuronal (MLPClassifier de scikit-learn) con las fotos de dataset/.

Estructura esperada:
    dataset/
        manzana/  *.jpg
        platano/  *.jpg
        naranja/  *.jpg

Uso:
    python entrenar.py

Genera el archivo modelo.pkl que luego usa predecir.py
"""

import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from caracteristicas import extraer_caracteristicas

CARPETA_DATASET = Path("dataset")
ARCHIVO_MODELO = Path("modelo.pkl")
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}


def cargar_dataset():
    X, y = [], []
    clases = sorted(p.name for p in CARPETA_DATASET.iterdir() if p.is_dir())
    for clase in clases:
        archivos = [f for f in (CARPETA_DATASET / clase).iterdir() if f.suffix.lower() in EXTENSIONES]
        for archivo in archivos:
            img = cv2.imread(str(archivo))
            if img is None:
                print(f"  (se omite, no se pudo leer: {archivo})")
                continue
            X.append(extraer_caracteristicas(img))
            y.append(clase)
        print(f"  {clase:<12} {len(archivos)} imágenes")
    return np.array(X), np.array(y)


def main():
    if not CARPETA_DATASET.exists():
        print("No existe la carpeta dataset/. Usa capturar.py para crear fotos.")
        sys.exit(1)

    print("Cargando imágenes...")
    X, y = cargar_dataset()

    if len(set(y)) < 2:
        print("Se necesitan al menos 2 frutas distintas para entrenar.")
        sys.exit(1)

    # 80% para entrenar, 20% para evaluar con imágenes que el modelo nunca vio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Red neuronal: 2 capas ocultas de 128 y 64 neuronas.
    # StandardScaler normaliza los datos, algo importante para que la red aprenda bien.
    modelo = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=500,
            early_stopping=True,
            random_state=42,
        ),
    )

    print(f"\nEntrenando red neuronal con {len(X_train)} imágenes...")
    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)
    precision = accuracy_score(y_test, predicciones)
    print(f"\nPrecisión en imágenes de prueba: {precision:.0%}\n")
    print(classification_report(y_test, predicciones, zero_division=0))

    joblib.dump(modelo, ARCHIVO_MODELO)
    print(f"Modelo guardado en {ARCHIVO_MODELO}")


if __name__ == "__main__":
    main()
