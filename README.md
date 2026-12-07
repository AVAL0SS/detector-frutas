# 🍎 Detector de frutas con cámara

Clasificador de imágenes en **Python + scikit-learn** que usa una **red neuronal** (`MLPClassifier`)
para reconocer frutas en vivo con la webcam.

Muestras una fruta a la cámara y el modelo responde con su nivel de confianza:

```
Modelo cargado. Frutas conocidas: manzana, naranja, platano
Muestra una fruta dentro del recuadro. Q para salir.

87% manzana
91% manzana
42% platano (no estoy seguro)
```

<!-- Agrega aquí una captura o GIF del programa funcionando: ![demo](docs/demo.gif) -->

## ¿Cómo funciona?

```
 Foto  ──►  64x64  ──►  Características  ──►  Red neuronal  ──►  "87% manzana"
                        • Color (histograma HSV)   (MLP 128 → 64)
                        • Forma (HOG)
```

1. **Extracción de características** (`caracteristicas.py`): cada imagen se reduce a 64×64 píxeles y se
   convierte en un vector de números que describe su **color** (histograma HSV) y su **forma** (HOG,
   histograma de gradientes orientados).
2. **Red neuronal** (`entrenar.py`): un perceptrón multicapa (`MLPClassifier`) con dos capas ocultas de
   128 y 64 neuronas aprende a asociar esos vectores con cada fruta. Antes de entrar a la red los datos se
   normalizan con `StandardScaler`.
3. **Predicción** (`predecir.py`): se toma el recuadro central de la cámara, se extraen sus características
   y la red entrega la probabilidad de cada fruta con `predict_proba`. Se muestra la más alta.

## Instalación

```bash
git clone https://github.com/AVAL0SS/detector-frutas.git
cd detector-frutas
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

> **Windows:** si PowerShell dice que "la ejecución de scripts está deshabilitada", no hace falta activar
> el entorno. Usa directamente su Python:
>
> ```powershell
> .venv\Scripts\python -m pip install -r requirements.txt
> .venv\Scripts\python capturar.py manzana
> ```

## Uso

### 1. Capturar fotos de entrenamiento

```bash
python capturar.py manzana
python capturar.py platano
python capturar.py naranja
```

Pon la fruta dentro del recuadro verde y presiona **ESPACIO** para guardar cada foto
(**Q**, **ESC** o la **X** de la ventana para salir).
Toma unas **50 fotos por fruta**: gírala, acércala, aléjala y cambia un poco la luz.
Las fotos quedan en `dataset/<fruta>/`.

Agrega también una clase **`nada`** (fondo vacío, tu mano, otros objetos) para que el modelo sepa
decir "no hay fruta". Con una sola fruta en casa basta con `naranja` + `nada`:

```bash
python capturar.py nada
```

> El repositorio no incluye fotos (`dataset/` está en `.gitignore`): cada persona entrena con las suyas.

> También puedes poner imágenes descargadas (por ejemplo del dataset
> [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits)) dentro de esas carpetas.

### 2. Entrenar la red neuronal

```bash
python entrenar.py
```

Usa el 80% de las fotos para entrenar y el 20% para evaluar. Muestra la precisión y guarda `modelo.pkl`.

### 3. Probar con la cámara

```bash
python predecir.py
```

O con una imagen, sin cámara:

```bash
python predecir.py --imagen mi_foto.jpg
```

## Estructura

```
detector-frutas/
├── dataset/            # una carpeta por fruta con sus fotos (no se sube a GitHub)
├── caracteristicas.py  # extracción de color + forma
├── capturar.py         # toma fotos con la webcam
├── entrenar.py         # entrena la red neuronal y guarda modelo.pkl
├── predecir.py         # reconoce frutas en vivo
└── requirements.txt
```

## Consejos para mejorar la precisión

- Usa un fondo parecido al capturar y al probar.
- Más fotos y más variadas = mejor modelo.
- Si dos frutas se confunden (ej. naranja y mandarina), agrega más fotos de ambas.

### Lección aprendida: el modelo aprendió a reconocer mi mano 🖐️

En la primera versión, el detector decía **"80% naranja"** aunque no hubiera ninguna naranja frente a
la cámara. Al revisar las fotos de entrenamiento apareció la causa:

- En casi todas las fotos de `naranja`, la naranja estaba **en mi mano**.
- En las fotos de `nada` casi **nunca aparecía la mano**.
- El color de la piel se parece mucho al naranjo, y el color es lo que más pesa en el modelo.

El modelo no aprendió "esto es una naranja", sino *"si veo tonos piel/naranjos, es naranja"*. Bastaba con
que entrara mi mano o mi cara al recuadro para que se equivocara.

**Solución:** agregar a `nada` fotos de la **mano vacía**, la cara y otros objetos, y sumar fotos de la
naranja **sin la mano** (sobre la mesa). Así el modelo tiene que fijarse en la naranja y no en lo que la rodea.

> Un modelo aprende lo que es **distinto** entre las clases, que no siempre es lo que uno quería enseñarle.
> Antes de culpar al modelo, conviene revisar los datos.

## Tecnologías

Python · scikit-learn (MLPClassifier) · OpenCV · NumPy
