# Real-Time Face Recognition — FaceNet + SVM

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white)
![FPS](https://img.shields.io/badge/Inference-18_FPS_CPU-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

> Pipeline completo de reconocimiento facial en tiempo real:  
> Haar Cascade → embeddings FaceNet 128D → clasificador SVM.  
> 90.4% de confianza en rostros reales a 18 FPS sobre CPU.

---

## ¿Qué hace este proyecto?

Implementa un sistema de reconocimiento facial de extremo a extremo, dividido en tres etapas independientes:

```
Cámara / imagen
    ↓
01_recolectar.py — detección Haar Cascade → recorte 160×160px → dataset etiquetado
    ↓
02_entrenar.py   — embeddings FaceNet (InceptionResNetV1, 128D) → clasificador SVM
    ↓
03_reconocer.py  — inferencia en tiempo real con umbral de confianza configurable
```

Incluye un análisis crítico del **cambio de dominio**: el mismo pipeline evaluado sobre rostros reales y personajes de anime, documentando por qué los embeddings entrenados en datos fotorrealistas degradan su rendimiento en dominios no naturales.

---

## ¿Por qué importa?

Este proyecto demuestra que dominar Computer Vision va más allá de llamar a una API de reconocimiento facial. Lo que se trabaja aquí:

- **Pipeline modular y reproducible:** tres scripts con responsabilidad única — recolectar, entrenar, inferir — en lugar de un notebook monolítico
- **Transfer learning con embeddings fijos:** FaceNet no se reentrena; sus embeddings se usan como representaciones y el clasificador SVM aprende sobre ellos — decisión correcta con datasets pequeños (50 imágenes/sujeto)
- **Gestión de incertidumbre:** umbral de confianza configurable (default 0.6) para rechazar identidades desconocidas en lugar de forzar una clasificación errónea
- **Análisis de fallo honesto:** se documenta por qué el modelo falla en caricaturas — no como limitación a esconder, sino como evidencia de comprensión del problema

**Hallazgo central:** FaceNet alcanza 90.4% de confianza en rostros reales a 18 FPS sobre CPU. En personajes de anime, la confianza cae y aparecen confusiones entre personajes — evidencia directa del domain shift entre datos fotorrealistas y trazos sintéticos.

---

## Dataset

| Sujeto | Tipo | Confianza obtenida |
|--------|------|-------------------|
| Kylian Mbappé | Humano real | **90.4%** ★ |
| Leonardo DiCaprio | Humano real | 83.5% |
| Cristiano Ronaldo | Humano real | 78.3% |
| Toji (anime) | Caricatura | 73.0% — clasificación incorrecta |
| Vegito (anime) | Caricatura | Inestable |

**Proceso de recolección:** 50 imágenes por sujeto capturadas con webcam apuntando a pantalla, organizadas en directorios etiquetados por nombre. Detección y recorte automático con Haar Cascade.

---

## Stack técnico

| Componente | Herramienta |
|-----------|-------------|
| Detección de rostros | Haar Cascade (OpenCV) |
| Embeddings | FaceNet — InceptionResNetV1 preentrenado en MS-Celeb-1M |
| Clasificador | SVM kernel lineal (scikit-learn), `probability=True` |
| Inferencia en tiempo real | OpenCV VideoCapture |
| Dimensión de embeddings | 128D por imagen |

---

## Resultados

| Métrica | Valor |
|---------|-------|
| Tiempo de inferencia por frame | ~55ms (CPU) |
| FPS en tiempo real | **18 FPS** |
| Confianza máxima (Mbappé) | **90.4%** |
| Umbral de rechazo (desconocidos) | 0.6 |

---

## Estructura del repositorio

```
facenet-svm-realtime/
│
├── 01_recolectar.py    ← Captura de imágenes con webcam + detección Haar Cascade
├── 02_entrenar.py      ← Generación de embeddings FaceNet + entrenamiento SVM
├── 03_reconocer.py     ← Inferencia en tiempo real con umbral de confianza
│
├── dataset/            ← Imágenes capturadas por sujeto (no incluidas en el repo)
│   ├── mbappe/
│   ├── dicaprio/
│   └── ronaldo/
│
├── output/             ← Modelo SVM serializado + embeddings (generados al entrenar)
├── README.md
└── requirements.txt
```

> `dataset/` y `output/` se generan localmente al ejecutar los scripts.

---

## Instalación y ejecución

```bash
git clone https://github.com/byron-velasco/facenet-svm-realtime.git
cd facenet-svm-realtime
pip install -r requirements.txt

# Paso 1 — Recolectar imágenes (requiere webcam)
python 01_recolectar.py

# Paso 2 — Entrenar el clasificador
python 02_entrenar.py

# Paso 3 — Reconocimiento en tiempo real
python 03_reconocer.py
```

**requirements.txt**
```
tensorflow>=2.10
opencv-python
scikit-learn
numpy
Pillow
```

---

## Decisiones metodológicas

**¿Por qué SVM sobre los embeddings de FaceNet y no fine-tuning?**  
Con 50 imágenes por sujeto, reentrenar FaceNet generaría sobreajuste severo. Usar los embeddings como representaciones fijas y entrenar solo el clasificador SVM es la decisión correcta para datasets pequeños: aprovecha el poder representacional de un modelo entrenado en millones de rostros sin necesitar más datos.

**¿Por qué un umbral de confianza y no clasificación directa?**  
Sin umbral, el SVM siempre asigna la clase más probable — incluso para rostros completamente desconocidos. El parámetro `probability=True` del SVM permite filtrar predicciones bajo 0.6, evitando identificaciones falsas en escenarios con sujetos no registrados en el dataset.

**¿Por qué incluir el análisis de anime si "falla"?**  
Porque documentar los límites de un modelo es parte del trabajo de un ingeniero de ML serio. FaceNet fue entrenado en rostros fotorrealistas; sus embeddings no capturan las características de los trazos de anime (contornos artificiales, proporciones exageradas, ausencia de textura de piel). Mostrar este fallo — y explicar por qué ocurre — demuestra comprensión real del modelo, no solo capacidad de ejecutarlo.

**¿Por qué tres scripts separados y no un notebook?**  
Cada etapa tiene un ciclo de vida distinto: la recolección se ejecuta una vez, el entrenamiento se repite al agregar sujetos, la inferencia corre continuamente. Separarlos en scripts independientes hace el sistema más mantenible y fácil de extender a nuevos sujetos sin reescribir nada.

---

## Licencia

MIT — código libre para uso, modificación y distribución.
