import os
import numpy as np
import cv2
from keras_facenet import FaceNet
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import pickle

# Inicializar FaceNet
embedder = FaceNet()

PROCESSED_DATA = []
LABELS = []

dataset_path = "dataset/"

print("[INFO] Cargando imágenes y generando embeddings con FaceNet...")

# Recorrer carpetas de personas
for persona in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, persona)
    
    if not os.path.isdir(person_path): continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        
        # Cargar y preprocesar imagen
        image = cv2.imread(img_path)
        if image is None: continue
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # FaceNet espera un batch, expandimos dimensiones
        # La imagen ya debe estar en 160x160 desde el paso 1, pero aseguramos
        image = cv2.resize(image, (160, 160))
        samples = np.expand_dims(image, axis=0)
        
        # Obtener el vector de características (embedding)
        embedding = embedder.embeddings(samples)
        
        PROCESSED_DATA.append(embedding[0])
        LABELS.append(persona)

# Convertir a arrays de Numpy
X = np.array(PROCESSED_DATA)
Y = np.array(LABELS)

# Codificar etiquetas (Nombre -> Número)
le = LabelEncoder()
Y_encoded = le.fit_transform(Y)

print("[INFO] Entrenando clasificador SVM...")
# Usamos SVM con probabilidad para poder decir "Desconocido" si la certeza es baja
model = SVC(kernel="linear", probability=True)
model.fit(X, Y_encoded)

# Guardar modelos
os.makedirs("output", exist_ok=True)
with open("output/classifier.pickle", "wb") as f:
    pickle.dump(model, f)
with open("output/le.pickle", "wb") as f:
    pickle.dump(le, f)

print("[INFO] Modelo entrenado y guardado en 'output/'.")