import cv2
import numpy as np
import pickle
import os
import subprocess
from keras_facenet import FaceNet

# ==========================================
#              CONFIGURACIÓN
# ==========================================
# 1. Pon aquí EXACTAMENTE el nombre de la carpeta que creaste en el paso 1
USUARIO_AUTORIZADO = "Paul"  

# 2. Qué programa o archivo quieres abrir si el acceso es correcto?
# Puede ser 'calc.exe', 'notepad.exe', o la ruta de un archivo 'secreto.txt'
PROGRAMA_A_ABRIR = "calc.exe" 

# 3. Cuántos cuadros seguidos debe reconocerte para darte acceso (Seguridad)
UMBRAL_CONFIANZA = 20  
# ==========================================

# Cargar modelos
print("[INFO] Cargando sistema de seguridad...")
embedder = FaceNet()

try:
    with open("output/classifier.pickle", "rb") as f:
        model = pickle.load(f)
    with open("output/le.pickle", "rb") as f:
        le = pickle.load(f)
except FileNotFoundError:
    print("[ERROR] Ejecuta primero el paso 02_entrenar.py")
    exit()

# Detector Facial
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

contador_acceso = 0  # Cuenta cuántos frames te ha reconocido seguidos

print("[INFO] Sistema de Acceso Biométrico INICIADO.")

while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    # Si no hay caras, reseteamos el contador de seguridad
    if len(faces) == 0:
        contador_acceso = 0

    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]
        
        try:
            # Preprocesamiento
            face_roi = cv2.resize(face_roi, (160, 160))
            face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            samples = np.expand_dims(face_roi, axis=0)
            embedding = embedder.embeddings(samples)
            
            # Predicción
            preds = model.predict_proba(embedding)[0]
            j = np.argmax(preds)
            proba = preds[j]
            name = le.classes_[j]

            # Lógica de Acceso
            color = (0, 0, 255) # Rojo por defecto
            text = "ACCESO DENEGADO"

            if name == USUARIO_AUTORIZADO and proba > 0.70:
                color = (0, 255, 0) # Verde
                contador_acceso += 1
                progreso = int((contador_acceso / UMBRAL_CONFIANZA) * 100)
                text = f"Verificando: {progreso}%"
                
                # Barra de progreso visual
                cv2.rectangle(frame, (x, y+h+10), (x + int(w * (progreso/100)), y+h+20), (0, 255, 0), -1)

                # --- MOMENTO DE ACCESO CONCEDIDO ---
                if contador_acceso >= UMBRAL_CONFIANZA:
                    cv2.putText(frame, "ACCESO CONCEDIDO", (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow("Sistema Biometrico", frame)
                    cv2.waitKey(1000) # Esperar 1 seg para ver el mensaje
                    
                    print(f"[EXITO] Bienvenido {name}. Abriendo sistema...")
                    cap.release()
                    cv2.destroyAllWindows()
                    
                    # ABRIR EL PROGRAMA O ARCHIVO
                    try:
                        # Intenta abrir el archivo/programa
                        if os.name == 'nt': # Si es Windows
                            os.startfile(PROGRAMA_A_ABRIR)
                        else:
                            subprocess.call(['xdg-open', PROGRAMA_A_ABRIR])
                    except Exception as e:
                        print(f"Error al abrir el archivo: {e}")
                    
                    exit() # Terminar el script
            else:
                contador_acceso = 0 # Si detecta a otro o duda, reinicia la cuenta
                text = "Desconocido / No Autorizado"

            # Dibujar cuadro
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        except Exception as e:
            pass

    cv2.imshow("Sistema Biometrico", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()