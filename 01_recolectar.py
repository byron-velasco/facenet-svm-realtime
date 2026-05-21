import cv2
import os

# Configuración
NOMBRE_PERSONA = input("Ingresa el nombre de la persona: ")
OUTPUT_FOLDER = f"dataset/{NOMBRE_PERSONA}"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Cargar el detector de rostros de OpenCV (Haar Cascade)
# Esto ya viene instalado con opencv-python
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

count = 0
max_images = 50

print(f"[INFO] Recolectando fotos para {NOMBRE_PERSONA}. Mira a la cámara...")

while count < max_images:
    ret, frame = cap.read()
    if not ret: break

    # Convertir a escala de grises para la detección
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detectar rostros (ajusta minNeighbors si detecta muchas cosas que no son caras)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Dibujar rectángulo
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Guardar rostro
        try:
            # Dar un poco de margen al recorte
            p = 5 # padding
            face_img = frame[y-p:y+h+p, x-p:x+w+p]
            
            if face_img.size != 0:
                face_img = cv2.resize(face_img, (160, 160))
                path = f"{OUTPUT_FOLDER}/img_{count}.jpg"
                cv2.imwrite(path, face_img)
                count += 1
        except Exception as e:
            pass

    cv2.putText(frame, f"Capturas: {count}/{max_images}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Recoleccion de Datos (OpenCV)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Recolección completada.")