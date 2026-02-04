import cv2
import os

# ---------- BASE DIRECTORY ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- LOAD FACE DETECTOR ----------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------- LOAD TRAINED MODEL ----------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(os.path.join(BASE_DIR, "face_model.yml"))

# ---------- LABEL MAPPING ----------
labels = {
    0: "Rihan",
    1: "Kavitha"
}

# ---------- FACE RECOGNITION FUNCTION ----------
def recognize_face(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    results = []

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]

        # Resize ROI to match training size
        roi = cv2.resize(roi, (200, 200))

        label, confidence = recognizer.predict(roi)

        if confidence < 70:
            name = labels.get(label, "Unknown")
        else:
            name = "Unknown"

        results.append((x, y, w, h, name, round(confidence, 2)))

    return results
