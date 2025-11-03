import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from datetime import datetime
import time

# -----------------------------
# Load trained model
# -----------------------------
model = load_model('model/mask_detector.h5')

# -----------------------------
# Initialize webcam
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam. Try changing index to 1 or 2.")
    exit()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# -----------------------------
# Create folders for screenshots
# -----------------------------
os.makedirs("screenshots/Mask", exist_ok=True)
os.makedirs("screenshots/NoMask", exist_ok=True)

# -----------------------------
# FPS calculation
# -----------------------------
start_time = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)  # ensure RGB
        face_resized = cv2.resize(face_img, (128,128))
        face_array = np.expand_dims(face_resized/255.0, axis=0)  # normalize

        pred = model.predict(face_array, verbose=0)[0][0]

        # 🔹 Swap logic for dataset
        if pred < 0.5:
            label = "No Mask"
            color = (0, 0, 255)  # red
        else:
            label = "Mask"
            color = (0, 255, 0)  # green

        confidence = (1 - pred) if pred < 0.5 else pred
        label_text = f"{label} ({confidence*100:.1f}%)"

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # FPS display
    elapsed = time.time() - start_time
    fps = frame_count / elapsed
    cv2.putText(frame, f"FPS: {fps:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    # Show frame
    cv2.imshow("Professional Mask Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_folder = "Mask" if pred >= 0.5 else "NoMask"
        filename = f"screenshots/{save_folder}/{label}_{timestamp}.png"
        cv2.imwrite(filename, frame)
        print(f"Saved screenshot: {filename}")

cap.release()
cv2.destroyAllWindows()
