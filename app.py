import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('emotion_model.h5')
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
print("Face cascade loaded")  # ADD THIS

cap = cv2.VideoCapture(0)
print("Camera opened, ret =", cap.isOpened())  # ADD THIS

while True:
    ret, frame = cap.read()
    print("Frame captured, ret =", ret)  # ADD THIS
    if not ret:
        print("No frame from camera!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype('float32') / 255.0
        roi_gray = np.expand_dims(roi_gray, axis=-1)
        roi_gray = np.expand_dims(roi_gray, axis=0)

        preds = model.predict(roi_gray, verbose=0)
        label_idx = np.argmax(preds[0])
        label = emotion_labels[label_idx]

        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cv2.imshow('Emotion Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
# use this prompt to run the app
#cd C:\Users\MOHITH\emotion_project
#python app.py
