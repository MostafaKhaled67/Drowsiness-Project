import cv2
import numpy as np
import time
import winsound
from keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.metrics import confusion_matrix, classification_report 
from keras_preprocessing.image import ImageDataGenerator


# Load the trained model
model = load_model(r"C:\Users\musta\Desktop\project by transfer learning model\my_model.h5")
print("✅ Model loaded successfully!")
model.summary()

# Parameters for alarm
frequency = 2500  # Frequency of beep sound
duration = 1000   # Duration of beep sound in ms
closed_start_time = None  # To track when eyes are first detected as closed

# Load Haar Cascade classifiers for face and eyes detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("❌ Cannot open webcam")

while True:
    # Capture frame from webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    status = "No Eyes"  # Default status
    eyes_detected = False

    # Loop through each detected face
    for (x, y, w, h) in faces:
        roi_color = frame[y:y+h, x:x+w]  # Region of interest (face in color)
        roi_gray = gray[y:y+h, x:x+w]    # Region of interest (face in gray)

        # Detect eyes inside the face ROI
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 4)
        for (ex, ey, ew, eh) in eyes:
            # Extract eye region
            eye_img = roi_color[ey:ey+eh, ex:ex+ew]
            if eye_img.size == 0:
                continue

            try:
                # Preprocess the eye image for the model
                eye_resized = cv2.resize(eye_img, (224, 224))  # Resize to model input
                eye_resized = eye_resized / 255.0              # Normalize to [0,1]
                eye_resized = np.expand_dims(eye_resized, axis=0)  # Add batch dimension

                # Predict eye state (Open/Closed)
                pred = model.predict(eye_resized, verbose=0)

                if pred[0][0] > pred[0][1]:
                    # Eye is closed
                    label = "Closed"
                    if closed_start_time is None:
                        closed_start_time = time.time()
                    elif time.time() - closed_start_time >= 3:
                        # Trigger alarm if eyes closed for >= 3 seconds
                        winsound.Beep(frequency, duration)
                        closed_start_time = None
                else:
                    # Eye is open
                    label = "Open"
                    closed_start_time = None

                # Update status and draw bounding box + label
                status = label + " Eyes"
                eyes_detected = True
                color = (0, 255, 0) if label == "Open" else (0, 0, 255)
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                cv2.putText(roi_color, label, (ex, ey-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            except Exception as e:
                pass

    # If no eyes are detected
    if not eyes_detected:
        status = "No Eyes Detected"

    # Show status on the main frame
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("Drowsiness Detection", frame)

    # Exit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()
