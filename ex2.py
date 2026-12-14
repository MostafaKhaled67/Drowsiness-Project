import cv2
import numpy as np
import time
import winsound
from keras.models import load_model
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.metrics import confusion_matrix, classification_report 
from keras_preprocessing.image import ImageDataGenerator
  


model_path = r"C:\Users\musta\Desktop\project by transfer learning model\my_model.h5"
model = load_model(model_path)
print(" Model loaded successfully!")
model.summary()


frequency = 2500   
duration = 1000    
closed_start_time = None  


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError(" Cannot open webcam")

print(" Webcam started. Press 'q' to quit.")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    status = "Closed"
    color = (0, 0, 255)
    
    if closed_start_time is None:
                        closed_start_time = time.time()
    elif time.time() - closed_start_time >= 3:
                        winsound.Beep(frequency, duration)
                        closed_start_time = None
    
    eyes_detected = False
    

    
    for (x, y, w, h) in faces:
        roi_color = frame[y:y+h, x:x+w]
        roi_gray = gray[y:y+h, x:x+w]

       
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 4)

        for (ex, ey, ew, eh) in eyes:
            eye_img = roi_color[ey:ey+eh, ex:ex+ew]
            if eye_img.size == 0:
                continue

            try:
              
            
                eye_resized = cv2.resize(eye_img, (224, 224))
                eye_resized = eye_resized / 255.0
                eye_resized = np.expand_dims(eye_resized, axis=0)

               
                pred = model.predict(eye_resized, verbose=0)

    
                if pred.shape[1] == 2:
                    open_prob = pred[0][1]
                    closed_prob = pred[0][0]
                else:
                   
                    open_prob = 1 - pred[0][0]
                    closed_prob = pred[0][0]

                
                if closed_prob > open_prob:
                    label = "Open"
                    color = (0, 255, 0)
                    closed_start_time = None

                    
                else:
                    label = "Closed"
                    color = (0, 0, 255)

                    if closed_start_time is None:
                        closed_start_time = time.time()
                    elif time.time() - closed_start_time >= 3:
                        winsound.Beep(frequency, duration)
                        closed_start_time = None

                
               
                eyes_detected = True
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                cv2.putText(roi_color, label, (ex, ey-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                status = label + " Eyes"

            except Exception as e:
                print(f" Error in prediction: {e}")
                continue

   
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("Drowsiness Detection", frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()

