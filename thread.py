import cv2
import numpy as np
import time
import winsound
from keras.models import load_model

# ------------------------------
# تحميل الموديل
# ------------------------------
model_path = r"C:\Users\musta\Desktop\project by transfer learning model\my_model.h5"
model = load_model(model_path)
print("✅ Model loaded successfully!")

# ------------------------------
# تحميل كاشف الوجه والعين
# ------------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# ------------------------------
# إعداد الكاميرا
# ------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam.")
    exit()

print("📷 Webcam started. Press 'q' to quit.")

# ------------------------------
# متغيرات التتبع
# ------------------------------
eye_closed_start = None
ALERT_DURATION = 3  # عدد الثواني لإطلاق الإنذار بعد غلق العينين

# ------------------------------
# الحلقة الأساسية
# ------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    # تصغير الإطار لتقليل الحمل
    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # اكتشاف الوجوه
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)

        for (ex, ey, ew, eh) in eyes:
            eye = roi_color[ey:ey+eh, ex:ex+ew]

            # ✅ هنا التعديل المهم
            eye = cv2.resize(eye, (224, 224))
            eye = cv2.cvtColor(eye, cv2.COLOR_BGR2RGB)  # تحويل للصورة الملونة
            eye = eye / 255.0
            eye = np.expand_dims(eye, axis=0)  # الشكل النهائي (1, 224, 224, 3)

            # التنبؤ بالحالة
            prediction = model.predict(eye, verbose=0)
            label = "Open" if np.argmax(prediction) == 0 else "Closed"
            color = (0, 255, 0) if label == "Open" else (0, 0, 255)

            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
            cv2.putText(roi_color, label, (ex, ey-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # تحقق من حالة الإغلاق
            if label == "Closed":
                if eye_closed_start is None:
                    eye_closed_start = time.time()
                elif time.time() - eye_closed_start >= ALERT_DURATION:
                    winsound.Beep(2500, 1000)
                    cv2.putText(frame, "DROWSINESS ALERT!", (100, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            else:
                eye_closed_start = None

    # عرض الصورة
    cv2.imshow("Drowsiness Detection (Optimized)", frame)

    # الخروج عند الضغط على q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ------------------------------
# إنهاء البرنامج
# ------------------------------
cap.release()
cv2.destroyAllWindows()
print("👋 Exited successfully.")
