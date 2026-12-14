import RPi.GPIO as GPIO
import time
import cv2
import numpy as np
import winsound
from keras.models import load_model

# ----------------- Raspberry Pi Setup -----------------
GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)

# Define GPIO pins
BUZZER = 17
VIBRATOR = 27
HAZARD = 22
IN1, IN2, IN3, IN4 = 5, 6, 13, 19
ESP_TRIG = 26

# Ultrasonic Sensor Pins
TRIG = 23
ECHO = 24

# Setup all output pins and initialize to LOW
output_pins = [BUZZER, VIBRATOR, HAZARD, IN1, IN2, IN3, IN4, ESP_TRIG]
for pin in output_pins:
    GPIO.setup(pin, GPIO.OUT)
    GPIO.output(pin, GPIO.LOW)

GPIO.setup(TRIG, GPIO.OUT)
GPIO.setup(ECHO, GPIO.IN)
GPIO.output(TRIG, GPIO.LOW)


def stop_car():
    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.LOW)


def turn_right():
    GPIO.output(IN1, GPIO.HIGH)  # Left forward
    GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.LOW)


def send_esp_signal():
    print("📡 Sending emergency signal to mobile app...")
    GPIO.output(ESP_TRIG, GPIO.HIGH)
    time.sleep(0.5)
    GPIO.output(ESP_TRIG, GPIO.LOW)


def reset_all():
    GPIO.output(BUZZER, GPIO.LOW)
    GPIO.output(VIBRATOR, GPIO.LOW)
    GPIO.output(HAZARD, GPIO.LOW)
    stop_car()


def measure_distance():
    GPIO.output(TRIG, GPIO.HIGH)
    time.sleep(0.00001)
    GPIO.output(TRIG, GPIO.LOW)

    while GPIO.input(ECHO) == 0:
        pulse_start = time.time()
    while GPIO.input(ECHO) == 1:
        pulse_end = time.time()

    pulse_duration = pulse_end - pulse_start
    distance = pulse_duration * 17150
    return round(distance, 2)


def safe_sleep_with_distance_check(duration, stop_motors=True):
    start_time = time.time()
    while (time.time() - start_time) < duration:
        try:
            dist = measure_distance()
            if dist <= 100.0 and stop_motors:
                print(f"🚧 Obstacle detected at {dist} cm! Stopping car.")
                stop_car()
                time.sleep(duration - (time.time() - start_time))
                return True
        except:
            pass
        time.sleep(0.1)
    return False


# ----------------- Eye Detection Setup -----------------
model = load_model(r"C:\Users\musta\Desktop\project by transfer learning model\my_model.h5")
print("✅ Model loaded successfully!")

frequency = 2500
duration = 1000
closed_start_time = None

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("❌ Cannot open webcam")

driver_awake = True  # global variable to track eye status


def check_eyes_state():
    """Check driver eyes using model and return True if awake, False if drowsy."""
    global closed_start_time, driver_awake
    ret, frame = cap.read()
    if not ret:
        return driver_awake

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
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

                if pred[0][0] > pred[0][1]:
                    label = "Closed"
                    if closed_start_time is None:
                        closed_start_time = time.time()
                    elif time.time() - closed_start_time >= 3:
                        winsound.Beep(frequency, duration)
                        driver_awake = False
                        closed_start_time = None
                else:
                    label = "Open"
                    closed_start_time = None
                    driver_awake = True
                eyes_detected = True
            except:
                pass

    cv2.imshow("Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        raise KeyboardInterrupt
    return driver_awake


def is_awake():
    """Replace manual input with real eye detection result."""
    return check_eyes_state()


# ----------------- Main Control Loop -----------------
def main():
    print("🚗 Safe Driving System Active!")
    try:
        while True:
            if not is_awake():
                print("\n😴 Stage 1: Buzzer for 3 seconds")
                GPIO.output(BUZZER, GPIO.HIGH)
                safe_sleep_with_distance_check(3)

                if is_awake():
                    reset_all()
                    continue

                print("\n⚡ Stage 2: Buzzer + Vibrator")
                GPIO.output(BUZZER, GPIO.HIGH)
                GPIO.output(VIBRATOR, GPIO.HIGH)
                safe_sleep_with_distance_check(3)

                if is_awake():
                    reset_all()
                    continue

                print("\n🚨 Stage 3: + Hazard + Turn Right")
                GPIO.output(BUZZER, GPIO.HIGH)
                GPIO.output(VIBRATOR, GPIO.HIGH)
                GPIO.output(HAZARD, GPIO.HIGH)
                turn_right()
                safe_sleep_with_distance_check(3)
                stop_car()

                if is_awake():
                    reset_all()
                    continue

                print("\n🛑 Stage 4: Slow Down")
                stop_car()
                safe_sleep_with_distance_check(2)

                if is_awake():
                    reset_all()
                    continue

                print("\n📡 Stage 5: Emergency Alert")
                send_esp_signal()
                print("✅ Emergency alert sent to mobile app!")

            else:
                reset_all()
                print("🙂 Driver is awake - system idle")

    except KeyboardInterrupt:
        print("\n🛑 System stopped by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        GPIO.cleanup()


# ----------------- Run System -----------------
main()
