#!/usr/bin/env python3
"""
main_system.py
Single-file deployment for Safe Driving system:
- loads my_model.tflite (TensorFlow Lite)
- captures camera frames using Picamera2 (for Raspberry Pi Camera Rev 1.3)
- runs detection loop with OpenCV processing
- when eyes closed >= 3s -> triggers emergency flow (in separate thread)
- emergency flow executes stages (buzzer, vibrator, hazard, lane change, slow down, SMS)
- ultrasonic sensor monitored during emergency; stops car immediately if obstacle <= 2m
- uses /tmp/driver_state.txt and /tmp/action_stage.txt for communication/persistence
"""
import sys
sys.path.append('/usr/lib/python3/dist-packages')

import os
import time
import threading
import subprocess
from pathlib import Path

# GPIO setup (RPi only)
try:
    import RPi.GPIO as GPIO
    ON_RPI = True
except Exception:
    ON_RPI = False
    class GPIO_Mock:
        BCM = "BCM"
        OUT = "OUT"
        LOW = 0
        HIGH = 1
        def setwarnings(self, v): pass
        def setmode(self, m): pass
        def setup(self, pin, mode): pass
        def output(self, pin, val): print(f"[GPIO MOCK] pin {pin} -> {val}")
        def cleanup(self): pass
    GPIO = GPIO_Mock()

# Camera: force Picamera2 (required for Pi Camera Rev 1.3)
from picamera2 import Picamera2
import cv2
import numpy as np

# TensorFlow Lite Runtime (lightweight for Raspberry Pi)
try:
    import tflite_runtime.interpreter as tflite
except Exception as e:
    print("ERROR: tflite-runtime not available. Install with:")
    print("  pip3 install tflite-runtime")
    raise

# ---------- Configurable pins ----------
BUZZER_PIN = 17
VIBRATOR_PIN = 27
HAZARD_PIN = 22
IN1, IN2, IN3, IN4 = 5, 6, 13, 19
ESP_TRIG = 26

# ---------- Files for inter-process/state ----------
DRIVER_STATE_FILE = "/tmp/driver_state.txt"
EMERGENCY_FLAG = "/tmp/emergency_running"
STAGE_FILE = "/tmp/action_stage.txt"

# ---------- Timing and thresholds ----------
EYE_CLOSED_THRESHOLD = 3.0
STAGE_WAIT = 3.0
ULTRASONIC_STOP_DIST_M = 2.0

# ---------- GPIO setup ----------
GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
for pin in [BUZZER_PIN, VIBRATOR_PIN, HAZARD_PIN, IN1, IN2, IN3, IN4, ESP_TRIG]:
    try:
        GPIO.setup(pin, GPIO.OUT)
        GPIO.output(pin, GPIO.LOW)
    except Exception:
        pass

def stop_car():
    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.LOW)

def turn_right():
    GPIO.output(IN1, GPIO.HIGH)
    GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.LOW)

def send_esp_signal():
    print("[ACTION] Sending emergency trigger to ESP/mobile app")
    GPIO.output(ESP_TRIG, GPIO.HIGH)
    time.sleep(0.5)
    GPIO.output(ESP_TRIG, GPIO.LOW)

def reset_all_outputs():
    GPIO.output(BUZZER_PIN, GPIO.LOW)
    GPIO.output(VIBRATOR_PIN, GPIO.LOW)
    GPIO.output(HAZARD_PIN, GPIO.LOW)
    stop_car()

# ---------- helper: read/write state files ----------
def write_driver_state(state: str):
    try:
        with open(DRIVER_STATE_FILE, "w") as f:
            f.write(state)
    except Exception as e:
        print("Warning: cannot write driver state:", e)

def read_driver_state() -> str:
    try:
        with open(DRIVER_STATE_FILE) as f:
            return f.read().strip()
    except Exception:
        return "AWAKE"

def save_stage(stage: int):
    try:
        with open(STAGE_FILE, "w") as f:
            f.write(str(stage))
    except Exception as e:
        print("Warning: cannot save stage:", e)

def load_stage() -> int:
    try:
        with open(STAGE_FILE) as f:
            return int(f.read().strip())
    except Exception:
        return 0

# ---------- ultrasonic placeholder ----------
def read_ultrasonic_distance_m():
    return 99.0  # TODO: implement real sensor
# ---------- beep function ----------
def play_beep(frequency=2500, duration_ms=500):
    if os.name == "nt":
        import winsound
        winsound.Beep(int(frequency), int(duration_ms))
    else:
        cmd = f"play -nq -t alsa synth {duration_ms/1000} sine {frequency} >/dev/null 2>&1"
        subprocess.call(cmd, shell=True)

# ---------- Emergency flow (stages) ----------
def driver_awake_check() -> bool:
    return read_driver_state() == "AWAKE"

def emergency_flow_main():
    print("[EMERGENCY] Starting emergency flow...")
    if os.path.exists(EMERGENCY_FLAG):
        print("[EMERGENCY] Already running - exiting duplicate start.")
        return

    open(EMERGENCY_FLAG, "w").close()
    
    
    try:
        stage = load_stage()
        print(f"[EMERGENCY] Resuming from stage {stage}")

        buzzer_on = False
        vibrator_on = False
        hazard_steady = False

        while True:
            dist = read_ultrasonic_distance_m()
            if dist <= ULTRASONIC_STOP_DIST_M:
                print(f"[EMERGENCY] Obstacle at {dist:.2f} m — stopping car")
                stop_car()
                GPIO.output(HAZARD_PIN, GPIO.HIGH)
                hazard_steady = True

            if driver_awake_check():
                print("[EMERGENCY] Driver awake — stopping emergency")
                reset_all_outputs()
                save_stage(0)
                break

            if stage == 0:
                print("[EMERGENCY] Stage 0: Buzzer ON")
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                buzzer_on = True
                t0 = time.time()
                while time.time() - t0 < STAGE_WAIT:
                    if driver_awake_check(): break
                    time.sleep(0.2)
                if driver_awake_check():
                    reset_all_outputs(); save_stage(0); break
                stage = 1
                save_stage(stage)
                continue

            if stage == 1:
                print("[EMERGENCY] Stage 1: Buzzer + Vibrator ON")
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                GPIO.output(VIBRATOR_PIN, GPIO.HIGH)
                vibrator_on = True
                t0 = time.time()
                while time.time() - t0 < STAGE_WAIT:
                    if driver_awake_check(): break
                    if read_ultrasonic_distance_m() <= ULTRASONIC_STOP_DIST_M:
                        break
                    time.sleep(0.2)
                if driver_awake_check():
                    reset_all_outputs(); save_stage(0); break
                stage = 2
                save_stage(stage)
                continue

            if stage == 2:
                print("[EMERGENCY] Stage 2: Hazard flashing + Turn Right")
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                GPIO.output(VIBRATOR_PIN, GPIO.HIGH)
                t0 = time.time()
                while time.time() - t0 < STAGE_WAIT:
                    if driver_awake_check(): break
                    if read_ultrasonic_distance_m() <= ULTRASONIC_STOP_DIST_M:
                        print("[EMERGENCY] Cannot change lane — obstacle detected")
                        break
                    GPIO.output(HAZARD_PIN, GPIO.HIGH)
                    time.sleep(0.4)
                    GPIO.output(HAZARD_PIN, GPIO.LOW)
                    time.sleep(0.4)
                if driver_awake_check():
                    reset_all_outputs(); save_stage(0); break
                turn_right()
                time.sleep(0.5)
                stop_car()
                stage = 3
                save_stage(stage)
                continue
            if stage == 3:
                print("[EMERGENCY] Stage 3: Slow down (stop)")
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                GPIO.output(VIBRATOR_PIN, GPIO.HIGH)
                stop_car()
                t0 = time.time()
                while time.time() - t0 < STAGE_WAIT:
                    if driver_awake_check(): break
                    time.sleep(0.2)
                if driver_awake_check():
                    reset_all_outputs(); save_stage(0); break
                GPIO.output(HAZARD_PIN, GPIO.HIGH)
                hazard_steady = True
                stage = 4
                save_stage(stage)
                continue

            if stage == 4:
                print("[EMERGENCY] Stage 4: Final - Send alert")
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                GPIO.output(VIBRATOR_PIN, GPIO.HIGH)
                GPIO.output(HAZARD_PIN, GPIO.HIGH)
                stop_car()
                t0 = time.time()
                while time.time() - t0 < STAGE_WAIT * 2:
                    if driver_awake_check(): break
                    if read_ultrasonic_distance_m() <= ULTRASONIC_STOP_DIST_M:
                        print("[EMERGENCY] Obstacle in final stage")
                    time.sleep(0.5)
                if driver_awake_check():
                    reset_all_outputs(); save_stage(0); break
                print("[EMERGENCY] Sending emergency SMS/location (placeholder)")
                send_esp_signal()
                stage = 5
                save_stage(stage)
                print("[EMERGENCY] Completed final stage.")
                break

            time.sleep(0.2)

    except Exception as ex:
        print("[EMERGENCY] Exception:", ex)
    finally:
        print("[EMERGENCY] Cleaning up")
        reset_all_outputs()
        try:
            if os.path.exists(EMERGENCY_FLAG):
                os.remove(EMERGENCY_FLAG)
        except Exception:
            pass

# ---------- Camera capture (Picamera2 only) ----------
latest_frame = None
frame_lock = threading.Lock()

def camera_thread_picamera2(picam2):
    global latest_frame
    while True:
        frame = picam2.capture_array()
        with frame_lock:
            latest_frame = frame.copy()

# ---------- Load TensorFlow Lite model ----------
MODEL_PATH = "/home/team/tflite1/my_model.tflite"
if not Path(MODEL_PATH).exists():
    print("ERROR: TFLite model not found:", MODEL_PATH)
    raise SystemExit(1)

print("[MODEL] Loading TensorFlow Lite model...")
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_shape = input_details[0]['shape']
_, in_h, in_w, in_c = input_shape
print(f"[MODEL] Input shape: {in_h}x{in_w}x{in_c}")

# ---------- Setup Picamera2 ----------
picam2 = Picamera2()
video_config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
picam2.configure(video_config)
picam2.start()
cam_thread = threading.Thread(target=camera_thread_picamera2, args=(picam2,), daemon=True)
cam_thread.start()

# ---------- Haar cascades ----------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

# ---------- Main detection loop ----------
closed_start_time = None

def start_emergency_if_needed():
    if not os.path.exists(EMERGENCY_FLAG):
        t = threading.Thread(target=emergency_flow_main, daemon=True)
        t.start()

print("[SYSTEM] Starting main detection loop. Press 'q' in window or Ctrl+C to stop.")
try:
    while True:
        with frame_lock:
            if latest_frame is None:
                time.sleep(0.01)
                continue
            frame_rgb = latest_frame.copy()

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        status = "No Eyes"
        eyes_detected = False

        for (x, y, w, h) in faces:
            roi_color = frame_bgr[y:y+h, x:x+w]
            roi_gray = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 4)
            for (ex, ey, ew, eh) in eyes:
                eye_img = roi_color[ey:ey+eh, ex:ex+ew]
                if eye_img.size == 0:
                    continue
                try:
                    img = cv2.resize(cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB), (in_w, in_h))
                    img = img.astype(np.float32) / 255.0
                    img = np.expand_dims(img, axis=0)

                    interpreter.set_tensor(input_details[0]['index'], img)
                    interpreter.invoke()
                    pred = interpreter.get_tensor(output_details[0]['index'])

                    closed = False
                    p = np.array(pred).reshape(-1)
                    if p.size >= 2:
                        closed = float(p[0]) > float(p[1])
                    else:
                        closed = float(p[0]) > 0.5

                    if closed:
                        label = "Open"
                        closed_start_time = None
                        write_driver_state("AWAKE")
                    else:
                        label = "Closed"
                        if closed_start_time is None:
                            closed_start_time = time.time()
                        elif time.time() - closed_start_time >= EYE_CLOSED_THRESHOLD:
                            write_driver_state("ASLEEP")
                            start_emergency_if_needed()

                    status = label + " Eyes"
                    eyes_detected = True
                    color = (0, 255, 0) if label == "Open" else (0, 0, 255)
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                    cv2.putText(roi_color, label, (ex, ey-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                except Exception as e:
                    print("[DETECT] Exception:", e)

        if not eyes_detected:
            label = "Closed"
        if closed_start_time is None:
                            closed_start_time = time.time()
        elif time.time() - closed_start_time >= EYE_CLOSED_THRESHOLD:
                            write_driver_state("ASLEEP")
                            start_emergency_if_needed()

        cv2.putText(frame_bgr, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.imshow("Drowsiness Detection", frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\n[SYSTEM] Interrupted by user")

finally:
    print("[SYSTEM] Exiting. Cleaning up.")
    try:
        picam2.stop()
    except Exception:
        pass
    cv2.destroyAllWindows()
    reset_all_outputs()
    try:
        if os.path.exists(EMERGENCY_FLAG):
            os.remove(EMERGENCY_FLAG)
    except Exception:
        pass
    GPIO.cleanup()