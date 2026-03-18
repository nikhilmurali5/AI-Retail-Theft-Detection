import cv2
from ultralytics import YOLO
import time
from playsound import playsound

model = YOLO("yolov8n.pt")

target_classes = ["person", "bottle", "cell phone", "backpack", "handbag"]

cap = cv2.VideoCapture(0)

# Tracking
object_memory = set()
stable_counter = 0
missing_counter = 0

threshold = 3
stable_threshold = 3   # object must be seen for few frames
last_alert_time = 0
alert_cooldown = 5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    current_objects = set()
    persons_detected = False

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        if label == "person":
            persons_detected = True

        if label in target_classes and label != "person":
            current_objects.add(label)

    # ✅ Step 1: Build stable memory
    if current_objects:
        stable_counter += 1
    else:
        stable_counter = 0

    if stable_counter >= stable_threshold:
        object_memory = current_objects.copy()

    # ✅ Step 2: Check disappearance
    missing_objects = object_memory - current_objects

    if missing_objects and persons_detected:
        missing_counter += 1
    else:
        missing_counter = 0

    current_time = time.time()

    # 🚨 Alert
    if missing_counter >= threshold:
        if current_time - last_alert_time > alert_cooldown:

            cv2.putText(frame, "⚠️ POSSIBLE THEFT ALERT",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 0, 255), 3)

            print("ALERT: Possible theft detected!")

            try:
                playsound("alert.mp3")
            except:
                pass

            last_alert_time = current_time
            missing_counter = 0
            object_memory.clear()

    annotated_frame = results.plot()
    cv2.imshow("AI Retail Theft Detection System", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()