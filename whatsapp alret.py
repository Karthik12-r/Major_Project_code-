from ultralytics import YOLO
import cv2
from plyer import notification
import time
import os
# import pywhatkit as kit   # ❌ WhatsApp disabled
import winsound
from datetime import datetime

# -------- SETTINGS --------
# PHONE_NUMBER = "+917019217475"  # ❌ Not needed now
SAVE_PATH = r"D:\MAJOR PROJECT\Detected images"
RUN_DURATION = 30  # seconds
# --------------------------

model = YOLO("yolov8n.pt")

# Create folder
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

# -------- VIDEO SETUP --------
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

video_filename = os.path.join(
    SAVE_PATH,
    f"recording_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.avi"
)

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(video_filename, fourcc, 20.0, (frame_width, frame_height))
# ----------------------------

last_alert_time = 0
alert_interval = 20

start_time = time.time()

cv2.namedWindow("YOLOv8 Detection", cv2.WINDOW_NORMAL)

while True:
    # ⏱ AUTO STOP AFTER 30 SECONDS
    if time.time() - start_time > RUN_DURATION:
        print("Stopped automatically after 30 seconds")
        break

    ret, frame = cap.read()

    if not ret:
        print("Error: Can't receive frame")
        break

    # Run YOLO detection
    results = model(frame)
    annotated_frame = results[0].plot()

    detected_labels = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            detected_labels.append(label)

    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cv2.rectangle(annotated_frame, (5, 5), (350, 40), (0, 0, 0), -1)
    cv2.putText(annotated_frame, timestamp, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 255), 2)

    # Write video
    out.write(annotated_frame)

    current_time = time.time()

    if current_time - last_alert_time > alert_interval:

        # 🚨 HIGH ALERT
        if any(obj in detected_labels for obj in ["knife", "gun"]):
            print("HIGH ALERT: Weapon detected!")

            for _ in range(5):
                winsound.Beep(1000, 500)

            cv2.putText(annotated_frame, "HIGH ALERT: WEAPON DETECTED!",
                        (50, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (0, 0, 255),
                        3)

            filename = os.path.join(SAVE_PATH, f"high_alert_{int(current_time)}.jpg")
            cv2.imwrite(filename, annotated_frame)

            notification.notify(
                title="🚨 HIGH ALERT!",
                message="Weapon detected near door!",
                timeout=5
            )

            # ❌ WhatsApp disabled
            """
            try:
                kit.sendwhatmsg_instantly(
                    PHONE_NUMBER,
                    f"🚨 HIGH ALERT!\nWeapon detected!\nImage saved at:\n{filename}",
                    wait_time=10,
                    tab_close=True
                )
            except Exception as e:
                print("WhatsApp Error:", e)
            """

            last_alert_time = current_time

        # ⚠️ NORMAL ALERT
        elif "person" in detected_labels:
            print("Alert: Person detected!")

            cv2.putText(annotated_frame, "ALERT: PERSON DETECTED!",
                        (50, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (0, 0, 255),
                        3)

            filename = os.path.join(SAVE_PATH, f"person_{int(current_time)}.jpg")
            cv2.imwrite(filename, annotated_frame)

            notification.notify(
                title="Alert",
                message="Someone is near the door",
                timeout=5
            )

            # ❌ WhatsApp disabled
            """
            try:
                kit.sendwhatmsg_instantly(
                    PHONE_NUMBER,
                    f"⚠️ Person detected!\nImage saved at:\n{filename}",
                    wait_time=10,
                    tab_close=True
                )
            except Exception as e:
                print("WhatsApp Error:", e)
            """

            last_alert_time = current_time

    cv2.imshow("YOLOv8 Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()