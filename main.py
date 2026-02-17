import cv2
import time
from ultralytics import YOLO

# ==============================
# Configuration
# ==============================

MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.5

# ==============================
# Load Model
# ==============================

model = YOLO(MODEL_PATH)

# ==============================
# Detection Function
# ==============================

def process_stream(source):

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Error opening video source")
        return

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO Tracking (no verbose logs)
        results = model.track(
            frame,
            conf=CONF_THRESHOLD,
            persist=True,
            verbose=False
        )

        if results[0].boxes.id is not None:

            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()

            for box, obj_id, cls in zip(boxes, ids, classes):

                x1, y1, x2, y2 = map(int, box)
                class_name = model.names[int(cls)]

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Draw label
                cv2.putText(
                    frame,
                    f"{class_name} ID:{int(obj_id)}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # ==============================
        # FPS
        # ==============================

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
        prev_time = current_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        cv2.imshow("YOLOv8 Real-Time Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==============================
# Run Webcam
# ==============================

if __name__ == "__main__":
    process_stream(0)
