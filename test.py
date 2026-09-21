import cv2
from ultralytics import YOLO

MODEL_PATH = "yolov8n.pt"
CONF = 0.5


def main():
    model = YOLO(MODEL_PATH)
    phone_ids = {i for i, n in model.names.items() if n == "cell phone"}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Camera 0 unavailable")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame, conf=CONF, verbose=False)
            annotated_frame = results[0].plot()
            phones = [b for b in results[0].boxes if int(b.cls[0]) in phone_ids]
            text = f"Phone x{len(phones)}" if phones else "No Phone"
            color = (0, 255, 0) if phones else (0, 0, 255)
            cv2.putText(annotated_frame, text, (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.imshow("YOLO Phone Detection", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
