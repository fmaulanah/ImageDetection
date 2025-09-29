import cv2
from ultralytics import YOLO

# Load pretrained YOLOv8 model (on COCO dataset)
model = YOLO("yolov8n.pt")  # "n" = nano (fastest). You can also try yolov8s.pt for more accuracy.

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO prediction
    results = model(frame)

    # Draw results on frame
    annotated_frame = results[0].plot()

    # Check if phone detected
    phone_detected = False
    for box in results[0].boxes:
        cls = int(box.cls[0])  # class id
        label = model.names[cls]
        if "phone" in label.lower():
            phone_detected = True

    # Add text
    if phone_detected:
        cv2.putText(annotated_frame, "Phone Detected", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(annotated_frame, "No Phone", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show frame
    cv2.imshow("YOLO Camera Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
