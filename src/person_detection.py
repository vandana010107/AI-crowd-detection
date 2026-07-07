from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt")

video_path = "videos/crowd.mp4"

cap = cv2.VideoCapture(video_path)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

out = cv2.VideoWriter(
    "output/person_detection.mp4",
    fourcc,
    fps,
    (frame_width, frame_height)
)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)
    person_count = 0
    for box in results[0].boxes:
        if int(box.cls[0]) == 0:
            person_count += 1

    annotated_frame = results[0].plot()
    cv2.putText(
    annotated_frame,
    f"People Count: {person_count}",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)
    out.write(annotated_frame)
    cv2.imshow("Person Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()