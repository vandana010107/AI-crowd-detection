from ultralytics import YOLO
import cv2
import supervision as sv
from src.features.density import calculate_density
from src.features.speed import calculate_average_speed
from src.features.direction import calculate_direction_chaos
from src.fuzzy.fuzzy_engine import calculate_adcri
from src.recommendation.recommendation import classify_risk, get_recommendation
from src.visualization.heatmap import generate_heatmap
from src.features.occupancy import calculate_occupancy
from src.utils.logger import initialize_csv, save_data
from src.prediction.lstm_predict import predict_risk
import json

model = YOLO("yolo11n.pt")
tracker = sv.ByteTrack()
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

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
initialize_csv()
while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)
    detections = sv.Detections.from_ultralytics(results[0])
    tracked_detections = tracker.update_with_detections(detections)
    density = calculate_density(tracked_detections)
    average_speed = calculate_average_speed(tracked_detections)
    direction_chaos = calculate_direction_chaos(tracked_detections)
    occupancy = calculate_occupancy(
    tracked_detections,
    frame_width,
    frame_height
)
    adcri = calculate_adcri(
    density,
    average_speed,
    direction_chaos,
    occupancy
)
    risk_level, risk_color = classify_risk(adcri)
    recommendation = get_recommendation(risk_level)
    person_count = 0
    for box in results[0].boxes:
        if int(box.cls[0]) == 0:
            person_count += 1

    features = [
    person_count,
    density,
    average_speed,
    direction_chaos,
    occupancy,
    adcri
]

    predicted_adcri = predict_risk(features)

    future_risk = "Calculating..."

    if predicted_adcri is not None:
        future_risk, _ = classify_risk(predicted_adcri)
    
  
    labels = [
    f"ID {tracker_id}"
    for tracker_id in tracked_detections.tracker_id
]
    #print(tracked_detections.tracker_id)
    

    annotated_frame = generate_heatmap(
    frame,
    tracked_detections
)

    annotated_frame = box_annotator.annotate(
    scene=annotated_frame,
    detections=tracked_detections
)
    annotated_frame = label_annotator.annotate(
    scene=annotated_frame,
    detections=tracked_detections,
    labels=labels
    
)
    
    cv2.putText(
    annotated_frame,
    f"People Count: {person_count}",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)
    cv2.putText(
    annotated_frame,
    f"Density: {density}",
    (20, 80),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (255, 0, 0),
    2
)
    cv2.putText(
    annotated_frame,
    f"Avg Speed: {average_speed:.2f}",
    (20, 120),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 0, 255),
    2
)
    cv2.putText(
    annotated_frame,
    f"Direction Chaos: {direction_chaos:.2f}",
    (20,160),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (255,255,0),
    2
)
    cv2.putText(
    annotated_frame,
    f"ADCRI: {adcri:.2f}",
    (20, 200),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 165, 255),
    2
)
    cv2.putText(
    annotated_frame,
    f"Risk: {risk_level}",
    (20,240),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    risk_color,
    2
)
    cv2.putText(
    annotated_frame,
    recommendation,
    (20, 280),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    risk_color,
    2
)
    cv2.putText(
    annotated_frame,
    f"Occupancy: {occupancy:.2f} %",
    (20, 320),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (255, 0, 255),
    2
)
    if predicted_adcri is not None:
        cv2.putText(
            annotated_frame,
            f"Predicted ADCRI: {predicted_adcri:.2f}",
            (20, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Future Risk: {future_risk}",
            (20, 400),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
)
    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000

    save_data(
    round(timestamp, 2),
    person_count,
    round(density, 2),
    round(average_speed, 2),
    round(direction_chaos, 2),
    round(occupancy, 2),
    round(adcri, 2),
    risk_level
)
    dashboard_data = {
        "people_count": person_count,
        "density": round(density, 2),
        "adcri": round(adcri, 2),
        "future_risk": future_risk,
        "recommendation": recommendation
    }

    with open("output/live_data.json", "w") as f:
        json.dump(dashboard_data, f)

    # Save processed video
    out.write(annotated_frame)

    # Save latest frame for dashboard
    success = cv2.imwrite("output/live_frame.jpg", annotated_frame)
    print("Image Saved:", success)

    # Show OpenCV window
    cv2.imshow("Person Detection", annotated_frame)

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()