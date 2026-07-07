import cv2
import numpy as np

heatmap = None

def generate_heatmap(frame, tracked_detections):

    global heatmap

    if heatmap is None:
        heatmap = np.zeros(frame.shape[:2], dtype=np.float32)

    heatmap *= 0.95

    if tracked_detections.tracker_id is not None:

        for box in tracked_detections.xyxy:

            x1, y1, x2, y2 = map(int, box)

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            cv2.circle(
                heatmap,
                (center_x, center_y),
                35,
                5,
                -1
            )

    normalized = cv2.normalize(
        heatmap,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    colored = cv2.applyColorMap(
        normalized.astype(np.uint8),
        cv2.COLORMAP_JET
    )

    output = cv2.addWeighted(
        frame,
        0.7,
        colored,
        0.3,
        0
    )

    return output