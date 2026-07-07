import math

previous_positions = {}

def calculate_direction_chaos(tracked_detections):

    directions = []

    if tracked_detections.tracker_id is None:
        return 0

    for tracker_id, box in zip(
            tracked_detections.tracker_id,
            tracked_detections.xyxy):

        x1, y1, x2, y2 = box

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        if tracker_id in previous_positions:

            prev_x, prev_y = previous_positions[tracker_id]

            dx = center_x - prev_x
            dy = center_y - prev_y

            angle = math.atan2(dy, dx)

            directions.append(angle)

        previous_positions[tracker_id] = (center_x, center_y)

    if len(directions) <= 1:
        return 0

    mean_angle = sum(directions) / len(directions)

    chaos = sum(abs(a - mean_angle) for a in directions)

    return chaos / len(directions)