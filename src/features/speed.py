import math

# Stores previous positions of tracked persons
previous_positions = {}

def calculate_average_speed(tracked_detections):
    """
    Calculate the average pixel speed of all tracked people.
    """

    speeds = []

    if tracked_detections.tracker_id is None:
        return 0

    for tracker_id, box in zip(tracked_detections.tracker_id, tracked_detections.xyxy):

        x1, y1, x2, y2 = box

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        current_position = (center_x, center_y)

        if tracker_id in previous_positions:

            prev_x, prev_y = previous_positions[tracker_id]

            distance = math.sqrt(
                (center_x - prev_x) ** 2 +
                (center_y - prev_y) ** 2
            )

            speeds.append(distance)

        previous_positions[tracker_id] = current_position

    if len(speeds) == 0:
        return 0

    return sum(speeds) / len(speeds)