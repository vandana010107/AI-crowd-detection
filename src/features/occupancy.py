def calculate_occupancy(tracked_detections, frame_width, frame_height):

    total_person_area = 0

    if tracked_detections.tracker_id is None:
        return 0

    for box in tracked_detections.xyxy:

        x1, y1, x2, y2 = box

        width = x2 - x1
        height = y2 - y1

        total_person_area += width * height

    frame_area = frame_width * frame_height

    occupancy = (total_person_area / frame_area) * 100

    return occupancy