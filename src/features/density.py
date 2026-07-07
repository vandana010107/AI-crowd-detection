def calculate_density(tracked_detections):
    """
    Returns the number of tracked people.
    """

    if tracked_detections.tracker_id is None:
        return 0

    return len(tracked_detections.tracker_id)