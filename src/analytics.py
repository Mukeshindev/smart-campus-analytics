def get_crowd_status(occupancy, capacity):

    percentage = (occupancy / capacity) * 100

    if percentage < 50:
        status = "NORMAL"

    elif percentage < 75:
        status = "MEDIUM"

    elif percentage < 100:
        status = "HIGH"

    else:
        status = "CRITICAL"

    return status, percentage