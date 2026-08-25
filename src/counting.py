def get_side(center_x, line_x, margin=40):

    if center_x < line_x - margin:
        return "left"

    elif center_x > line_x + margin:
        return "right"

    else:
        return "center"


def check_crossing(previous_side, current_side):

    if previous_side == "left" and current_side == "right":
        return "entry"

    elif previous_side == "right" and current_side == "left":
        return "exit"

    return None