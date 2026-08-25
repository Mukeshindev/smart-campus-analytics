from ultralytics import YOLO
import cv2
import torch

from src.analytics import get_crowd_status
from src.counting import get_side, check_crossing


device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

model = YOLO("yolo11n.pt")

video_path = "data/videos/campus.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

line_x = frame_width // 2
buffer = 30

previous_sides = {}
last_counted_frame = {}

COUNT_COOLDOWN = 30

entries = 0
exits = 0

capacity = 50

frame_number = 0

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30

LOG_INTERVAL = int(fps * 5)
last_logged_frame = 0


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    results = model.track(
        frame,
        device=device,
        conf=0.5,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        verbose=False
    )

    result = results[0]

    annotated_frame = result.plot()

    cv2.line(
        annotated_frame,
        (line_x, 0),
        (line_x, frame_height),
        (0, 255, 255),
        3
    )

    boxes = result.boxes

    if boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()

        for track_id, box in zip(track_ids, coordinates):

            x1, y1, x2, y2 = box

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            current_side = get_side(
                center_x,
                line_x,
                buffer
            )

            previous_side = previous_sides.get(track_id)

            if (
                previous_side is not None
                and current_side != "center"
            ):

                crossing = check_crossing(
                    previous_side,
                    current_side
                )

                last_frame = last_counted_frame.get(
                    track_id,
                    -COUNT_COOLDOWN
                )

                if frame_number - last_frame >= COUNT_COOLDOWN:

                    if crossing == "entry":

                        entries += 1
                        last_counted_frame[track_id] = frame_number

                        print(f"Person {track_id} ENTERED")

                    elif crossing == "exit":

                        exits += 1
                        last_counted_frame[track_id] = frame_number

                        print(f"Person {track_id} EXITED")

            if current_side != "center":
                previous_sides[track_id] = current_side

            cv2.circle(
                annotated_frame,
                (center_x, center_y),
                5,
                (255, 0, 0),
                -1
            )

    occupancy = max(0, entries - exits)

    status, percentage = get_crowd_status(
        occupancy,
        capacity
    )

    if frame_number - last_logged_frame >= LOG_INTERVAL:

        print(
            f"[LOG] Occupancy: {occupancy} | "
            f"Entries: {entries} | "
            f"Exits: {exits} | "
            f"Status: {status}"
        )

        last_logged_frame = frame_number

    cv2.putText(
        annotated_frame,
        f"Entries: {entries}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Exits: {exits}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Occupancy: {occupancy}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Status: {status}",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Capacity: {percentage:.1f}%",
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    display_width = 1000

    height, width = annotated_frame.shape[:2]

    scale = display_width / width

    display_height = int(height * scale)

    display_frame = cv2.resize(
        annotated_frame,
        (display_width, display_height)
    )

    cv2.imshow(
        "Smart Campus Occupancy Analytics",
        display_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()

print("\nFinal Results")
print("----------------------")
print("Total Entries:", entries)
print("Total Exits:", exits)
print("Final Occupancy:", occupancy)
print("Crowd Status:", status)
print(f"Capacity Usage: {percentage:.1f}%")