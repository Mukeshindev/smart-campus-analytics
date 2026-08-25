import os
import sys

import cv2
import torch
import pandas as pd
import streamlit as st

from ultralytics import YOLO


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

sys.path.insert(0, PROJECT_ROOT)

from src.counting import get_side, check_crossing
from src.analytics import get_crowd_status


st.set_page_config(
    page_title="Smart Campus Analytics",
    page_icon="🏫",
    layout="wide"
)


st.title("🏫 Smart Campus Occupancy & Crowd Analytics")

st.caption("YOLO11 + ByteTrack + OpenCV + Streamlit")


capacity = st.sidebar.number_input(
    "Maximum Capacity",
    min_value=1,
    max_value=1000,
    value=50
)

confidence = st.sidebar.slider(
    "YOLO Confidence",
    0.1,
    1.0,
    0.5,
    0.05
)

frame_skip = st.sidebar.slider(
    "Frame Skip",
    1,
    5,
    3
)

image_size = st.sidebar.selectbox(
    "YOLO Image Size",
    [320, 416, 512, 640],
    index=1
)

device = "cuda" if torch.cuda.is_available() else "cpu"

st.sidebar.write(f"Device: {device}")

if device == "cuda":
    st.sidebar.success(
        torch.cuda.get_device_name(0)
    )


video_path = os.path.join(
    PROJECT_ROOT,
    "data",
    "videos",
    "campus.mp4"
)

log_file = os.path.join(
    PROJECT_ROOT,
    "data",
    "occupancy_log.csv"
)

model_path = os.path.join(
    PROJECT_ROOT,
    "yolo11n.pt"
)


start = st.button(
    "▶️ Start Analytics",
    width="stretch"
)


video_placeholder = st.empty()

st.markdown("---")

col1, col2, col3, col4 = st.columns(4)

occupancy_box = col1.empty()
entries_box = col2.empty()
exits_box = col3.empty()
status_box = col4.empty()


if start:

    if not os.path.exists(video_path):
        st.error("Video file not found.")
        st.stop()

    model = YOLO(model_path)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        st.error("Could not open video.")
        st.stop()

    frame_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    frame_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    line_x = frame_width // 2

    buffer = 30

    previous_sides = {}

    last_counted_frame = {}

    COUNT_COOLDOWN = 30

    entries = 0
    exits = 0

    frame_number = 0

    history = []


    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        if frame_number % frame_skip != 0:
            continue


        results = model.track(
            frame,
            device=device,
            conf=confidence,
            imgsz=image_size,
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

            track_ids = (
                boxes.id
                .int()
                .cpu()
                .tolist()
            )

            coordinates = (
                boxes.xyxy
                .cpu()
                .tolist()
            )


            for track_id, box in zip(
                track_ids,
                coordinates
            ):

                x1, y1, x2, y2 = box

                center_x = int(
                    (x1 + x2) / 2
                )

                center_y = int(
                    (y1 + y2) / 2
                )


                current_side = get_side(
                    center_x,
                    line_x,
                    buffer
                )

                previous_side = previous_sides.get(
                    track_id
                )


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

                    if (
                        frame_number - last_frame
                        >= COUNT_COOLDOWN
                    ):

                        if crossing == "entry":

                            entries += 1

                            last_counted_frame[
                                track_id
                            ] = frame_number


                        elif crossing == "exit":

                            exits += 1

                            last_counted_frame[
                                track_id
                            ] = frame_number


                if current_side != "center":

                    previous_sides[
                        track_id
                    ] = current_side


                cv2.circle(
                    annotated_frame,
                    (center_x, center_y),
                    5,
                    (255, 0, 0),
                    -1
                )


        occupancy = max(
            0,
            entries - exits
        )


        status, percentage = get_crowd_status(
            occupancy,
            capacity
        )


        current_time = frame_number / fps


        history.append({

            "time_seconds": current_time,

            "entries": entries,

            "exits": exits,

            "occupancy": occupancy,

            "capacity_percentage": percentage

        })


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


        frame_rgb = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_BGR2RGB
        )


        video_placeholder.image(
            frame_rgb,
            channels="RGB",
            width="stretch"
        )


        occupancy_box.metric(
            "👥 Occupancy",
            occupancy
        )

        entries_box.metric(
            "➡️ Entries",
            entries
        )

        exits_box.metric(
            "⬅️ Exits",
            exits
        )

        status_box.metric(
            "🚦 Status",
            status
        )


    cap.release()


    if history:

        df = pd.DataFrame(history)

        df.to_csv(
            log_file,
            index=False
        )

        st.session_state["analytics"] = df

        st.session_state["entries"] = entries

        st.session_state["exits"] = exits

        st.session_state["occupancy"] = occupancy

        st.session_state["status"] = status

        st.session_state["percentage"] = percentage


    st.success(
        "✅ Video processing completed."
    )


st.markdown("---")

st.header("📊 Analytics")


if os.path.exists(log_file):

    history = pd.read_csv(log_file)

    if not history.empty:

        peak_occupancy = int(
            history["occupancy"].max()
        )

        average_occupancy = (
            history["occupancy"].mean()
        )

        total_entries = int(
            history["entries"].max()
        )

        total_exits = int(
            history["exits"].max()
        )


        col1, col2, col3, col4 = st.columns(4)


        col1.metric(
            "🔥 Peak Occupancy",
            peak_occupancy
        )

        col2.metric(
            "📊 Average Occupancy",
            f"{average_occupancy:.1f}"
        )

        col3.metric(
            "➡️ Total Entries",
            total_entries
        )

        col4.metric(
            "⬅️ Total Exits",
            total_exits
        )


        st.subheader(
            "📈 Occupancy Over Time"
        )

        occupancy_chart = history[
            [
                "time_seconds",
                "occupancy"
            ]
        ].set_index(
            "time_seconds"
        )

        st.line_chart(
            occupancy_chart,
            width="stretch"
        )


        st.subheader(
            "📊 Capacity Usage"
        )

        capacity_chart = history[
            [
                "time_seconds",
                "capacity_percentage"
            ]
        ].set_index(
            "time_seconds"
        )

        st.line_chart(
            capacity_chart,
            width="stretch"
        )


        st.subheader(
            "🚶 Entries vs Exits"
        )

        entry_exit_chart = history[
            [
                "time_seconds",
                "entries",
                "exits"
            ]
        ].set_index(
            "time_seconds"
        )

        st.line_chart(
            entry_exit_chart,
            width="stretch"
        )


        st.subheader(
            "📥 Export Analytics"
        )

        csv_data = history.to_csv(
            index=False
        )

        st.download_button(
            "⬇️ Download Analytics CSV",
            data=csv_data,
            file_name="smart_campus_analytics.csv",
            mime="text/csv",
            width="stretch"
        )


        with st.expander(
            "View Raw Data"
        ):

            st.dataframe(
                history,
                width="stretch"
            )

    else:

        st.info(
            "No analytics data available."
        )

else:

    st.info(
        "Run Start Analytics first."
    )