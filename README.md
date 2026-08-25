# 🏫 AI-Powered Smart Campus Occupancy & Crowd Analytics

An AI-powered computer vision system that analyzes campus video footage to detect and track people, count entries and exits, calculate real-time occupancy, and identify crowd levels through an interactive Streamlit dashboard.

The system uses **YOLO11 for person detection**, **ByteTrack for multi-object tracking**, and **OpenCV for video processing and line-crossing analysis**.

---

## 🚀 Project Overview

Managing crowd density in college campuses, entrances, corridors, laboratories, libraries, and other shared spaces can be difficult when it depends entirely on manual monitoring.

This project provides an automated computer vision solution.

The system processes a video feed and:

- Detects people using YOLO11
- Assigns tracking IDs using ByteTrack
- Tracks people across video frames
- Uses a vertical counting line to determine movement direction
- Counts entries and exits
- Calculates current occupancy
- Calculates capacity utilization
- Classifies crowd conditions
- Displays analytics through a Streamlit dashboard
- Stores occupancy analytics in CSV format
- Generates analytics reports

---

# 🎯 Objectives

The main objectives of this project are:

1. Automate people counting using computer vision.
2. Track individual people across video frames.
3. Detect entry and exit movements.
4. Calculate occupancy automatically.
5. Monitor crowd levels based on capacity.
6. Provide a simple analytics dashboard.
7. Generate useful data for further analysis and reporting.

---

# 🧠 System Architecture

```text
                 Campus Video
                      │
                      ▼
                OpenCV Video
                  Processing
                      │
                      ▼
                 YOLO11n
             Person Detection
                      │
                      ▼
                 ByteTrack
              Object Tracking
                      │
                      ▼
             Person Tracking IDs
                      │
                      ▼
          Vertical Counting Line
                      │
              ┌───────┴───────┐
              ▼               ▼
           Entry             Exit
              │               │
              └───────┬───────┘
                      ▼
              Occupancy Calculation
                      │
                      ▼
              Crowd Classification
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
     CSV Analytics          Streamlit Dashboard
                                  │
                                  ▼
                           Visual Analytics