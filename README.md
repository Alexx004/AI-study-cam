# Project Gojira: AI Study Cam

A study trucker app running on a Raspberry Pi. The system uses computer vision to monitor your focus while studying and connects your real-life behavior to the health of a virtual pet.

## Features

* Computer Vision: Uses YOLOv8 (NCNN model) to track if you are sitting at your desk and detects distractions like smartphones.
* Focus Tracking: If you leave the frame or use your phone during an active session, the system sounds an alarm and your pet loses HP.
* Progression System: Complete study blocks without interruptions to earn XP and level up your pet.
* Web Dashboard: A Flask-based local web interface to view the live camera feed, check stats, and control the system modes.
* Custom Themes: Switch between different UI themes (Classic, Genocide, Pacifist) directly from the dashboard.

## Tech Stack

* Backend: Python, Flask
* Vision: OpenCV, Ultralytics YOLOv8 (NCNN optimized)
* Frontend: HTML, CSS, Vanilla JavaScript

## How to Run

1. Clone the repository or move the project files to your Linux/Raspberry Pi environment.
2. Make sure the `static` folder contains your images (`study.png`, `dead.png`) and the `yolov8n_ncnn_model` directory is in the root folder.
3. Install the required Python packages (OpenCV, Flask, Ultralytics).
4. Start the main server:
   ```bash
   python3 live_ai.py
