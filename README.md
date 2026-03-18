# AI Retail Theft Detection System

This project is a real-time AI-based retail theft detection system built using YOLOv8 and OpenCV. It detects people and objects through a webcam and identifies suspicious behavior such as object disappearance.

## Features
- Real-time webcam monitoring
- Object detection (person, bottle, phone, bag)
- Behavior analysis using temporal logic
- Detection of object disappearance
- Alert system with sound and visual warning
- Reduced false positives using frame stability and cooldown mechanism

## Model Details
- Model: YOLOv8 (pretrained on COCO dataset)
- Framework: Ultralytics YOLO
- Input: Live webcam feed
- Output: Bounding boxes and alert messages

## Tech Stack
- Python
- OpenCV
- Ultralytics YOLOv8
- NumPy
- Playsound

## How to Run
1. Install required libraries using requirements.txt
2. Place alert.mp3 file in project directory
3. Run theft_detection.py
4. Press 'q' to exit

## How it Works
1. Detects persons and objects in each frame
2. Stores objects only after stable detection across multiple frames
3. Tracks disappearance of objects while a person is present
4. Triggers alert if suspicious behavior is detected

## Output
- Displays bounding boxes for detected objects
- Shows "POSSIBLE THEFT ALERT" on screen
- Plays alert sound

## Future Improvements
- Add object tracking (DeepSORT)
- Train custom dataset for better accuracy
- Multi-camera support
- Deploy on edge devices

## Author
Your Name