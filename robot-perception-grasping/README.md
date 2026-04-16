# robot-perception-grasping

Real-time object detection and grasp planning pipeline using YOLO-style detections and aligned depth images.

## Architecture
```text
RGB Frame --> Detector --> 2D Boxes -----> Depth Alignment --> 3D Pose Estimation --> Grasp Planner --> Ranked Grasps
                   ^                                                                      |
                   +---------------------------- Benchmarking / Logging ------------------+
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python pipeline.py --rgb sample/rgb.png --depth sample/depth.npy
```

## Demo Results
Typical demo runs process 20-35 FPS on GPU and 4-8 FPS on CPU depending on image resolution and model size.
