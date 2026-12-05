# Autonomous Smart Traffic Control System

**MDC-AI-501 | Python + OpenCV + YOLOv8**

A presentable prototype for a three-lane / three-approach intersection. It analyses three video inputs, estimates vehicle density, chooses a signal mode, and displays lane counts and signal states.

## What is included

- YOLOv8 inference on three lane video feeds (or three webcams).
- Lane-wise counts for cars, motorcycles, buses and trucks.
- Optional custom ambulance class when you provide a fine-tuned model.
- Stability Mode when every lane is busy.
- Innovation Mode when one or more lanes are empty / sparse.
- Ambulance Override with priority for the lane where an ambulance is detected.
- OpenCV dashboard and console output.
- A controller-only test script that demonstrates all four report scenarios.

## Important scope note

This is an academic prototype. The default COCO-pretrained YOLOv8 model does **not** have a dedicated ambulance class. To demonstrate ambulance recognition, train or provide a custom YOLO model containing an `ambulance` class, then pass that weights file with `--weights`. The controller and ambulance-priority logic are implemented, but the accuracy of ambulance recognition depends on that custom model.

The project report describes recorded / simulated camera feeds and a serial LED interface. This package includes the software decision and visualisation prototype. It does not claim to be connected to real road signals or certified for public-road deployment. Do not connect it to live traffic infrastructure.

## 1. Install on Mac M2

Open Terminal and move into this folder:

```bash
cd Autonomous_Smart_Traffic_Control_Project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

First run downloads the YOLOv8n model weights automatically if `yolov8n.pt` is not present.

## 2. Run with three video files

Place your traffic clips in the project folder, for example:

- `lane1.mp4`
- `lane2.mp4`
- `lane3.mp4`

Then run:

```bash
python main.py --sources lane1.mp4 lane2.mp4 lane3.mp4
```

You can use webcam IDs too:

```bash
python main.py --sources 0 1 2
```

Or mix file paths and camera IDs. Use `--help` to see options.

### Run on Apple Silicon

The program automatically uses Apple MPS when PyTorch reports it is available; otherwise it uses CPU. If you face installation or compatibility issues, run with `--device cpu`.

## 3. Run with custom ambulance model

Your custom model must have a class named exactly `ambulance` (case-insensitive). For example:

```bash
python main.py --sources lane1.mp4 lane2.mp4 lane3.mp4 --weights best.pt --ambulance-class ambulance
```

If your model uses a different class name, pass that name with `--ambulance-class`.

## 4. Controller demonstration (no videos/model required)

This tests the decision logic only. It is useful for a quick viva demonstration:

```bash
python test_controller.py
```

It prints the expected mode and signal for:
1. All lanes busy → Stability Mode.
2. Only lane 1 occupied → Innovation Mode.
3. Ambulance in lane 2 → Ambulance Override.
4. All lanes empty → All-red safe idle state.

## 5. Controls

- Press `q` in the dashboard window to quit.
- The dashboard shows a frame for each lane, count, mode and current signal.
- Signal state is a software visualisation, not a physical traffic-light controller.

## 6. How the controller works

1. Read a frame from each lane source.
2. Run YOLO detection on each frame.
3. Count vehicle detections in the configured vehicle classes.
4. If an ambulance is detected, grant priority to that lane.
5. Otherwise, if all lanes are above the high-density threshold, use Stability Mode.
6. Otherwise, serve the occupied lane with the highest count using Innovation Mode.
7. If all lanes are empty, show all-red / idle until traffic is detected.

A minimum green hold is used to avoid rapid flickering between lanes. The ambulance override takes priority over this normal hold.

## 7. Project parameters

Edit the command-line options or `TrafficController` defaults in `controller.py`:

- `high_density`: vehicle count at which a lane is considered busy.
- `green_seconds`: normal green duration in Innovation Mode.
- `stability_cycle_seconds`: duration of each lane phase in Stability Mode.
- `min_green_seconds`: minimum time before switching a normal green lane.

These are demonstration parameters, not field-calibrated traffic engineering values.

## 8. Training a custom ambulance detector

1. Collect varied ambulance images from permitted datasets / your own footage.
2. Label bounding boxes in Roboflow or another YOLO-compatible labelling tool.
3. Export in YOLO format and create a `data.yaml` with an `ambulance` class (plus vehicle classes if desired).
4. Fine-tune a pretrained model, for example:

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="data.yaml", epochs=100, imgsz=640, batch=16)
```

5. Validate on a separate labelled test set and report precision, recall, mAP50 and mAP50-95. Do not call FPS an accuracy score.

## 9. Suggested presentation flow

1. Explain the fixed-timer traffic problem.
2. Show the system architecture: camera feeds → YOLOv8 → lane counts → controller → signal output.
3. Run the controller test cases.
4. Run the video demo if suitable clips are available.
5. Explain the three modes and the ambulance-class limitation.
6. Discuss future work: labelled ambulance dataset, measured accuracy, waiting-time evaluation, hardware integration and safe field trials.

## Academic honesty

The report's four passing test scenarios are functional tests, not proof of 100% detection accuracy. The report does not provide measured precision, recall or mAP for the project's own test set. Present any future measurements as planned work until you actually run and record them.
