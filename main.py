"""Run the three-feed Autonomous Smart Traffic Control prototype."""

import argparse
import time
import numpy as np
import cv2

from controller import TrafficController
from detector import VehicleDetector


def parse_source(value):
    # Numeric values are treated as camera indices.
    return int(value) if value.isdigit() else value


def open_sources(values):
    captures = []

    for value in values:
        source = parse_source(value)
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            for opened in captures:
                opened.release()

            raise RuntimeError(
                f"Could not open video/camera source: {value}"
            )

        captures.append(cap)

    return captures


def draw_panel(frame, lane_index, count, signal, mode, fps):
    h, w = frame.shape[:2]

    # Information panel at the top of each video.
    cv2.rectangle(
        frame,
        (8, 8),
        (min(w - 8, 390), 116),
        (20, 20, 20),
        -1
    )

    lines = [
        (f"LANE {lane_index + 1} | VEHICLES: {count}",
         (255, 255, 255)),

        (f"SIGNAL: {signal}",
         (0, 255, 0) if signal == "GREEN" else (0, 0, 255)),

        (f"MODE: {mode}",
         (255, 220, 100)),

        (f"FPS: {fps:.1f}",
         (220, 220, 220)),
    ]

    for i, (text, color) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (18, 32 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA
        )

    return frame


def main():

    parser = argparse.ArgumentParser(
        description="Three-lane YOLOv8 adaptive traffic control demo"
    )

    parser.add_argument(
        "--sources",
        nargs=3,
        required=True,
        help="Three video paths or camera IDs"
    )

    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="YOLO weights (.pt)"
    )

    parser.add_argument(
        "--device",
        default=None,
        help="cpu, mps, or supported CUDA device"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--high-density",
        type=int,
        default=5
    )

    parser.add_argument(
        "--ambulance-class",
        default="ambulance"
    )

    parser.add_argument(
        "--resize-width",
        type=int,
        default=640
    )

    args = parser.parse_args()

    # Load YOLO model.
    print("Loading YOLO model...")

    detector = VehicleDetector(
        args.weights,
        args.device,
        args.confidence,
        args.ambulance_class
    )

    print(f"Device: {detector.device}")

    if not detector.ambulance_ids:
        print(
            "NOTE: This model has no class named 'ambulance'. "
            "Ambulance override requires custom trained weights."
        )

    # Initialize traffic controller.
    controller = TrafficController(
        high_density=args.high_density
    )

    captures = open_sources(args.sources)

    last_time = time.time()

    # Create a larger dashboard window.
    window_name = "Autonomous Smart Traffic Control System"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1500, 550)

    try:

        while True:

            frames = []
            counts = []
            ambulance_lanes = []

            # Read and process all three lane videos.
            for lane, cap in enumerate(captures):

                ok, frame = cap.read()

                if not ok:
                    # Restart local video when it reaches the end.
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()

                if not ok:
                    frame = np.zeros(
                        (360, 640, 3),
                        dtype=np.uint8
                    )

                    cv2.putText(
                        frame,
                        f"Lane {lane + 1}: no frame",
                        (40, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 255, 255),
                        2
                    )

                    frames.append(frame)
                    counts.append(0)
                    continue

                # Resize frame before detection.
                if frame.shape[1] > args.resize_width:

                    ratio = args.resize_width / frame.shape[1]

                    frame = cv2.resize(
                        frame,
                        (
                            args.resize_width,
                            int(frame.shape[0] * ratio)
                        )
                    )

                # YOLO vehicle detection.
                summary = detector.process(frame)

                frames.append(summary.annotated_frame)
                counts.append(summary.count)

                if summary.ambulance_found:
                    ambulance_lanes.append(lane)

            # Make traffic signal decision.
            decision = controller.decide(
                counts,
                ambulance_lanes
            )

            # Calculate FPS.
            now = time.time()

            fps = 1.0 / max(now - last_time, 1e-6)

            last_time = now

            # Draw information on each lane.
            panels = []

            for lane, frame in enumerate(frames):

                state = (
                    "GREEN"
                    if decision.green_lane == lane
                    else "RED"
                )

                panel = draw_panel(
                    frame,
                    lane,
                    counts[lane],
                    state,
                    decision.mode,
                    fps
                )

                panels.append(panel)

            # ---------------------------------
            # LARGER DASHBOARD DISPLAY
            # ---------------------------------

            panel_width = 480
            panel_height = 360

            resized = [
                cv2.resize(
                    frame,
                    (panel_width, panel_height)
                )
                for frame in panels
            ]

            # Arrange all three lanes side by side.
            dashboard = cv2.hconcat(resized)

            # Show dashboard.
            cv2.imshow(window_name, dashboard)

            # Print traffic information in terminal.
            lane_text = (
                f"Lane counts: {counts} | "
                f"Mode: {decision.mode} | Green: "
            )

            if decision.green_lane is not None:
                lane_text += f"Lane {decision.green_lane + 1}"
            else:
                lane_text += "None"

            print(
                lane_text + " | " + decision.reason
            )

            # Press Q to exit.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        # Release all video sources.
        for cap in captures:
            cap.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()