"""YOLOv8 wrapper for vehicle and optional ambulance detection."""
from dataclasses import dataclass
from typing import Dict, List, Optional
from ultralytics import YOLO


@dataclass
class DetectionSummary:
    count: int
    ambulance_found: bool
    annotated_frame: object
    class_counts: Dict[str, int]


class VehicleDetector:
    # COCO class names used by the pretrained yolov8n.pt model.
    DEFAULT_VEHICLE_NAMES = {"car", "motorcycle", "bus", "truck"}

    def __init__(self, weights: str = "yolov8n.pt", device: Optional[str] = None,
                 confidence: float = 0.25, ambulance_class: str = "ambulance"):
        self.model = YOLO(weights)
        self.confidence = confidence
        self.ambulance_class = ambulance_class.lower()
        self.device = device or self._best_device()
        self.names = self.model.names
        self.id_to_name = {int(k): str(v).lower() for k, v in self.names.items()}
        self.vehicle_ids = {
            class_id for class_id, name in self.id_to_name.items()
            if name in self.DEFAULT_VEHICLE_NAMES
        }
        self.ambulance_ids = {
            class_id for class_id, name in self.id_to_name.items()
            if name == self.ambulance_class
        }

    @staticmethod
    def _best_device():
        try:
            import torch
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def process(self, frame) -> DetectionSummary:
        result = self.model.predict(
            source=frame, conf=self.confidence, device=self.device, verbose=False
        )[0]
        class_counts: Dict[str, int] = {}
        ambulance_found = False
        vehicle_count = 0

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                name = self.id_to_name.get(class_id, str(class_id))
                class_counts[name] = class_counts.get(name, 0) + 1
                if class_id in self.vehicle_ids:
                    vehicle_count += 1
                if class_id in self.ambulance_ids:
                    ambulance_found = True

        annotated = result.plot()
        return DetectionSummary(vehicle_count, ambulance_found, annotated, class_counts)
