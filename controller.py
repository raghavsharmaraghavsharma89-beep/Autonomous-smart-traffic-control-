"""Adaptive signal decision logic for the three-lane traffic prototype."""

from dataclasses import dataclass
from typing import List, Optional
import time


@dataclass
class SignalDecision:
    mode: str
    green_lane: Optional[int]  # 0, 1, 2; None means all-red / idle
    reason: str


class TrafficController:
    """Simple, explainable controller for an academic traffic prototype."""

    def __init__(
        self,
        high_density: int = 5,
        green_seconds: float = 12.0,
        stability_cycle_seconds: float = 8.0,
        min_green_seconds: float = 8.0,
        detection_grace_seconds: float = 4.0,
    ):
        self.high_density = high_density
        self.green_seconds = green_seconds
        self.stability_cycle_seconds = stability_cycle_seconds
        self.min_green_seconds = min_green_seconds
        self.detection_grace_seconds = detection_grace_seconds

        self._stability_lane = 0
        self._stability_started = time.monotonic()

        self._current_lane = None
        self._green_started = time.monotonic()

        self._last_occupied_time = time.monotonic()
        self._last_mode = None

    def decide(
        self,
        counts: List[int],
        ambulance_lanes: List[int],
    ) -> SignalDecision:

        # Exactly three lanes are required.
        if len(counts) != 3:
            raise ValueError("Exactly three lane counts are required.")

        now = time.monotonic()

        # ------------------------------------------
        # 1. AMBULANCE OVERRIDE - HIGHEST PRIORITY
        # ------------------------------------------
        valid_ambulances = [
            lane for lane in ambulance_lanes
            if lane in (0, 1, 2)
        ]

        if valid_ambulances:
            lane = valid_ambulances[0]

            self._current_lane = lane
            self._green_started = now
            self._last_occupied_time = now
            self._last_mode = "AMBULANCE OVERRIDE"

            return SignalDecision(
                "AMBULANCE OVERRIDE",
                lane,
                f"Emergency vehicle detected in Lane {lane + 1}; priority granted."
            )

        # ------------------------------------------
        # 2. IDENTIFY OCCUPIED LANES
        # ------------------------------------------
        occupied = [
            i for i, count in enumerate(counts)
            if count > 0
        ]

        # Remember the time when traffic was last detected.
        if occupied:
            self._last_occupied_time = now

        # ------------------------------------------
        # 3. HANDLE TEMPORARY MISSED DETECTIONS
        # ------------------------------------------
        if not occupied:

            if (
                self._current_lane is not None
                and now - self._last_occupied_time
                < self.detection_grace_seconds
            ):
                return SignalDecision(
                    "INNOVATION MODE",
                    self._current_lane,
                    "Temporarily holding green during a missed detection."
                )

            self._current_lane = None
            self._last_mode = "IDLE"

            return SignalDecision(
                "IDLE",
                None,
                "All lanes are empty; all signals remain red."
            )

        # ------------------------------------------
        # 4. STABILITY MODE - ALL LANES BUSY
        # ------------------------------------------
        if all(count >= self.high_density for count in counts):

            # Start a fresh cycle when entering Stability Mode.
            if self._last_mode != "STABILITY MODE":
                self._stability_lane = 0
                self._stability_started = now

            # Rotate signals after the configured cycle time.
            elif now - self._stability_started >= self.stability_cycle_seconds:
                self._stability_lane = (
                    self._stability_lane + 1
                ) % 3

                self._stability_started = now

            lane = self._stability_lane

            self._current_lane = lane
            self._green_started = now
            self._last_mode = "STABILITY MODE"

            return SignalDecision(
                "STABILITY MODE",
                lane,
                "All lanes are busy; rotating through a predictable signal cycle."
            )

        # ------------------------------------------
        # 5. INNOVATION MODE - UNEVEN / LOW TRAFFIC
        # ------------------------------------------

        # Select the occupied lane with the highest vehicle count.
        candidate = max(
            occupied,
            key=lambda i: (counts[i], -i)
        )

        # Keep the current green lane for at least the minimum duration,
        # provided that lane still has detected vehicles.
        if (
            self._current_lane in occupied
            and now - self._green_started < self.min_green_seconds
        ):
            candidate = self._current_lane

        # Change the green lane only when necessary.
        if candidate != self._current_lane:
            self._current_lane = candidate
            self._green_started = now

        self._last_mode = "INNOVATION MODE"

        return SignalDecision(
            "INNOVATION MODE",
            candidate,
            f"Adaptive priority given to the occupied lane with the highest count (Lane {candidate + 1})."
        )