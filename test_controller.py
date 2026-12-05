"""Functional tests for the adaptive signal decision logic."""
from controller import TrafficController

def check(label, counts, ambulances, expected_mode, expected_lane):
    controller = TrafficController(high_density=5)
    result = controller.decide(counts, ambulances)
    passed = result.mode == expected_mode and result.green_lane == expected_lane
    print(f"{'PASS' if passed else 'FAIL'} | {label}")
    print(f"       counts={counts}, ambulance_lanes={ambulances}")
    print(f"       result={result.mode}, green_lane={result.green_lane}, reason={result.reason}")
    return passed

if __name__ == "__main__":
    results = [
        check("All lanes busy -> Stability Mode", [7, 6, 8], [], "STABILITY MODE", 0),
        check("Only lane 1 occupied -> Innovation Mode", [3, 0, 0], [], "INNOVATION MODE", 0),
        check("Ambulance in lane 2 -> Override", [2, 1, 4], [1], "AMBULANCE OVERRIDE", 1),
        check("All lanes empty -> Idle", [0, 0, 0], [], "IDLE", None),
    ]
    print(f"\n{sum(results)}/{len(results)} controller scenarios passed.")
