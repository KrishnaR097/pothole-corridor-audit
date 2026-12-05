import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geometry.geometry import compute_severity_score, estimate_gps_point, is_vehicle_hazard


def test_severity_score_range():
    score = compute_severity_score(8.0, 45.0, 40.0, True, 6.0)
    assert 5.0 <= score <= 100.0


def test_vehicle_hazard():
    assert is_vehicle_hazard([100, 200, 150, 240], [[90, 180, 170, 230]]) is True
    assert is_vehicle_hazard([100, 200, 150, 240], [[400, 180, 500, 230]]) is False


def test_gps_projection():
    lat, lon = estimate_gps_point(12.9716, 77.5946, 10.0, 0.5, step_fraction=0.1)
    assert lat > 12.9716
    assert lon > 77.5946
