"""Test de bout en bout : video factice + faux moteur de pose (sans camera ni modele)."""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import process_video  # noqa: E402
from test_logic import squat_pose  # noqa: E402

FPS, N_REPS, PER_REP = 30, 4, 75


class FakeBackend:
    name = "fake"

    def __init__(self, knee_min=90, lean=25):
        self.i, self.knee_min, self.lean = 0, knee_min, lean

    def infer(self, frame):
        i = self.i
        self.i += 1
        if i < FPS or i >= FPS + N_REPS * PER_REP:
            k = 172
        else:
            j = (i - FPS) % PER_REP
            k = 172 - (172 - self.knee_min) * 0.5 * (1 - math.cos(2 * math.pi * j / PER_REP))
        return squat_pose(k, self.lean)


def make_dummy_video(path, n_frames):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    for _ in range(n_frames):
        w.write(np.full((480, 640, 3), 40, np.uint8))
    w.release()


def test_end_to_end(tmp_path):
    src, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    make_dummy_video(src, FPS + N_REPS * PER_REP + FPS)
    s = process_video(src, "squat", FakeBackend(), out_path=out)
    assert s["reps"] == N_REPS
    assert s["mean_score"] > 85
    assert out.exists() and out.stat().st_size > 0
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == s["frames"]


def test_trace_and_plot(tmp_path):
    from exercises import SQUAT
    from plot_angles import plot_trace
    src = tmp_path / "in.mp4"
    make_dummy_video(src, FPS + N_REPS * PER_REP + FPS)
    trace = []
    s = process_video(src, "squat", FakeBackend(), trace=trace)
    assert len(trace) > 0 and "knee" in trace[0]
    png = tmp_path / "curve.png"
    plot_trace(trace, SQUAT, s["rep_details"], png)
    assert png.exists()
