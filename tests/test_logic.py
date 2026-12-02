"""Tests de la logique (sans camera ni modele) grace a des poses synthetiques.

Lancer : pytest -q
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from exercises import PushupAnalyzer, SquatAnalyzer  # noqa: E402
from geometry import angle, angle_to_vertical  # noqa: E402
from smoothing import OneEuro  # noqa: E402

FPS = 30


def squat_pose(knee_deg, lean_deg, side="l"):
    """Construit un squat de profil : genou a l'origine, tibia vertical vers le bas."""
    L = 100.0
    K = np.array([300.0, 300.0])
    A = K + np.array([0.0, L])
    th = math.radians(knee_deg)
    H = K + L * np.array([math.sin(th), math.cos(th)])
    ps = math.radians(lean_deg)
    S = H + 120 * np.array([math.sin(ps), -math.cos(ps)])
    kp = {}
    for s in ("l", "r"):
        for n, p in zip(["shoulder", "hip", "knee", "ankle", "elbow", "wrist"], [S, H, K, A, S, S]):
            kp[f"{s}_{n}"] = (p[0], p[1], 0.95)
    kp["nose"] = (S[0], S[1] - 30, 0.9)
    return kp


def pushup_pose(elbow_deg, body_deg):
    """Pompe de profil : epaule a l'origine, bras (epaule-coude-poignet), corps (epaule-hanche-cheville)."""
    S = np.array([100.0, 200.0])
    E = S + np.array([0.0, 60.0])
    th = math.radians(elbow_deg)
    # on construit le poignet pour obtenir exactement l'angle voulu au coude
    v = (S - E) / np.linalg.norm(S - E)
    c, s = math.cos(th), math.sin(th)
    W = E + 60 * np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
    H = S + np.array([150.0, 0.0])
    bd = math.radians(body_deg)
    u = (S - H) / np.linalg.norm(S - H)
    A = H + 150 * np.array([math.cos(bd) * u[0] - math.sin(bd) * u[1],
                            math.sin(bd) * u[0] + math.cos(bd) * u[1]])
    kp = {}
    for side in ("l", "r"):
        for n, p in zip(["shoulder", "elbow", "wrist", "hip", "ankle", "knee"], [S, E, W, H, A, A]):
            kp[f"{side}_{n}"] = (p[0], p[1], 0.95)
    kp["nose"] = (S[0], S[1], 0.9)
    return kp


def run_squats(n_reps, knee_min, lean, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    an = SquatAnalyzer()
    frames_per_rep = int(2.5 * FPS)
    n = 0
    for _ in range(int(FPS * 1.0)):            # 1 s debout
        an.update(squat_pose(172 + rng.normal(0, noise), lean), n / FPS)
        n += 1
    for _ in range(n_reps):
        for i in range(frames_per_rep):
            k = 172 - (172 - knee_min) * 0.5 * (1 - math.cos(2 * math.pi * i / frames_per_rep))
            an.update(squat_pose(k + rng.normal(0, noise), lean + rng.normal(0, noise)), n / FPS)
            n += 1
    for _ in range(FPS):
        an.update(squat_pose(172, lean), n / FPS)
        n += 1
    return an


def test_angle_basics():
    assert abs(angle((0, 1), (0, 0), (1, 0)) - 90) < 0.01
    assert abs(angle((-1, 0), (0, 0), (1, 0)) - 180) < 0.01
    assert abs(angle_to_vertical((0, 0), (0, -5)) - 0) < 0.01      # vertical vers le haut
    assert abs(angle_to_vertical((0, 0), (5, 0)) - 90) < 0.01      # horizontal


def test_synthetic_pose_angles():
    kp = squat_pose(100, 20)
    a = angle(kp["l_hip"][:2], kp["l_knee"][:2], kp["l_ankle"][:2])
    assert abs(a - 100) < 0.5
    assert abs(angle_to_vertical(kp["l_hip"][:2], kp["l_shoulder"][:2]) - 20) < 0.5


def test_one_euro_reduces_noise():
    rng = np.random.default_rng(1)
    f = OneEuro()
    raw = 100 + rng.normal(0, 3, 300)
    sm = np.array([f(v, i / FPS) for i, v in enumerate(raw)])
    assert sm[30:].std() < raw[30:].std() * 0.6


def test_good_squats_are_counted_and_scored_high():
    an = run_squats(5, knee_min=88, lean=25)
    assert len(an.reps) == 5
    assert all(r["score"] > 85 for r in an.reps)
    assert all(r["feedback"] == [] for r in an.reps)


def test_shallow_squats_are_flagged():
    an = run_squats(4, knee_min=125, lean=25)
    assert len(an.reps) == 4                       # une rep peu profonde est comptee...
    assert all("Descends plus bas" in r["feedback"] for r in an.reps)   # ...mais signalee


def test_leaning_back_is_flagged():
    an = run_squats(3, knee_min=88, lean=70)
    assert len(an.reps) == 3
    assert all("Dos trop penche" in r["feedback"] for r in an.reps)


def test_counting_is_robust_to_noise():
    an = run_squats(6, knee_min=90, lean=25, noise=2.0, seed=3)
    assert len(an.reps) == 6                       # le bruit ne cree pas de doubles comptages


def test_low_visibility_frames_are_ignored():
    an = SquatAnalyzer()
    kp = squat_pose(100, 20)
    kp["l_knee"] = (kp["l_knee"][0], kp["l_knee"][1], 0.1)
    kp["r_knee"] = (kp["r_knee"][0], kp["r_knee"][1], 0.1)
    res = an.update(kp, 0.0)
    assert res["valid"] is False and an.reps == []


def test_pushups_counted_and_alignment_flagged():
    def run(body_deg, n=4):
        an = PushupAnalyzer()
        t = 0.0
        frames = int(2.0 * FPS)
        for _ in range(FPS):
            an.update(pushup_pose(170, body_deg), t)
            t += 1 / FPS
        for _ in range(n):
            for i in range(frames):
                e = 170 - 85 * 0.5 * (1 - math.cos(2 * math.pi * i / frames))
                an.update(pushup_pose(e, body_deg), t)
                t += 1 / FPS
        for _ in range(FPS):
            an.update(pushup_pose(170, body_deg), t)
            t += 1 / FPS
        return an

    good = run(178)
    assert len(good.reps) == 4 and all(r["score"] > 85 for r in good.reps)
    sag = run(145)
    assert len(sag.reps) == 4 and all("Aligne le bassin" in r["feedback"] for r in sag.reps)
