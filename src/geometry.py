"""Calculs geometriques sur les keypoints (coordonnees en pixels, y vers le bas)."""
import numpy as np


def angle(a, b, c):
    """Angle en degres au point b, forme par les segments b->a et b->c (0 a 180)."""
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def angle_to_vertical(bottom, top):
    """Inclinaison (degres) du segment bottom->top par rapport a la verticale.
    0 = parfaitement vertical, 90 = horizontal. Sert a mesurer l'inclinaison du dos."""
    v = np.asarray(top, dtype=float) - np.asarray(bottom, dtype=float)
    up = np.array([0.0, -1.0])  # "haut" dans l'image
    cos = np.dot(v, up) / (np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
