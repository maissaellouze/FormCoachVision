"""Dessin sur l'image : squelette du cote analyse + panneau (repetitions, score, conseils).

Attention : les polices d'OpenCV (cv2.putText) ne gerent pas les accents.
Les messages affiches a l'ecran sont donc ecrits sans accents.
"""
import cv2

from exercises import SQUAT

CHAIN = {
    "squat": ["shoulder", "hip", "knee", "ankle"],
    "pushup": ["shoulder", "elbow", "wrist", "shoulder", "hip", "ankle"],
}


def score_color(score):
    """Couleur BGR : vert >= 80, orange >= 60, rouge sinon."""
    if score >= 80:
        return (60, 200, 60)
    if score >= 60:
        return (0, 165, 255)
    return (50, 50, 230)


def draw_overlay(frame, kps, result, exercise, fps_text=""):
    h, w = frame.shape[:2]
    col = score_color(result["live_score"])
    if kps is not None and result["side"] is not None:
        pts = [(int(kps[f"{result['side']}_{j}"][0]), int(kps[f"{result['side']}_{j}"][1]))
               for j in CHAIN[exercise]]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(frame, a, b, col, 3, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(frame, pt, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 6, col, 2, cv2.LINE_AA)

    # panneau semi-transparent
    panel_w, panel_h = min(330, w - 20), 150
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, f"REPS : {result['reps']}", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (255, 255, 255), 2, cv2.LINE_AA)
    state = "DESCENTE" if result["in_rep"] else "HAUT"
    cv2.putText(frame, state, (200, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

    # barre du score de posture en direct
    cv2.putText(frame, "Posture", (24, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (110, 70), (310, 88), (80, 80, 80), -1)
    cv2.rectangle(frame, (110, 70), (110 + int(2 * result["live_score"]), 88), col, -1)

    last = result["last_rep"]
    if last:
        cv2.putText(frame, f"Derniere rep : {last['score']:.0f}/100", (24, 114),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, score_color(last["score"]), 2, cv2.LINE_AA)
    msgs = result["live_feedback"] or (last["feedback"] if last else [])
    cv2.putText(frame, msgs[0] if msgs else ("OK" if last else ""), (24, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2, cv2.LINE_AA)
    if not result["valid"]:
        cv2.putText(frame, "Personne / articulation non visible", (24, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 230), 2, cv2.LINE_AA)
    if fps_text:
        cv2.putText(frame, fps_text, (w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return frame
