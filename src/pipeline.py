"""Boucle principale : video/webcam -> keypoints -> angles -> repetitions -> image annotee."""
import time

import cv2
import numpy as np

from exercises import make_analyzer
from viz import draw_overlay


def process_video(source, exercise, backend, out_path=None, display=False, flip=False,
                  max_frames=None, verbose=False, trace=None):
    """Traite une video (chemin) ou une webcam (indice 0, 1...). Retourne un resume (dict).
    trace : liste optionnelle remplie avec les angles lisses de chaque image (pour tracer des courbes)."""
    is_cam = str(source).isdigit()
    cap = cv2.VideoCapture(int(source) if is_cam else str(source))
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la source : {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    analyzer = make_analyzer(exercise)
    writer, n, detected, infer_ms = None, 0, 0, []
    t_start = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or not getattr(frame, "size", 0):
                n += 1
                continue
            if max_frames and n >= max_frames:
                break
            if flip:
                frame = cv2.flip(frame, 1)
            t = (time.time() - t_start) if is_cam else n / fps
            t0 = time.perf_counter()
            kps = backend.infer(frame)
            infer_ms.append((time.perf_counter() - t0) * 1000)
            result = analyzer.update(kps, t)
            detected += int(kps is not None)
            if trace is not None and result["metrics"] is not None and result["valid"]:
                trace.append({"t": t, "in_rep": result["in_rep"], **result["metrics"]})

            if out_path or display:
                cur_fps = 1000 / np.mean(infer_ms[-30:])
                frame = draw_overlay(frame, kps, result, exercise, f"{cur_fps:.0f} FPS")
            if out_path:
                if writer is None:
                    h, w = frame.shape[:2]
                    # MP4V est accepté par OpenCV partout dans cet environnement,
                    # mais sera réencodé en H.264 yuv420p avant l'affichage navigateur.
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not writer.isOpened():
                        raise IOError(f"Impossible de créer la sortie vidéo : {out_path}")
                writer.write(frame)
            if display:
                cv2.imshow("FormCoach (q pour quitter)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
            if verbose and n % 100 == 0:
                print(f"  {n} images, {len(analyzer.reps)} reps")
    finally:
        if writer is not None:
            writer.release()
            writer = None
        cap.release()
        if display:
            cv2.destroyAllWindows()
        cv2.setNumThreads(1)

    scores = [r["score"] for r in analyzer.reps]
    return {
        "source": str(source), "exercise": exercise, "backend": backend.name,
        "frames": n, "detection_rate": detected / max(n, 1),
        "infer_ms": float(np.mean(infer_ms)) if infer_ms else 0.0,
        "fps_inference": float(1000 / np.mean(infer_ms)) if infer_ms else 0.0,
        "reps": len(analyzer.reps), "mean_score": float(np.mean(scores)) if scores else 0.0,
        "rep_details": analyzer.reps,
    }
