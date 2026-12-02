"""Deux moteurs de pose derriere la meme interface.

infer(frame_bgr) -> dict {nom: (x_px, y_px, confiance)} ou None si personne detectee.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from pathlib import Path

import cv2
import numpy as np

# Évite les surinscriptions de threads OpenCV dans les boucles de vidéo.
cv2.setNumThreads(1)

NAMES = ["nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
         "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
# Indices MediaPipe Pose (33 points)
MP_IDX = dict(zip(NAMES, [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]))
# Indices COCO (17 points) utilises par YOLOv8-Pose
COCO_IDX = dict(zip(NAMES, [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]))


class MediaPipeBackend:
    name = "mediapipe"

    def __init__(self, model_complexity=1, min_det=0.5, min_track=0.5):
        import mediapipe as mp
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=model_complexity,
            smooth_landmarks=True, min_detection_confidence=min_det,
            min_tracking_confidence=min_track)

    def infer(self, frame_bgr):
        if frame_bgr is None or not getattr(frame_bgr, "size", 0):
            return None
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        if not res.pose_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        lm = res.pose_landmarks.landmark
        return {n: (lm[i].x * w, lm[i].y * h, lm[i].visibility) for n, i in MP_IDX.items()}

    def close(self):
        pose, self.pose = getattr(self, "pose", None), None
        if pose is not None:
            pose.close()


class YoloPoseBackend:
    name = "yolo"

    def __init__(self, weights="yolov8n-pose.pt", imgsz=640, conf=0.25):
        from ultralytics import YOLO

        weight_path = Path(weights)
        if not weight_path.is_file():
            project_weights = Path(__file__).resolve().parents[1] / weights
            if project_weights.is_file():
                weight_path = project_weights

        # Charge uniquement les poids locaux connus; les poids distants ne sont pas nécessaires ici.
        self.model = YOLO(str(weight_path))
        self.imgsz, self.conf = imgsz, conf

        # Forcer le CPU évite aussi tout chemin CUDA auto mal initialisé.
        try:
            import torch
            torch.set_num_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except ImportError:
            pass

    def infer(self, frame_bgr):
        if frame_bgr is None or not getattr(frame_bgr, "size", 0):
            return None

        results = self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            device="cpu",
            verbose=False,
            batch=1,
        )
        if not results:
            return None

        r = results[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return None

        boxes = r.boxes.xyxy.detach().cpu().numpy()
        if boxes.size == 0:
            return None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(np.argmax(areas))

        xy = r.keypoints.xy.detach().cpu().numpy()
        if xy.ndim != 3 or i >= xy.shape[0]:
            return None
        if r.keypoints.conf is not None:
            cf = r.keypoints.conf.detach().cpu().numpy()
        else:
            cf = np.ones(xy.shape[:2], dtype=np.float32)

        point_xy = xy[i]
        point_cf = cf[i]
        if point_xy.shape[0] != point_cf.shape[0]:
            return None
        return {
            n: (float(point_xy[j][0]), float(point_xy[j][1]), float(point_cf[j]))
            for n, j in COCO_IDX.items()
            if j < point_xy.shape[0]
        }

    def close(self):
        self.model = None


def make_backend(name, **kw):
    if name == "mediapipe":
        return MediaPipeBackend(**kw)
    if name == "yolo":
        return YoloPoseBackend(**kw)
    raise ValueError(f"backend inconnu : {name}")
