"""Evaluer et comparer les moteurs de pose sur le dataset (data/labels.csv).

Mesures par moteur :
  - MAE du comptage : ecart moyen |reps predites - reps reelles|
  - % de comptages exacts
  - taux de detection : part des images ou une personne est detectee
  - vitesse (FPS d'inference)
  - detection de mauvaise posture : precision / rappel / F1 de la classe "bad"
    (video predite "bad" si le score moyen des repetitions < --thr, ou si aucune rep n'est detectee)

Usage : python src/evaluate.py --backends mediapipe yolo --thr 70
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from pipeline import process_video
from pose_backends import make_backend


def process_isolated(video_path, exercise, backend_name):
    project = Path(__file__).resolve().parents[1]
    json_path = Path("results") / f"._worker_{backend_name}_{video_path.stem}.json"
    json_path.parent.mkdir(exist_ok=True)

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    env["CUDA_VISIBLE_DEVICES"] = ""

    completed = subprocess.run(
        [sys.executable, str(project / "src" / "analyze_worker.py"),
         "--source", str(video_path), "--exercise", exercise,
         "--backend", backend_name, "--json", str(json_path)],
        cwd=str(project), env=env, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Worker {backend_name} terminé avec le code {completed.returncode} "
            f"(SIGSEGV={completed.returncode == -11})"
        )
    if not json_path.is_file():
        raise RuntimeError("Aucun résumé JSON produit par le worker")
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    finally:
        json_path.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--videos", default="data/videos")
    ap.add_argument("--backends", nargs="+", default=["mediapipe"])
    ap.add_argument("--thr", type=float, default=70.0, help="seuil de score : sous ce seuil = mauvaise posture")
    args = ap.parse_args()

    labels = pd.read_csv(args.labels)
    rows = []
    for bname in args.backends:
        for _, r in labels.iterrows():
            print(f"[{bname}] {r.video}")
            video_path = Path(args.videos) / r.video
            if not video_path.is_file():
                print(f"  IGNORE: vidéo absente: {video_path}")
                continue
            try:
                s = process_isolated(video_path, r.exercise, bname)
            except (IOError, ValueError, RuntimeError) as exc:
                print(f"  IGNORE: {exc}")
                continue
            pred_bad = (s["reps"] == 0) or (s["mean_score"] < args.thr)
            rows.append({"backend": bname, "video": r.video, "exercise": r.exercise,
                         "true_reps": r.true_reps, "pred_reps": s["reps"],
                         "abs_err": abs(s["reps"] - r.true_reps),
                         "detection_rate": s["detection_rate"], "fps": s["fps_inference"],
                         "mean_score": s["mean_score"], "label": r.label,
                         "pred_label": "bad" if pred_bad else "good"})
        gc.collect()
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/eval_per_video.csv", index=False)

    summary = []
    for bname, g in df.groupby("backend"):
        y, p = (g.label == "bad").astype(int), (g.pred_label == "bad").astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
        summary.append({"backend": bname, "MAE_reps": g.abs_err.mean(),
                        "exact_count_%": 100 * (g.abs_err == 0).mean(),
                        "detection_%": 100 * g.detection_rate.mean(), "FPS": g.fps.mean(),
                        "posture_acc": accuracy_score(y, p), "bad_precision": pr,
                        "bad_recall": rc, "bad_F1": f1})
    out = pd.DataFrame(summary).round(2)
    out.to_csv("results/eval_summary.csv", index=False)
    print("\n=== RESUME ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
