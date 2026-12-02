"""Lancer FormCoach sur une webcam ou une video.

Exemples :
  python src/run_video.py --source 0 --exercise squat --flip
  python src/run_video.py --source data/videos/squat_good_01.mp4 --exercise squat --backend yolo --out results/demo.mp4
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from pipeline import process_video
from pose_backends import make_backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="indice de webcam (0) ou chemin de video")
    ap.add_argument("--exercise", choices=["squat", "pushup"], default="squat")
    ap.add_argument("--backend", choices=["mediapipe", "yolo"], default="mediapipe")
    ap.add_argument("--out", default=None, help="video annotee a enregistrer (.mp4)")
    ap.add_argument("--flip", action="store_true", help="miroir (utile pour la webcam)")
    ap.add_argument("--no-display", action="store_true", help="ne pas ouvrir de fenetre")
    args = ap.parse_args()

    backend = make_backend(args.backend)
    summary = process_video(args.source, args.exercise, backend, out_path=args.out,
                            display=not args.no_display, flip=args.flip, verbose=True)

    reps = summary.pop("rep_details")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if reps:
        df = pd.DataFrame(reps)
        print(df.to_string(index=False))
        Path("results").mkdir(exist_ok=True)
        df.to_csv(f"results/reps_{args.exercise}_{args.backend}.csv", index=False)


if __name__ == "__main__":
    main()
