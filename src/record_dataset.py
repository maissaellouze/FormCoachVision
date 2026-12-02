"""Enregistrer une video d'exercice avec la webcam et ajouter son etiquette a data/labels.csv.

Exemple : python src/record_dataset.py --exercise squat --label good --id 01 --duration 25
  --label good : toutes les repetitions bien executees
  --label bad  : erreur volontaire (dos rond, pas assez bas...), precisez-la avec --note
"""
import argparse
import csv
import time
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", choices=["squat", "pushup"], required=True)
    ap.add_argument("--label", choices=["good", "bad"], required=True)
    ap.add_argument("--id", required=True, help="numero de la video, ex. 01")
    ap.add_argument("--duration", type=int, default=25, help="duree en secondes")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--note", default="", help="ex. dos_rond, pas_assez_bas, bassin_haut")
    args = ap.parse_args()

    Path("data/videos").mkdir(parents=True, exist_ok=True)
    name = f"{args.exercise}_{args.label}_{args.id}.mp4"
    path = Path("data/videos") / name

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise IOError("Webcam introuvable")
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        elapsed = time.time() - t0
        shown = frame.copy()
        if elapsed < 5:   # compte a rebours pour se placer de profil
            cv2.putText(shown, f"Debut dans {5 - int(elapsed)} s - placez-vous de profil", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 2)
        else:
            writer.write(frame)
            cv2.circle(shown, (30, 30), 10, (0, 0, 255), -1)
            cv2.putText(shown, f"REC {int(elapsed - 5)}/{args.duration} s", (50, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if elapsed - 5 >= args.duration:
                break
        cv2.imshow("Enregistrement (q pour arreter)", shown)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    true_reps = int(input("Nombre REEL de repetitions effectuees : "))
    labels = Path("data/labels.csv")
    new = not labels.exists()
    with open(labels, "a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["video", "exercise", "true_reps", "label", "note"])
        wr.writerow([name, args.exercise, true_reps, args.label, args.note])
    print(f"Enregistre : {path}  (+ ligne ajoutee a data/labels.csv)")


if __name__ == "__main__":
    main()
