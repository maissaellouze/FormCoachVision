"""OPTION AVANCEE : remplacer les regles par un petit classifieur appris.

On extrait, pour chaque repetition, des caracteristiques (angle minimal, inclinaison, duree)
puis on entraine un Random Forest "bonne / mauvaise posture". L'etiquette de la repetition est
celle de la video (d'ou l'importance d'enregistrer des videos 100 % bonnes ou 100 % mauvaises).

IMPORTANT : on separe train/test PAR VIDEO (GroupKFold). Separer par repetition ferait
fuiter des repetitions quasi identiques entre apprentissage et test et gonflerait les scores.

Usage : python src/train_classifier.py --exercise squat
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from pipeline import process_video
from pose_backends import make_backend

FEATURES = {"squat": ["knee", "lean", "duration"], "pushup": ["elbow", "body", "duration"]}


def build_dataset(exercise, backend_name, labels_csv, videos_dir):
    cache = Path(f"results/reps_dataset_{exercise}_{backend_name}.csv")
    if cache.exists():
        return pd.read_csv(cache)
    backend = make_backend(backend_name)
    labels = pd.read_csv(labels_csv)
    rows = []
    for _, r in labels[labels.exercise == exercise].iterrows():
        print("analyse", r.video)
        s = process_video(Path(videos_dir) / r.video, exercise, backend)
        for rep in s["rep_details"]:
            rows.append({"video": r.video, "label": r.label, "rule_score": rep["score"],
                         **{k: rep[k] for k in FEATURES[exercise]}})
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", choices=["squat", "pushup"], default="squat")
    ap.add_argument("--backend", default="mediapipe")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--videos", default="data/videos")
    ap.add_argument("--thr", type=float, default=70.0)
    args = ap.parse_args()

    df = build_dataset(args.exercise, args.backend, args.labels, args.videos)
    X, y, groups = df[FEATURES[args.exercise]].values, (df.label == "bad").astype(int).values, df.video.values
    n_splits = min(5, len(set(groups)))
    y_rf = np.zeros_like(y)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X[tr], y[tr])
        y_rf[te] = rf.predict(X[te])
    y_rule = (df.rule_score < args.thr).astype(int).values

    print(f"\n{len(df)} repetitions, {len(set(groups))} videos")
    print(f"Regles       : acc={accuracy_score(y, y_rule):.2f}  F1(bad)={f1_score(y, y_rule):.2f}")
    print(f"RandomForest : acc={accuracy_score(y, y_rf):.2f}  F1(bad)={f1_score(y, y_rf):.2f}")


if __name__ == "__main__":
    main()
