"""Trace la courbe de l'angle principal au cours du temps, avec les seuils et les repetitions.
Tres utile pour CALIBRER les seuils et pour produire une figure de presentation.

Usage : python src/plot_angles.py --source data/videos/squat_good_01.mp4 --exercise squat
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from exercises import PUSHUP, SQUAT
from pipeline import process_video
from pose_backends import make_backend


def plot_trace(trace, cfg, reps, out_png, title=""):
    df = pd.DataFrame(trace or [])
    fig, ax = plt.subplots(figsize=(10, 4))

    if df.empty:
        ax.text(0.5, 0.5, "Aucune mesure exploitable", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
    else:
        time_col = next((c for c in ("t", "time", "timestamp", "sec", "seconds") if c in df.columns), None)
        if time_col is None:
            x = pd.Series(range(len(df)), dtype="float64")
            ax.set_xlabel("indice image")
        else:
            x = pd.to_numeric(df[time_col], errors="coerce")
            ax.set_xlabel("temps (s)")

        y_col = cfg.primary if cfg.primary in df.columns else None
        if y_col is None:
            y_col = next((c for c in ("knee", "elbow") if c in df.columns), None)

        if y_col is not None:
            y = pd.to_numeric(df[y_col], errors="coerce")
            valid = x.notna() & y.notna()
            ax.plot(x[valid], y[valid], lw=2, label=f"angle {y_col} (lisse)")
            if valid.any():
                y_min, y_max = float(y[valid].min()), float(y[valid].max())
            else:
                y_min = y_max = 0.0
            ax.axhline(cfg.start_below, ls="--", c="tab:orange", label=f"debut de rep ({cfg.start_below} deg)")
            ax.axhline(cfg.end_above, ls="--", c="tab:green", label=f"fin de rep ({cfg.end_above} deg)")
            for r in reps or []:
                t_start = r.get("t_start", 0.0)
                t_end = r.get("t_end", t_start)
                ax.axvspan(t_start, t_end, color="tab:blue", alpha=0.12)
                ax.text((t_start + t_end) / 2, y_max + 3, f"{r.get('score', 0):.0f}",
                        ha="center", fontsize=9)
            ax.set_ylim(y_min - 5, y_max + 12)
            ax.set_ylabel("angle (degres)")
        else:
            ax.text(0.5, 0.5, f"Colonne d'angle '{cfg.primary}' absente", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_axis_off()

    ax.set_title(title or f"Repetitions detectees : {len(reps or [])}  (score en haut de chaque zone)")
    if ax.lines:
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--exercise", choices=["squat", "pushup"], default="squat")
    ap.add_argument("--backend", default="mediapipe")
    args = ap.parse_args()
    trace = []
    s = process_video(args.source, args.exercise, make_backend(args.backend), trace=trace)
    Path("results").mkdir(exist_ok=True)
    out = f"results/angles_{Path(args.source).stem}_{args.backend}.png"
    plot_trace(trace, SQUAT if args.exercise == "squat" else PUSHUP, s["rep_details"], out)
    print(f"{s['reps']} repetitions -> {out}")


if __name__ == "__main__":
    main()
