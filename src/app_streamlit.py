"""Demo web : televerser une video, obtenir la video annotee + les resultats.

Lancer : streamlit run src/app_streamlit.py
(Pour la demo EN DIRECT, utilisez plutot : python src/run_video.py --source 0 --flip)
"""

import os
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Régler AVANT l'import de OpenCV/numpy/MediaPipe/Ultralytics.
# Limite les bibliothèques natives dans le processus serveur Streamlit.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Empêche un rechargement automatique pendant une inference native.
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")

import pandas as pd
import streamlit as st

st.set_page_config(page_title="FormCoach", layout="wide")
st.title("FormCoach : correction de posture par estimation de pose")

with st.sidebar:
    exercise = st.selectbox("Exercice", ["squat", "pushup"])
    backend_name = st.selectbox("Moteur de pose", ["mediapipe", "yolo"])
    st.caption("Filmez de PROFIL, corps entier visible.")


# Les modèles natifs ne sont pas chargés dans Uvicorn : ils vivent dans analyze_worker.py.
def process_isolated(src, exercise, backend_name, out):
    project = Path(__file__).resolve().parents[1]
    json_path = src.with_suffix(".json")
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    env["CUDA_VISIBLE_DEVICES"] = ""

    completed = subprocess.run(
        [sys.executable, str(project / "src" / "analyze_worker.py"),
         "--source", str(src), "--exercise", exercise,
         "--backend", backend_name, "--out", str(out), "--json", str(json_path)],
        cwd=str(project), env=env, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()
        raise RuntimeError(
            f"Analyse native terminée par le code {completed.returncode} "
            f"(SIGSEGV={completed.returncode == -11}). "
            + (detail[-1] if detail else "Aucun détail disponible")
        )
    if not json_path.is_file():
        raise RuntimeError("Le worker n'a produit aucun résumé JSON.")
    return json.loads(json_path.read_text(encoding="utf-8"))


up = st.file_uploader("Video de l'exercice", type=["mp4", "mov", "avi"])
if up and st.button("Analyser"):
    with tempfile.TemporaryDirectory(prefix="formcoach_") as tmp_dir:
        tmp = Path(tmp_dir)
        src, out = tmp / "in.mp4", tmp / "out.mp4"
        src.write_bytes(up.getvalue())
        with st.spinner("Analyse en cours dans un processus isolé..."):
            try:
                summary = process_isolated(src, exercise, backend_name, out)
            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Repetitions", summary["reps"])
        c2.metric("Score moyen", f"{summary['mean_score']:.0f}/100")
        c3.metric("Detection", f"{100 * summary['detection_rate']:.0f} %")
        c4.metric("Vitesse", f"{summary['fps_inference']:.0f} FPS")

        if out.is_file() and out.stat().st_size > 0:
            video_bytes = out.read_bytes()
            if summary.get("browser_encoded"):
                st.success("Video annotée convertie en H.264 pour le navigateur.")
            else:
                st.warning("Le reencodage H.264 n'a pas ete disponible; lecture navigateur non garantie.")
            st.video(video_bytes, format="video/mp4", start_time=0)
        else:
            st.warning("Aucune frame exploitable n'a été produite pour la vidéo annotée.")

        if summary["rep_details"]:
            st.subheader("Detail par repetition")
            df = pd.DataFrame(summary["rep_details"])
            df["feedback"] = df["feedback"].apply(lambda x: ", ".join(x) or "OK")
            st.dataframe(df, width="stretch")

def get_backend(name):
    # Conservé pour compatibilité; le backend réel doit être lancé dans le worker isolé.
    from pose_backends import make_backend
    return make_backend(name)


def get_pipeline():
    from pipeline import process_video
    return process_video
