"""Worker isolé pour exécuter un seul backend sans contaminer Streamlit ou l'évaluateur."""
import argparse
import json
import os
import subprocess

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path


def transcode_for_browser(source):
    source = Path(source)
    if not source.is_file() or source.stat().st_size == 0:
        return False

    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        return False

    destination = source.with_name(source.stem + "_h264.mp4")
    if destination.exists():
        destination.unlink()

    command = [
        get_ffmpeg_exe(), "-y", "-i", str(source),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(destination),
    ]
    completed = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if completed.returncode == 0 and destination.is_file() and destination.stat().st_size > 0:
        source.unlink(missing_ok=True)
        destination.replace(source)
        return True

    destination.unlink(missing_ok=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--exercise", required=True, choices=["squat", "pushup"])
    ap.add_argument("--backend", required=True, choices=["mediapipe", "yolo"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    from pose_backends import make_backend
    from pipeline import process_video

    backend = make_backend(args.backend)
    try:
        summary = process_video(
            args.source,
            args.exercise,
            backend,
            out_path=args.out,
            max_frames=None,
            verbose=False,
        )
    finally:
        close = getattr(backend, "close", None)
        if close:
            close()

    summary["browser_encoded"] = bool(args.out and transcode_for_browser(args.out))

    json_path = Path(args.json)
    json_path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
