# FormCoach

FormCoach analyse la posture pendant des squats ou des pompes à partir d’une webcam ou d’une vidéo. Il compare **MediaPipe Pose** et **YOLOv8-Pose**, mesure les angles, compte les répétitions, calcule un score et peut produire une vidéo annotée.

## Fonctionnalités

- Estimation de pose avec MediaPipe ou YOLOv8-Pose
- Analyse des squats et des pompes
- Calcul du genou, du coude, du dos et de l’alignement corporel
- Filtre One Euro et machine à répétitions avec hystérésis
- Score de posture sur 100 et commentaires
- Vidéo annotée avec squelette et panneau
- Interface Streamlit avec métriques, tableau et lecteur vidéo
- Conversion H.264 pour les navigateurs
- Évaluation comparative des backends
- Courbes d’angles et répétitions
- Enregistrement de vidéos avec étiquette dans `data/labels.csv`
- Classificateur Random Forest optionnel
- Analyse native isolée dans un processus séparé

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                         # 11 tests : la logique doit être verte
```

## Utilisation
```bash
python src/run_video.py --source 0 --exercise squat --backend mediapipe --flip
```

Pompes YOLO :

```bash
python src/run_video.py --source 0 --exercise pushup --backend yolo --flip
```

Se placer de profil avec tout le corps visible.

## Vidéo annotée

```bash
python src/run_video.py \
  --source data/videos/squat_good_01.mp4 \
  --exercise squat \
  --backend mediapipe \
  --out results/demo_mediapipe.mp4 \
  --no-display
```

```bash
python src/run_video.py \
  --source data/videos/squat_good_01.mp4 \
  --exercise squat \
  --backend yolo \
  --out results/demo_yolo.mp4 \
  --no-display
```

## Courbes d’angles

MediaPipe :

```bash
python src/plot_angles.py \
  --source data/videos/squat_good_01.mp4 \
  --exercise squat \
  --backend mediapipe
```

YOLO :

```bash
python src/plot_angles.py \
  --source data/videos/squat_good_01.mp4 \
  --exercise squat \
  --backend yolo
```

Sorties attendues :

```text
results/angles_squat_good_01_mediapipe.png
results/angles_squat_good_01_yolo.png
```

Une courbe peut afficher « Aucune mesure exploitable » si aucune personne ou aucune articulation fiable n’est détectée.

## Évaluation comparative

```bash
python src/evaluate.py --backends mediapipe yolo --thr 70
```

Un seul moteur :

```bash
python src/evaluate.py --backends mediapipe --thr 70
python src/evaluate.py --backends yolo --thr 70
```

Résultats :

```text
results/eval_per_video.csv
results/eval_summary.csv
```

Métriques : MAE des répétitions, comptages exacts, taux de détection, FPS, précision, rappel, F1 et exactitude.

## Worker isolé

MediaPipe :

```bash
python src/analyze_worker.py \
  --source data/videos/squat_good_01.mp4 \
  --exercise squat \
  --backend mediapipe \
  --out results/worker_mediapipe.mp4 \
  --json /tmp/formcoach_mediapipe.json
```

YOLO :

```bash
python src/analyze_worker.py \
  --source data/videos/squat_good_01.mp4 \
  --exercise squat \
  --backend yolo \
  --out results/worker_yolo.mp4 \
  --json /tmp/formcoach_yolo.json
```

Afficher le résumé :

```bash
cat /tmp/formcoach_yolo.json
```

Le champ `browser_encoded` doit valoir `true` après une conversion réussie.

## Vérifier H.264

```bash
python - <<'PY'
from imageio_ffmpeg import get_ffmpeg_exe
import subprocess
subprocess.run([get_ffmpeg_exe(), "-i", "results/worker_yolo.mp4"])
PY
```

La sortie doit contenir `h264`, `H.264 / AVC` et `yuv420p`.

## Interface Streamlit

```bash
streamlit run src/app_streamlit.py
```

Ouvrir :

```text
http://localhost:8501
```

Procédure :

1. téléverser une vidéo MP4, MOV ou AVI
2. choisir squat ou pushup
3. choisir MediaPipe ou YOLO
4. cliquer sur **Analyser**
5. vérifier répétitions, score, détection et FPS
6. vérifier `Detail par repetition`
7. vérifier que la vidéo démarre à 0:00
8. lancer une deuxième analyse
9. changer de backend puis relancer

Les modèles sont isolés dans `analyze_worker.py` afin qu’un crash natif termine le worker plutôt que Streamlit.

## Enregistrer un dataset

Squat correct :

```bash
python src/record_dataset.py \
  --exercise squat --label good --id 10 --duration 25 \
  --note repetition_reguliere
```

Squat incorrect :

```bash
python src/record_dataset.py \
  --exercise squat --label bad --id 11 --duration 25 \
  --note pas_assez_bas
```

Pompes correctes :

```bash
python src/record_dataset.py \
  --exercise pushup --label good --id 01 --duration 25 \
  --note alignement_correct
```

Saisir ensuite le nombre réel de répétitions. Une ligne est automatiquement ajoutée à `data/labels.csv`.

Format :

```text
video,exercise,true_reps,label,note
squat_good_01.mp4,squat,5,good,
squat_bad_01.mp4,squat,5,bad,pas_assez_bas
```

## Random Forest

Squat MediaPipe :

```bash
python src/train_classifier.py --exercise squat --backend mediapipe --thr 70
```

Squat YOLO :

```bash
python src/train_classifier.py --exercise squat --backend yolo --thr 70
```

Pompes :

```bash
python src/train_classifier.py --exercise pushup --backend mediapipe --thr 70
```

La validation utilise `GroupKFold` pour garder toutes les répétitions d’une même vidéo ensemble.

Recalculer les caches :

```bash
rm -f results/reps_dataset_squat_mediapipe.csv
rm -f results/reps_dataset_squat_yolo.csv
rm -f results/reps_dataset_pushup_mediapipe.csv
```

# Cas limites

Tester : aucune personne détectée, sujet hors cadre, vue de face, sujet masqué, vidéo courte ou corrompue, plusieurs personnes, mauvaise luminosité, mauvais exercice, caméra absente, codec non pris en charge et plusieurs analyses Streamlit successives.

Résultat attendu : aucune exception Python non gérée, aucune division par zéro, aucune erreur Pandas sur `df.t`, pas de courbe avec valeurs infinies et message explicite si aucune frame n’est exploitable.

# Interprétation

## Zéro répétition

Un squat commence sous 140 degrés et doit remonter au-dessus de 160 degrés. Les pompes commencent sous 140 degrés et remontent au-dessus de 155 degrés.

Zéro répétition peut venir d’une mauvaise détection, d’une vue de face, d’un sujet coupé, d’un mouvement pas assez profond, d’une vidéo trop courte ou d’un mauvais côté détecté.

## Courbe vide

Une mesure n’est ajoutée que si une pose et les articulations nécessaires sont suffisamment visibles. Une courbe vide n’indique pas forcément une vidéo corrompue.

## Score nul

Possible en cas d’absence de répétition, de pose absente, de mauvaise vue, d’exercice mal sélectionné ou de seuils à recalibrer.

# Dépannage

## Segmentation fault

Corrections intégrées : limitation des threads, CUDA désactivé, YOLO CPU, worker isolé, libération de `VideoCapture`/`VideoWriter`, fermeture des backends et vérification des frames.

## Vidéo bloquée à 0:00

Vérifier :

```bash
python -c "from imageio_ffmpeg import get_ffmpeg_exe; print(get_ffmpeg_exe())"
ls -lh results/*.mp4
```

La sortie doit être encodée en H.264 avec `yuv420p` et `+faststart`.

Réencoder manuellement :

```bash
python - <<'PY'
from imageio_ffmpeg import get_ffmpeg_exe
import subprocess
ffmpeg = get_ffmpeg_exe()
subprocess.run([
    ffmpeg, "-y", "-i", "results/worker_yolo.mp4",
    "-c:v", "libx264", "-pix_fmt", "yuv420p",
    "-movflags", "+faststart", "-an", "results/worker_yolo_h264.mp4"
], check=True)
PY
```

## MediaPipe ne détecte rien

- passer de face à profil
- augmenter l’éclairage
- mettre tout le corps dans le cadre
- utiliser une vidéo suffisamment large
- vérifier que le corps n’est pas masqué

## YOLO ne détecte rien

- vérifier `yolov8n-pose.pt`
- vérifier que les poids ne sont pas corrompus
- utiliser une personne clairement visible
- éviter une compression excessive
- vérifier que l’image n’est pas noire ou floue

# Matrice finale

| Fonctionnalité | Commande | Validation attendue |
|---|---|---|
| Tests | `pytest -q` | `11 passed` |
| Imports | import Python | aucune erreur |
| Squat MediaPipe | `run_video.py --backend mediapipe` | métriques |
| Squat YOLO | `run_video.py --backend yolo` | métriques |
| Webcam | `run_video.py --source 0` | flux avec `q` |
| Courbe | `plot_angles.py` | PNG créé |
| Évaluation | `evaluate.py --backends mediapipe yolo` | CSV générés |
| Worker | `analyze_worker.py` | JSON généré |
| Streamlit | `streamlit run src/app_streamlit.py` | interface sur 8501 |
| H.264 | worker avec `--out` | lecture navigateur |
| Dataset | `record_dataset.py` | MP4 + ligne CSV |
| Random Forest | `train_classifier.py` | accuracy/F1 |

# Confidentialité

Avant de publier des vidéos ou datasets personnels, anonymiser les participants et obtenir leur accord. Les grosses vidéos, poids et données personnelles ne devraient pas être déposés dans Git.