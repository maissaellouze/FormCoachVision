# FormCoach : guide complet de réalisation

Projet 5 : **suivi et estimation de pose pour l'analyse de mouvements sportifs** (squat et pompes).
Ce guide suit exactement l'ordre de l'énoncé (parties 1 à 6) et explique le code du dépôt `formcoach/`.

> **Ce qui a été vérifié, et ce qui reste à faire par vous**
> Vérifié : les 11 tests (poses synthétiques, comptage, score, bruit, chaîne vidéo complète), le chargement de MediaPipe 0.10.14 et l'affichage.
> **Non vérifié** : le fonctionnement sur de vraies vidéos de personnes, la webcam et le moteur YOLOv8-Pose (non exécutés ici). Les **seuils** (angles) sont des valeurs de départ raisonnables : vous devez les **calibrer sur vos propres vidéos** (étape 6). Vos résultats chiffrés et vos erreurs réelles seront les vôtres.

---

## 0. Vue d'ensemble

```
Vidéo / webcam
   -> [Moteur de pose]    MediaPipe (33 points) ou YOLOv8-Pose (17 points)
   -> [Keypoints]         épaule, coude, poignet, hanche, genou, cheville
   -> [Angles]            genou, coude, inclinaison du dos, alignement du corps
   -> [Lissage]           filtre One Euro
   -> [Machine à états]   compte les répétitions (deux seuils)
   -> [Score 0-100]       profondeur + posture, conseils ("Descends plus bas")
   -> Affichage en direct + journal CSV
```

Pourquoi cette approche : un modèle de pose est déjà entraîné, donc votre travail porte sur la **géométrie, la logique et l'évaluation**, ce qui est explicable à l'oral (« pourquoi ce squat a eu 62/100 ? »).

**Répartition conseillée à deux** : A = pose, angles, lissage, comptage ; B = dataset, évaluation, application, présentation. Chacun doit savoir expliquer tout le code.

---

## 1. Installation de l'environnement

Python **3.10 à 3.12** recommandé.

```bash
cd formcoach
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pytest -q                           # doit afficher : 11 passed
```

Points importants (sources fréquentes d'erreurs, à noter pour la partie 6) :

- `mediapipe==0.10.14` est **épinglé** : les versions récentes ont retiré l'ancienne API `mp.solutions.pose` utilisée ici.
- `numpy<2` et `opencv-python==4.9.0.80` : MediaPipe 0.10.14 exige NumPy 1.x, alors que les OpenCV récents exigent NumPy 2. Ne pas mélanger.
- YOLOv8-Pose : `ultralytics` installe PyTorch. Sans carte graphique NVIDIA, le CPU suffit pour le modèle `yolov8n-pose.pt` (le plus petit). Les poids se téléchargent au premier lancement.
- Une fois tout fonctionnel, **figez vos versions réelles** (exigé en partie 4 de l'énoncé) :
  ```bash
  python --version
  pip freeze > requirements.lock.txt
  ```

---

## 2. Dépôt GitHub (partie 1 de l'énoncé)

```bash
git init
git add .
git commit -m "FormCoach : version initiale"
git branch -M main
git remote add origin https://github.com/<vous>/formcoach.git
git push -u origin main
git rev-parse --short HEAD          # le "commit" à citer dans la présentation
```

Le `.gitignore` exclut les vidéos (trop lourdes) et les poids `.pt`. Pour partager vos vidéos, utilisez un lien Hugging Face Datasets ou un lien de téléchargement, et indiquez-le dans le README.

---

## 3. Étape 1 : voir les premiers keypoints (30 min)

Objectif : vérifier que la caméra et le modèle fonctionnent, avant d'écrire la moindre logique.

```python
# test_premiers_keypoints.py
import cv2, mediapipe as mp

pose = mp.solutions.pose.Pose(model_complexity=1)
draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)     # OpenCV lit en BGR, MediaPipe attend du RGB
    res = pose.process(rgb)
    if res.pose_landmarks:
        draw.draw_landmarks(frame, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
    cv2.imshow("test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
```

Ce qu'il faut comprendre :

- Chaque keypoint a `x`, `y` **normalisés entre 0 et 1** (on les multiplie par la largeur et la hauteur de l'image pour obtenir des pixels) et une `visibility` (confiance entre 0 et 1).
- Dans une image, **l'axe y pointe vers le bas**. C'est important pour les angles.
- Si les couleurs sont bizarres ou la détection mauvaise, pensez à la conversion **BGR → RGB**.

---

## 4. Étape 2 : unifier les deux moteurs (`src/pose_backends.py`)

MediaPipe renvoie 33 points, YOLOv8-Pose 17 (format COCO). On ne garde que 13 points utiles, sous les mêmes noms, ce qui permet de comparer les deux moteurs sans changer le reste du code.

```python
MP_IDX   = dict(zip(NAMES, [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]))
COCO_IDX = dict(zip(NAMES, [0,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16]))
```

Chaque moteur expose `infer(frame) -> {nom: (x, y, confiance)}` ou `None`. Dans YOLO, si plusieurs personnes sont détectées, on garde celle dont la boîte est la plus grande (la personne qui s'entraîne).

Tailles de modèle : MediaPipe `model_complexity` 0, 1 ou 2 ; YOLO `yolov8n-pose.pt` (rapide), `yolov8s-pose.pt`, `yolov8m-pose.pt` (plus précis, plus lent). Tester plusieurs tailles donne de belles courbes précision / vitesse.

---

## 5. Étape 3 : les angles (`src/geometry.py`)

L'angle au point **B** entre les points **A** et **C** vient du produit scalaire :

```
cos(θ) = (BA · BC) / (‖BA‖ × ‖BC‖)        puis θ = arccos(...)
```

```python
def angle(a, b, c):
    ba, bc = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))   # clip : évite les erreurs d'arrondi
```

Les mesures utilisées :

| Mesure | Points | Valeur de repos | Valeur « en bas » |
|---|---|---|---|
| Angle du **genou** (squat) | hanche – genou – cheville | environ 170° | environ 90° |
| **Inclinaison du dos** (squat) | angle de hanche→épaule avec la verticale | environ 10 à 30° | à ne pas dépasser (45° à 70°) |
| Angle du **coude** (pompes) | épaule – coude – poignet | environ 170° | environ 90° |
| **Alignement du corps** (pompes) | épaule – hanche – cheville | environ 180° | à garder ≥ 170° |

**Pourquoi la caméra de profil ?** Les angles sont calculés en 2D. De profil, les articulations d'un côté se projettent sans déformation. De face, l'angle du genou serait faux. Le code choisit automatiquement le côté le mieux visible (`_choose_side`), avec une marge de 0,15 pour éviter de changer de côté sans arrêt.

---

## 6. Étape 4 : lissage et comptage des répétitions (`src/smoothing.py`, `src/exercises.py`)

### 6.1 Lissage
Les keypoints « tremblent » de quelques pixels, donc les angles aussi. Un filtre **One Euro** lisse beaucoup quand le mouvement est lent (bruit supprimé) et peu quand il est rapide (pas de retard). Réglages : `min_cutoff=1.5` (lissage au repos), `beta=0.05` (réactivité).

Le test `test_one_euro_reduces_noise` vérifie que le bruit est réduit d'au moins 40 %.

### 6.2 Machine à états avec hystérésis
Compter chaque franchissement d'un seuil unique donnerait des **doubles comptages** (l'angle oscille autour du seuil). On utilise deux seuils :

```
angle du genou
170° ────────────────────────────  debout
160° - - - - - - - - - - - - - -  fin de rep   (remontée au-dessus)
140° - - - - - - - - - - - - - -  début de rep (descente sous ce seuil)
 90° ────────────────────────────  accroupi
```

```python
if not self.in_rep and v < cfg.start_below:           # début de répétition
    self.in_rep, self.t0, self.agg = True, t, dict(m)
elif self.in_rep:
    for k, fn in self.AGG.items():                     # garde le pire angle (min ou max)
        self.agg[k] = fn(self.agg[k], m[k])
    if v > cfg.end_above:                              # fin de répétition
        self.in_rep = False
        if t - self.t0 >= cfg.min_rep_s:               # ignore les "répétitions" trop courtes (bruit)
            self._close_rep(t)
```

Idée clé : une répétition **peu profonde est quand même comptée**, puis signalée (« Descends plus bas »). Si on exigeait 90° pour la compter, on la raterait au lieu de la corriger.

### 6.3 Calibrer les seuils sur VOS vidéos
```bash
python src/plot_angles.py --source data/videos/squat_good_01.mp4 --exercise squat
```
La courbe (`results/angles_*.png`) montre l'angle, les seuils et les zones de répétitions. Si des répétitions sont ratées ou doublées, ajustez `start_below` et `end_above` dans `exercises.py` (`SQUAT`, `PUSHUP`). Cette figure est très bonne pour vos diapositives.

---

## 7. Étape 5 : le score de posture

Chaque composante vaut entre 0 et 1 (interpolation linéaire entre un « mauvais » et un « bon » seuil), puis on pondère.

**Squat**
```python
depth = clip01((130 - knee_min) / (130 - 95))   # genou <= 95°  -> 1 ; >= 130° -> 0
back  = clip01((70 - lean_max) / (70 - 45))     # dos <= 45° -> 1 ; >= 70° -> 0
score = 100 * (0.6 * depth + 0.4 * back)
```

**Pompes**
```python
depth = clip01((120 - elbow_min) / 30)          # coude <= 90° -> 1 ; >= 120° -> 0
align = clip01((body_min - 150) / 20)           # corps >= 170° -> 1 ; <= 150° -> 0
score = 100 * (0.5 * depth + 0.5 * align)
```

Conseils (`feedback`) : si une composante est sous 0,7, un message apparaît (« Descends plus bas », « Dos trop penche », « Aligne le bassin »).

**Deux scores à l'écran** :
- **Posture en direct** (barre colorée) : calculée à chaque image sur la mesure instantanée (dos ou alignement). Vert ≥ 80, orange ≥ 60, rouge sinon.
- **Dernière répétition** : score complet, calculé à la fin de la répétition (profondeur incluse, car on ne la connaît qu'une fois en bas).

> **À justifier à l'oral** : ces seuils sont des repères pédagogiques (cuisses à peu près parallèles au sol, coudes à environ 90°). Ils ne remplacent pas l'avis d'un coach ou d'un professionnel de santé. Vous pouvez les confronter à des sources (documentation d'entraînement, articles) et les citer dans vos références.

---

## 8. Étape 6 : la boucle vidéo et l'affichage (`src/pipeline.py`, `src/viz.py`, `src/run_video.py`)

`process_video(source, exercise, backend, ...)` fait, image par image :

1. lire l'image (miroir optionnel pour la webcam, `--flip`) ;
2. calculer le temps `t` (`n / fps` pour un fichier, horloge pour la webcam) ;
3. appeler le moteur de pose, en **mesurant le temps d'inférence** (pour les FPS) ;
4. mettre à jour l'analyseur (angles, comptage, score) ;
5. dessiner le squelette et le panneau ;
6. écrire la vidéo annotée et/ou l'afficher.

Elle retourne un résumé : nombre de répétitions, score moyen, taux de détection, FPS, et le détail de chaque répétition. C'est ce résumé que l'évaluation réutilise.

Lancer :

```bash
python src/run_video.py --source 0 --exercise squat --flip                 # webcam en direct
python src/run_video.py --source data/videos/squat_good_01.mp4 --exercise squat --out results/demo.mp4
python src/run_video.py --source 0 --exercise pushup --backend yolo --flip
```

Voir l'aperçu : `docs/apercu_affichage.png`.

Piège : `cv2.putText` **n'affiche pas les accents** (ils apparaissent en « ??? »). Les messages à l'écran sont donc écrits sans accents. Pour des accents, il faudrait dessiner avec PIL.

---

## 9. Étape 7 : constituer le dataset (partie 3, étape 1)

**Protocole conseillé**

| Élément | Recommandation |
|---|---|
| Vidéos par exercice | 20 à 40 (au moins 10 bonnes et 10 mauvaises) |
| Durée | 20 à 30 secondes, 5 à 10 répétitions |
| Plan | caméra de **profil**, fixe, à hauteur de hanche, corps entier visible, 2 à 3 mètres |
| Variété | au moins 2 à 3 personnes, 2 éclairages, 2 vêtements, 2 angles légèrement différents |
| Mauvaises exécutions | une seule erreur par vidéo : `pas_assez_bas`, `dos_penche`, `bassin_affaisse` |
| Consentement | demandez l'accord écrit (même un message) des personnes filmées ; ne publiez pas de visages sans accord |

Enregistrer avec la webcam (compte à rebours de 5 s, puis enregistrement) :

```bash
python src/record_dataset.py --exercise squat --label good --id 01 --duration 25
python src/record_dataset.py --exercise squat --label bad  --id 01 --duration 25 --note pas_assez_bas
```

Le script demande **le nombre réel de répétitions** (vous le comptez vous-même : c'est la vérité terrain) et ajoute une ligne à `data/labels.csv`.

Format de `data/labels.csv` (voir `data/labels_template.csv`) :

```csv
video,exercise,true_reps,label,note
squat_good_01.mp4,squat,8,good,
squat_bad_01.mp4,squat,8,bad,pas_assez_bas
```

Vous pouvez aussi utiliser des vidéos de téléphone : copiez-les dans `data/videos/` et ajoutez leur ligne au CSV. Pour un dataset public, vérifiez toujours la **licence**.

**Découpage (éviter les fuites)** : gardez au moins une personne ou une session **uniquement pour le test**, pour ne pas tester sur des vidéos trop semblables à celles qui ont servi à régler les seuils. Réglez les seuils sur un groupe de vidéos et évaluez sur l'autre.

---

## 10. Étape 8 : évaluation et comparaison des moteurs (`src/evaluate.py`)

```bash
python src/evaluate.py --backends mediapipe yolo --thr 70
```

Résultats dans `results/eval_per_video.csv` (détail) et `results/eval_summary.csv` (résumé).

| Métrique | Définition | Cible indicative |
|---|---|---|
| **MAE du comptage** | moyenne de \|reps prédites − reps réelles\| | < 1 |
| **Comptages exacts (%)** | part des vidéos comptées sans erreur | à maximiser |
| **Taux de détection (%)** | images où une personne est détectée | > 90 % |
| **FPS** | 1 000 / temps moyen d'inférence en ms | ≥ 20 pour du direct |
| **Précision / rappel / F1 « bad »** | détection de la mauvaise posture (classe « bad » = positive) | F1 le plus haut possible |

Rappel : sur les vidéos « bad », le **rappel** dit combien de mauvaises exécutions sont repérées ; la **précision** dit combien d'alertes sont justifiées. Les deux comptent : trop d'alertes dans les vidéos « good » rend le coach agaçant.

**À présenter** : un tableau MediaPipe vs YOLOv8-Pose (MAE, détection, FPS, F1), la courbe d'un squat (`plot_angles.py`) et une analyse des échecs (quelle vidéo est mal comptée, pourquoi : occultation, mauvais angle de caméra, vêtements amples).

---

## 11. Étape 9 (option avancée) : règles contre apprentissage (`src/train_classifier.py`)

On entraîne un Random Forest sur les caractéristiques de chaque répétition (angle minimal, inclinaison, durée) pour prédire bonne ou mauvaise posture, puis on compare aux règles :

```bash
python src/train_classifier.py --exercise squat
```

Point méthodologique important : le découpage apprentissage / test se fait **par vidéo** (`GroupKFold`). Si on séparait par répétition, des répétitions presque identiques de la même vidéo se retrouveraient des deux côtés et les scores seraient trop beaux (fuite de données). Cette remarque est exactement ce que demande le modèle de présentation (« éviter toute fuite de données »).

Interprétation honnête : avec peu de vidéos, les règles sont souvent aussi bonnes que le classifieur, et elles sont explicables. Dites-le.

---

## 12. Étape 10 : démonstration (partie 5)

- **Démo en direct** : `python src/run_video.py --source 0 --exercise squat --flip`. Prévoyez l'espace, la caméra de profil, un fond dégagé, la même lumière que pendant les tests. Faites un squat correct, puis un squat avec le dos penché ou peu profond.
- **Vidéo de secours (obligatoire)** : enregistrez la même démo avec l'enregistreur d'écran de votre ordinateur, ou lancez avec `--out results/demo.mp4`.
- **Application web** (option) : `streamlit run src/app_streamlit.py` (téléversement d'une vidéo, résultats et détail par répétition).

---

## 13. Les tests (`tests/`)

On ne peut pas tester le modèle de pose sans vidéo, mais on peut tester **toute la logique** avec des poses fabriquées par code :

| Test | Ce qu'il vérifie |
|---|---|
| `test_angle_basics`, `test_synthetic_pose_angles` | la formule des angles (90°, 180°, verticale) |
| `test_one_euro_reduces_noise` | le lissage réduit le bruit |
| `test_good_squats_are_counted_and_scored_high` | 5 squats corrects → 5 répétitions, scores > 85 |
| `test_shallow_squats_are_flagged` | squats peu profonds → comptés **et** signalés |
| `test_leaning_back_is_flagged` | dos penché → « Dos trop penche » |
| `test_counting_is_robust_to_noise` | bruit de ±2° → pas de double comptage |
| `test_low_visibility_frames_are_ignored` | articulation invisible → image ignorée |
| `test_pushups_counted_and_alignment_flagged` | pompes : comptage et alignement |
| `test_end_to_end`, `test_trace_and_plot` | chaîne complète (vidéo → analyse → vidéo annotée → courbe) |

```bash
pytest -q
```

C'est un vrai point fort pour une soutenance d'ingénieur : « notre logique est testée de façon automatique ».

---

## 14. Difficultés probables (à documenter en partie 6)

> Ne présentez que des difficultés que **vous avez vraiment rencontrées** : gardez le message d'erreur exact, une capture, vos hypothèses, la solution et la preuve de correction. Voici des candidates réalistes.

| # | Symptôme | Cause probable | Solution | Preuve à montrer |
|---|---|---|---|---|
| 1 | `AttributeError: module 'mediapipe' has no attribute 'solutions'` | version récente de MediaPipe sans l'ancienne API | `pip install mediapipe==0.10.14` | import qui fonctionne, `pip freeze` |
| 2 | Conflit NumPy / OpenCV / MediaPipe à l'installation | OpenCV récent exige NumPy 2, MediaPipe exige NumPy 1 | `numpy<2` + `opencv-python==4.9.0.80` | installation propre, 11 tests verts |
| 3 | Répétitions comptées en double | un seul seuil, bruit autour du seuil | deux seuils (hystérésis) + durée minimale + lissage One Euro | courbe d'angle avant et après, comptage exact |
| 4 | Squelette qui « saute » ou angles absurdes | articulation cachée ou peu fiable | ignorer l'image si la confiance < 0,5 ; choisir le côté le mieux visible | courbe plus stable |
| 5 | Mauvaise détection ou couleurs incorrectes | oubli de la conversion BGR → RGB | `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` | taux de détection avant et après |
| 6 | Texte à l'écran en « ??? » | `cv2.putText` ne gère pas les accents | messages sans accents (ou PIL) | capture de l'écran |
| 7 | Score faux selon la caméra | caméra de face ou inclinée, angles 2D déformés | consigne de placement de profil, vérification visuelle | comparaison face / profil |
| 8 | `st.video` ne lit pas la vidéo annotée | codec `mp4v` non lu par les navigateurs | ré-encoder en H.264 (`ffmpeg -i out.mp4 -vcodec libx264 out_h264.mp4`) | vidéo lisible dans l'application |
| 9 | Webcam introuvable | mauvais indice de caméra, accès refusé par le système | essayer `--source 1`, autoriser la caméra dans le système | fenêtre ouverte |
| 10 | Surapprentissage du classifieur | découpage par répétition | `GroupKFold` par vidéo | scores avant et après |

---

## 15. Planning sur 14 jours

| Jours | Tâches |
|---|---|
| 1 – 2 | installation, test de la webcam (étape 1), dépôt GitHub |
| 3 – 4 | angles, lissage, tests unitaires ; premiers squats comptés en direct |
| 5 – 6 | score de posture, affichage, calibration des seuils avec `plot_angles.py` |
| 7 – 8 | pompes ; enregistrement du dataset (40 vidéos au total) |
| 9 – 10 | évaluation, comparaison MediaPipe / YOLOv8-Pose, tableau de résultats |
| 11 | option : classifieur, application Streamlit |
| 12 | analyse des échecs, relevé de **deux difficultés réelles** (log, capture, solution) |
| 13 | vidéo de secours, README final, `pip freeze`, commit à citer |
| 14 | présentation, répétition à voix haute (13 à 15 minutes), questions croisées |

---

## 16. Lien avec la présentation (16 diapositives du modèle)

| Diapositive | Contenu pour FormCoach |
|---|---|
| Problème | entrée : vidéo de profil ; sortie : keypoints, répétitions, score |
| Intérêt / difficultés | sport sans coach, risque de blessure ; occultation, caméra, bruit |
| Objectifs mesurables | MAE du comptage < 1 ; F1 « bad » ≥ 0,8 ; ≥ 20 FPS (à ajuster selon vos mesures) |
| Principe et architecture | schéma du pipeline ci-dessus ; dimensions : image 3×H×W, 33 × (x, y, z, visibilité) pour MediaPipe, 17 × (x, y, confiance) pour YOLOv8-Pose, 13 points retenus |
| Choix et apports | règles explicables, hystérésis, comparaison de deux moteurs, classifieur en option |
| Dataset | vos vidéos : nombre, personnes, protocole, licence et consentement |
| Résultats | tableau comparatif, courbe d'angles, image avant / après, échecs |
| Démo | direct + vidéo de secours |
| Difficultés | deux lignes du tableau de l'étape 14 que **vous** avez vécues |
| Conclusion | objectifs atteints ou non avec les chiffres ; limites : 2D, une seule personne, caméra de profil ; perspectives : estimation 3D, vue de face (valgus du genou), plus d'exercices |

**Limites à annoncer honnêtement** : mesures 2D (profil obligatoire), une seule personne, seuils généraux non adaptés à chaque morphologie, pas un outil médical.

---

## 17. Pistes d'amélioration (si vous avez du temps)

- **Vue de face** : détecter les genoux qui rentrent vers l'intérieur (valgus) en comparant la distance genoux / chevilles.
- **Rythme** : durée de descente et de remontée (contrôle du mouvement).
- **Autres exercices** : fentes, planche, développé d'épaules.
- **Retour vocal** : lecture à voix haute des conseils (`pyttsx3`).
- **Rapport de séance** : export CSV et graphique des scores par répétition.
- **Robustesse** : tester sous différentes lumières, avec des vêtements amples, à distance variable.
