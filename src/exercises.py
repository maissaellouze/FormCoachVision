"""Analyse d'un exercice : mesure des angles, comptage des repetitions, score de posture.

Principe : une repetition commence quand l'angle principal passe sous `start_below`
et se termine quand il remonte au-dessus de `end_above` (deux seuils = hysteresis,
ce qui evite les doubles comptages dus au bruit).
Pendant la repetition on retient le pire angle atteint (min ou max), puis on note la rep.
Camera de PROFIL obligatoire.
"""
from dataclasses import dataclass

import numpy as np

from geometry import angle, angle_to_vertical
from smoothing import OneEuro


def clip01(x):
    return float(np.clip(x, 0.0, 1.0))


@dataclass
class ExerciseCfg:
    name: str
    primary: str          # angle utilise pour compter
    start_below: float    # debut de rep : angle principal < seuil
    end_above: float      # fin de rep : angle principal > seuil
    joints: tuple         # articulations necessaires (cote gauche ou droit)
    min_rep_s: float = 0.6  # duree minimale d'une rep (filtre le bruit)


SQUAT = ExerciseCfg("squat", "knee", 140, 160, ("shoulder", "hip", "knee", "ankle"))
PUSHUP = ExerciseCfg("pushup", "elbow", 140, 155, ("shoulder", "elbow", "wrist", "hip", "ankle"))


class RepAnalyzer:
    # metrique -> fonction d'agregation sur la repetition (pire valeur)
    AGG = {}

    def __init__(self, cfg, min_vis=0.5):
        self.cfg, self.min_vis = cfg, min_vis
        self.filters = {}
        self.side = None
        self.reps = []          # liste de dicts (une par repetition terminee)
        self.in_rep = False
        self.agg = {}
        self.t0 = 0.0
        self.last = None        # derniere mesure lissee

    # ---- a redefinir par exercice -------------------------------------------------
    def measure(self, p):
        raise NotImplementedError

    def score(self, agg):
        raise NotImplementedError

    def live(self, m):
        """Score instantane (0-100) de la posture + messages."""
        raise NotImplementedError

    # ---- logique commune ----------------------------------------------------------
    def _choose_side(self, kps):
        def vis(side):
            return np.mean([kps[f"{side}_{j}"][2] for j in self.cfg.joints])
        left, right = vis("l"), vis("r")
        if self.side is None:
            self.side = "l" if left >= right else "r"
        elif self.side == "l" and right > left + 0.15:   # on ne change de cote
            self.side, self.filters = "r", {}            # que si l'autre est nettement meilleur
        elif self.side == "r" and left > right + 0.15:
            self.side, self.filters = "l", {}
        return self.side

    def _smooth(self, m, t):
        out = {}
        for k, v in m.items():
            f = self.filters.setdefault(k, OneEuro())
            out[k] = f(v, t)
        return out

    def update(self, kps, t):
        """kps : dict du backend (ou None). t : temps en secondes. Retourne un dict resultat."""
        if kps is None:
            return self._result(False)
        side = self._choose_side(kps)
        names = {j: f"{side}_{j}" for j in self.cfg.joints}
        if min(kps[n][2] for n in names.values()) < self.min_vis:
            return self._result(False)          # articulation peu fiable : on ignore l'image
        p = {j: np.array(kps[n][:2]) for j, n in names.items()}
        m = self._smooth(self.measure(p), t)
        self.last = m
        v = m[self.cfg.primary]
        if not self.in_rep and v < self.cfg.start_below:
            self.in_rep, self.t0 = True, t
            self.agg = dict(m)
        elif self.in_rep:
            for k, fn in self.AGG.items():
                self.agg[k] = fn(self.agg[k], m[k])
            if v > self.cfg.end_above:
                self.in_rep = False
                if t - self.t0 >= self.cfg.min_rep_s:
                    self._close_rep(t)
        return self._result(True)

    def _close_rep(self, t):
        sc, comps, fb = self.score(self.agg)
        rep = {"index": len(self.reps) + 1, "t_start": round(self.t0, 2), "t_end": round(t, 2),
               "duration": round(t - self.t0, 2), **{k: round(self.agg[k], 1) for k in self.AGG},
               "score": round(sc, 1), "feedback": fb, **{f"c_{k}": round(v, 2) for k, v in comps.items()}}
        self.reps.append(rep)

    def _result(self, valid):
        live_score, live_fb = (self.live(self.last) if self.last else (0.0, []))
        return {"valid": valid, "side": self.side, "metrics": self.last, "in_rep": self.in_rep,
                "reps": len(self.reps), "live_score": live_score, "live_feedback": live_fb,
                "last_rep": self.reps[-1] if self.reps else None}


class SquatAnalyzer(RepAnalyzer):
    AGG = {"knee": min, "lean": max}

    def __init__(self, **kw):
        super().__init__(SQUAT, **kw)

    def measure(self, p):
        return {"knee": angle(p["hip"], p["knee"], p["ankle"]),          # 180 = jambe tendue
                "lean": angle_to_vertical(p["hip"], p["shoulder"])}      # 0 = dos vertical

    def score(self, a):
        depth = clip01((130 - a["knee"]) / (130 - 95))   # genou <= 95 deg : profondeur parfaite
        back = clip01((70 - a["lean"]) / (70 - 45))      # inclinaison <= 45 deg : dos correct
        fb = []
        if depth < 0.7:
            fb.append("Descends plus bas")
        if back < 0.7:
            fb.append("Dos trop penche")
        return 100 * (0.6 * depth + 0.4 * back), {"depth": depth, "back": back}, fb

    def live(self, m):
        back = clip01((70 - m["lean"]) / (70 - 45))
        return 100 * back, (["Dos trop penche"] if back < 0.7 else [])


class PushupAnalyzer(RepAnalyzer):
    AGG = {"elbow": min, "body": min}

    def __init__(self, **kw):
        super().__init__(PUSHUP, **kw)

    def measure(self, p):
        return {"elbow": angle(p["shoulder"], p["elbow"], p["wrist"]),   # 180 = bras tendus
                "body": angle(p["shoulder"], p["hip"], p["ankle"])}      # 180 = corps aligne

    def score(self, a):
        depth = clip01((120 - a["elbow"]) / 30)          # coude <= 90 deg : amplitude parfaite
        align = clip01((a["body"] - 150) / 20)           # >= 170 deg : corps bien gaine
        fb = []
        if depth < 0.7:
            fb.append("Descends plus (coudes a 90)")
        if align < 0.7:
            fb.append("Aligne le bassin")
        return 100 * (0.5 * depth + 0.5 * align), {"depth": depth, "align": align}, fb

    def live(self, m):
        align = clip01((m["body"] - 150) / 20)
        return 100 * align, (["Aligne le bassin"] if align < 0.7 else [])


def make_analyzer(exercise, **kw):
    return {"squat": SquatAnalyzer, "pushup": PushupAnalyzer}[exercise](**kw)
