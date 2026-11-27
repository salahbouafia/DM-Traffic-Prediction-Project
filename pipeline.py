"""Backend for the Streamlit interface.

Chain (same as the notebook's demo): 2 photos -> CNN (YOLOv8) counts vehicles
-> LSTM forecasts the hourly flow -> Random Forest sets the traffic-light plan.
"""
import json
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.ensemble import RandomForestRegressor
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS, RESULTS = ROOT / "models", ROOT / "results"
TRAFFIC_CSV = ROOT / "data" / "Traffic Prediction Dataset" / "traffic.csv"
LABELS_DIR = ROOT / "data" / "Traffic Vehicles Dataset" / "labels"
RF_PATH = MODELS / "rf_feux.joblib"

# constants copied from the notebook
LOOKBACK, HIDDEN, LAYERS, DROPOUT = 48, 128, 2, 0.2
PCU = {"car": 1.0, "two wheeler": 0.5, "auto": 0.8, "bus": 3.0, "truck": 3.0}
SAT_FLOW, LOST_PER_PHASE, N_PHASES = 1800.0, 4.0, 2
CYCLE_MIN, CYCLE_MAX, GREEN_MIN, FIXED_CYCLE = 40.0, 150.0, 10.0, 90.0
LOST = N_PHASES * LOST_PER_PHASE
RF_FEATURES = ["veh_main", "veh_cross", "heavy_main", "twow_main", "heavy_cross", "twow_cross",
               "ratio_main", "hour_sin", "hour_cos", "dow", "weekend"]


class TrafficLSTM(nn.Module):
    def __init__(self, n_feat, n_static):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, HIDDEN, LAYERS, batch_first=True, dropout=DROPOUT)
        self.head = nn.Sequential(nn.Linear(HIDDEN + n_static, 64), nn.ReLU(),
                                  nn.Dropout(DROPOUT), nn.Linear(64, 1))

    def forward(self, x, s):
        out, _ = self.lstm(x)
        return self.head(torch.cat([out[:, -1], s], 1)).squeeze(1)


def calendar(idx):
    h, d = idx.hour.values, idx.dayofweek.values
    return np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), np.sin(2 * np.pi * d / 7),
                     np.cos(2 * np.pi * d / 7), (d >= 5).astype(float)], 1)


def build_features(vm, vc, hv_m, tw_m, hv_c, tw_c, times):
    t = pd.DatetimeIndex(times)
    vm, vc = np.asarray(vm, float), np.asarray(vc, float)
    return pd.DataFrame({"veh_main": vm, "veh_cross": vc, "heavy_main": hv_m, "twow_main": tw_m,
                         "heavy_cross": hv_c, "twow_cross": tw_c,
                         "ratio_main": vm / np.maximum(vm + vc, 1e-6),
                         "hour_sin": np.sin(2 * np.pi * t.hour / 24), "hour_cos": np.cos(2 * np.pi * t.hour / 24),
                         "dow": t.dayofweek, "weekend": (t.dayofweek >= 5).astype(int)})[RF_FEATURES]


def webster_plan(q_pcu):
    q = np.atleast_2d(q_pcu).astype(float)
    y = q / SAT_FLOW
    cycle = np.clip((1.5 * LOST + 5) / (1 - np.clip(y.sum(1), 0.05, 0.90)), CYCLE_MIN, CYCLE_MAX)
    share = y / np.maximum(y.sum(1, keepdims=True), 1e-9)
    return cycle, GREEN_MIN + (cycle - LOST - N_PHASES * GREEN_MIN)[:, None] * share


def mean_delay(q_pcu, cycle, green, Tp=1.0):
    """Average delay in s/vehicle (Webster / HCM)."""
    q = np.atleast_2d(q_pcu).astype(float)
    cycle = np.asarray(cycle, float).reshape(-1, 1)
    lam = np.asarray(green, float).reshape(q.shape) / cycle
    cap = np.maximum(SAT_FLOW * lam, 1e-6)
    x = q / cap
    d = 0.5 * cycle * (1 - lam) ** 2 / (1 - np.minimum(x, 1) * lam) \
        + 900 * Tp * ((x - 1) + np.sqrt((x - 1) ** 2 + 4 * x / (cap * Tp)))
    return float(((d * q).sum(1) / np.maximum(q.sum(1), 1e-6))[0])


class Pipeline:
    def __init__(self):
        self.yolo = YOLO(str(MODELS / "cnn_yolo_best.pt"))
        self.names = self.yolo.names
        self.vehicle_ids = [i for i, n in self.names.items() if "plate" not in n.lower()]
        cf = MODELS / "cnn_conf.json"
        self.conf = json.load(open(cf))["conf"] if cf.exists() else 0.4
        try:
            self.imgsz = int(self.yolo.ckpt["train_args"]["imgsz"])
        except Exception:
            self.imgsz = 640

        meta = json.load(open(MODELS / "rnn_meta.json"))
        self.junctions = meta["junctions"]
        self.lstm = TrafficLSTM(meta["n_feat"], meta["n_static"])
        self.lstm.load_state_dict(torch.load(MODELS / "rnn_lstm.pt", map_location="cpu"))
        self.lstm.eval()

        d = pd.read_csv(TRAFFIC_CSV, parse_dates=["DateTime"]).sort_values(["Junction", "DateTime"])
        self.series = {}
        for j, g in d.groupby("Junction"):
            s = g.set_index("DateTime")["Vehicles"].astype(float)
            self.series[j] = s[~s.index.duplicated()].asfreq("h").interpolate().bfill()
        self.wide = d.pivot_table(index="DateTime", columns="Junction", values="Vehicles")
        self.last_time = d.DateTime.max()
        self.first_time = d.DateTime.min() + pd.Timedelta(hours=LOOKBACK)
        self._rf = None

    # ---------------- CNN
    def detect(self, img):
        r = self.yolo.predict(img, conf=self.conf, classes=self.vehicle_ids, imgsz=self.imgsz, verbose=False)[0]
        cls = [self.names[int(c)].lower() for c in r.boxes.cls.tolist()]
        n = max(len(cls), 1)
        return {"image": Image.fromarray(r.plot()[..., ::-1]), "count": len(cls),
                "by_class": Counter(cls),
                "heavy": sum(c in ("bus", "truck") for c in cls) / n,
                "two_wheel": sum("two" in c for c in cls) / n,
                "pcu": sum(PCU.get(c, 1.0) for c in cls) / n}

    # ---------------- LSTM
    def valid_range(self, *junctions):
        """(earliest, latest) forecast time for which every given junction has 48 h of history."""
        first = max(self.series[j].index.min() for j in junctions) + pd.Timedelta(hours=LOOKBACK)
        return first, self.last_time

    def forecast(self, junction, when):
        s = self.series[junction]
        s = s[s.index < when].iloc[-LOOKBACK:]
        m = s.values.mean() + 1e-6
        x = np.column_stack([s.values / m, calendar(s.index)])[None].astype(np.float32)
        st = np.concatenate([calendar(pd.DatetimeIndex([when]))[0],
                             np.eye(len(self.junctions))[self.junctions.index(junction)]])[None].astype(np.float32)
        with torch.no_grad():
            return float(self.lstm(torch.tensor(x), torch.tensor(st))) * m, s

    def pair_scale(self, a, b, y_peak=0.85, mean_pcu=1.0):
        w = self.wide[[a, b]].dropna()
        return y_peak * SAT_FLOW / (np.quantile(w[a] + w[b], 0.95) * mean_pcu)

    # ---------------- Random Forest (trained once, then cached on disk)
    def rf(self):
        if self._rf is None:
            self._rf = joblib.load(RF_PATH) if RF_PATH.exists() else self._train_rf()
        return self._rf

    def base_pcu(self):
        if not hasattr(self, "_base_pcu"):
            self._base_pcu = float(sum(f * PCU.get(k, 1.0) for k, f in self._composition().items()))
        return self._base_pcu

    def _composition(self):
        cnt = Counter()
        for f in LABELS_DIR.glob("*/*.txt"):
            cnt.update(int(float(l.split()[0])) for l in open(f) if l.strip())
        c = {self.names[k].lower(): v for k, v in cnt.items() if k in self.vehicle_ids}
        tot = sum(c.values())
        return {k: v / tot for k, v in c.items()}

    def _train_rf(self):
        base = self._composition()
        keys = list(base)
        pcu_of = np.array([PCU.get(k, 1.0) for k in keys])
        mean_pcu = float(sum(base[k] * PCU.get(k, 1.0) for k in keys))
        rng = np.random.default_rng(42)

        def sample(n):
            fr = rng.dirichlet(np.array([base[k] for k in keys]) * 60 + 0.05, size=n)
            heavy = fr[:, [i for i, k in enumerate(keys) if k in ("bus", "truck")]].sum(1)
            tw = fr[:, [i for i, k in enumerate(keys) if "two" in k]].sum(1)
            return fr @ pcu_of, heavy, tw

        parts = []
        for a, b in [(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (4, 1), (1, 4), (4, 2), (2, 4)]:
            w = self.wide[[a, b]].dropna()
            sc = self.pair_scale(a, b, mean_pcu=mean_pcu)
            vm, vc = w[a].values * sc, w[b].values * sc
            pm, hm, tm = sample(len(w))
            pc, hc, tc = sample(len(w))
            X = build_features(vm, vc, hm, tm, hc, tc, w.index)
            cyc, g = webster_plan(np.column_stack([vm * pm, vc * pc]))
            X["cycle"], X["green_main"] = cyc, g[:, 0]
            parts.append(X)
        data = pd.concat(parts, ignore_index=True)
        rf = RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_leaf=2,
                                   n_jobs=-1, random_state=42)
        rf.fit(data[RF_FEATURES], data[["cycle", "green_main"]])
        joblib.dump(rf, RF_PATH, compress=3)
        return rf

    # ---------------- full chain
    def run(self, img_main, img_cross, j_main, j_cross, when=None):
        try:
            when = pd.Timestamp(when) if when else self.last_time
        except (ValueError, TypeError):
            raise ValueError(f"Heure invalide : « {when} ». Format attendu : AAAA-MM-JJ HH:MM")
        lo, hi = self.valid_range(j_main, j_cross)
        if not lo <= when <= hi:
            raise ValueError(f"Heure hors plage pour les carrefours {j_main} et {j_cross} : "
                             f"choisissez entre {lo:%Y-%m-%d %H:%M} et {hi:%Y-%m-%d %H:%M}.")
        cm, cc = self.detect(img_main), self.detect(img_cross)
        sc = self.pair_scale(j_main, j_cross, mean_pcu=self.base_pcu())   # same scaling as the RF training
        fm, hist_m = self.forecast(j_main, when)
        fc, hist_c = self.forecast(j_cross, when)
        q_m, q_c = fm * sc, fc * sc
        cycle, g_main = self.rf().predict(build_features([q_m], [q_c], [cm["heavy"]], [cm["two_wheel"]],
                                                         [cc["heavy"]], [cc["two_wheel"]], [when]))[0]
        g_main = float(np.clip(g_main, GREEN_MIN, cycle - LOST - GREEN_MIN))
        g_cross = float(cycle - LOST - g_main)
        q_pcu = np.array([q_m, q_c]) * self.base_pcu()   # flow in passenger-car units
        fixed_g = (FIXED_CYCLE - LOST) / 2
        delay_fixed = mean_delay(q_pcu, FIXED_CYCLE, [fixed_g, fixed_g])
        delay_ai = mean_delay(q_pcu, cycle, [g_main, g_cross])

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=False)
        for a, s, f, j in [(ax[0], hist_m, fm, j_main), (ax[1], hist_c, fc, j_cross)]:
            a.plot(s.index, s.values, color="#7c3aed", label="historique 48 h")
            a.scatter([when], [f], color="#ef4444", zorder=3, label=f"prévision : {f:.0f} véh/h")
            a.set_title(f"Carrefour {j} — LSTM"); a.legend(fontsize=8); a.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        plt.close(fig)

        return {"main": cm, "cross": cc, "when": when, "forecast_main": fm, "forecast_cross": fc,
                "flow_main": q_m, "flow_cross": q_c, "cycle": float(cycle), "green_main": g_main,
                "green_cross": g_cross, "delay_fixed": delay_fixed, "delay_ai": delay_ai, "figure": fig}

    def summary_md(self, r):
        change = 100 * (r["delay_ai"] / max(r["delay_fixed"], 1e-6) - 1)
        def classes(c):
            return ", ".join(f"{k} : {v}" for k, v in c["by_class"].most_common()) or "—"
        return (
            f"### 1. CNN (YOLOv8) — comptage\n"
            f"- **Axe principal : {r['main']['count']} véhicules** ({classes(r['main'])}) — poids lourds {r['main']['heavy']:.0%}\n"
            f"- **Axe secondaire : {r['cross']['count']} véhicules** ({classes(r['cross'])}) — poids lourds {r['cross']['heavy']:.0%}\n\n"
            f"### 2. RNN (LSTM) — débit prévu pour {r['when']:%Y-%m-%d %H:%M}\n"
            f"- Axe principal : **{r['forecast_main']:.0f}** véh/h du dataset ({r['flow_main']:.0f} véh/h par voie)\n"
            f"- Axe secondaire : **{r['forecast_cross']:.0f}** véh/h du dataset ({r['flow_cross']:.0f} véh/h par voie)\n\n"
            f"### 3. Random Forest — plan de feux\n"
            f"- Cycle : **{r['cycle']:.0f} s**\n"
            f"- Vert axe principal : **{r['green_main']:.0f} s** | vert axe secondaire : **{r['green_cross']:.0f} s**\n\n"
            f"### 4. Temps d'attente estimé\n"
            f"- Plan fixe (90 s, 50/50) : {r['delay_fixed']:.1f} s/véhicule\n"
            f"- Plan adaptatif (IA) : {r['delay_ai']:.1f} s/véhicule ({change:+.0f} % vs plan fixe)")


def results_gallery():
    """(path, caption) for the saved result figures of the notebook."""
    caps = {"00_eda_traffic": "Analyse des données de trafic", "01_cnn_comptage": "CNN — comptage",
            "02_rnn_predictions": "RNN — prédictions", "03_rf_resultats": "Random Forest — résultats",
            "04_simulation": "Simulation du temps d'attente", "05_demo": "Démo sur deux images"}
    return [(p, caps.get(p.stem, p.stem)) for p in sorted(RESULTS.glob("*.png")) + [RESULTS / "05_demo.jpg"]
            if p.exists()]


def metrics_md():
    out = []
    for f, t in [("01_cnn_metrics.json", "CNN"), ("02_rnn_metrics.json", "RNN"), ("03_rf_metrics.json", "Random Forest")]:
        p = RESULTS / f
        if p.exists():
            m = json.load(open(p))
            if t == "RNN":
                m = m["global"]
            out.append(f"**{t}** — " + ", ".join(f"{k} = {v:.3f}" for k, v in m.items() if isinstance(v, float)
                                                  ) if t != "Random Forest" else
                       f"**{t}** — " + " | ".join(f"{k}: R² {v['R2']:.3f}, MAE {v['MAE_s']:.2f} s" for k, v in m.items()))
    return "\n\n".join(out)
