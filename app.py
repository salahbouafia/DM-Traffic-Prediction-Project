"""Simple interface: choose an image -> CNN (YOLOv8) detects vehicles -> shows boxes + count."""
import json
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "cnn_yolo_best.pt"
CONF_PATH = ROOT / "models" / "cnn_conf.json"
MAX_W, MAX_H = 860, 580

# palette
BG, PANEL, FG, MUTED, ACCENT = "#1e1f26", "#2a2c36", "#f1f1f4", "#9a9cab", "#4f8cff"
FONT = "Segoe UI"

model = YOLO(str(MODEL_PATH))
conf = json.load(open(CONF_PATH))["conf"] if CONF_PATH.exists() else 0.4
try:
    imgsz = int(model.ckpt["train_args"]["imgsz"])
except Exception:
    imgsz = 640
names = model.names
vehicle_ids = [i for i, n in names.items() if "plate" not in n.lower()]


def detect(path):
    r = model.predict(path, conf=conf, classes=vehicle_ids, imgsz=imgsz, verbose=False)[0]
    counts = Counter(names[int(c)] for c in r.boxes.cls.tolist())
    img = Image.fromarray(r.plot()[..., ::-1])  # BGR -> RGB
    return img, len(r.boxes), counts


def open_image():
    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")])
    if not path:
        return
    status.config(text="Analyse en cours...")
    root.update_idletasks()
    try:
        img, total, counts = detect(path)
    except Exception as e:
        messagebox.showerror("Erreur", str(e))
        status.config(text="Erreur")
        return
    img.thumbnail((MAX_W, MAX_H))
    photo = ImageTk.PhotoImage(img)
    canvas.config(image=photo, text="", width=0, height=0)
    canvas.image = photo  # keep a reference

    big.config(text=str(total))
    big_label.config(text="véhicule détecté" if total == 1 else "véhicules détectés")
    for w in rows.winfo_children():
        w.destroy()
    if not counts:
        tk.Label(rows, text="Aucun véhicule trouvé", bg=PANEL, fg=MUTED, font=(FONT, 11)).pack(anchor="w")
    for name, c in counts.most_common():
        row = tk.Frame(rows, bg=PANEL)
        row.pack(fill="x", pady=3)
        tk.Label(row, text=name, bg=PANEL, fg=FG, font=(FONT, 12)).pack(side="left")
        tk.Label(row, text=str(c), bg=ACCENT, fg="white", font=(FONT, 11, "bold"),
                 padx=10, pady=1).pack(side="right")
    status.config(text=f"{Path(path).name}  •  seuil de confiance {conf}")


root = tk.Tk()
root.title("Détection de véhicules — CNN YOLOv8")
root.configure(bg=BG)

tk.Label(root, text="Détection de véhicules", bg=BG, fg=FG, font=(FONT, 20, "bold")).pack(pady=(16, 0))
tk.Label(root, text="Chargez une image de carrefour : le CNN compte les véhicules",
         bg=BG, fg=MUTED, font=(FONT, 10)).pack(pady=(0, 10))

tk.Button(root, text="📂  Choisir une image", command=open_image, bg=ACCENT, fg="white",
          activebackground="#3a73e0", activeforeground="white", relief="flat", bd=0,
          font=(FONT, 12, "bold"), padx=22, pady=8, cursor="hand2").pack(pady=(0, 12))

body = tk.Frame(root, bg=BG)
body.pack(padx=18, pady=(0, 6))

canvas = tk.Label(body, text="Aucune image\n\nCliquez sur « Choisir une image »", bg=PANEL, fg=MUTED,
                  font=(FONT, 12), width=70, height=24)
canvas.pack(side="left")

side = tk.Frame(body, bg=PANEL, width=240, padx=20, pady=20)
side.pack(side="left", fill="y", padx=(14, 0))
side.pack_propagate(False)
tk.Label(side, text="RÉSULTAT", bg=PANEL, fg=MUTED, font=(FONT, 9, "bold")).pack(anchor="w")
big = tk.Label(side, text="–", bg=PANEL, fg=ACCENT, font=(FONT, 64, "bold"))
big.pack(anchor="w")
big_label = tk.Label(side, text="véhicules détectés", bg=PANEL, fg=FG, font=(FONT, 12))
big_label.pack(anchor="w", pady=(0, 16))
tk.Label(side, text="PAR TYPE", bg=PANEL, fg=MUTED, font=(FONT, 9, "bold")).pack(anchor="w", pady=(0, 4))
rows = tk.Frame(side, bg=PANEL)
rows.pack(fill="x")

status = tk.Label(root, text="Prêt", bg=BG, fg=MUTED, font=(FONT, 9), anchor="w")
status.pack(fill="x", padx=18, pady=(4, 10))
root.mainloop()
