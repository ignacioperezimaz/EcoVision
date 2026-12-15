"""
EcoVisión — interfaz web del proyecto "Reciclaje en clase" (RF-DETR).

Arrancar:   python app.py
Abrir:      http://localhost:5000
"""
import os
import threading
import time
from time import monotonic

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageOps

import config
from contador import ANCHO_PROCESO, SesionContador, validar

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(BASE, "static", "ejemplos")


# ---------------------------------------------------------------- modelo
def load_model():
    import rfdetr
    classes = {
        "nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
        "base": "RFDETRBase", "large": "RFDETRLarge",
    }
    cls = getattr(rfdetr, classes[config.MODEL_SIZE])
    path = os.path.join(BASE, config.MODEL_PATH)
    if not os.path.exists(path):   # si no está con ese nombre, coge cualquier .pt de la carpeta
        pts = sorted(f for f in os.listdir(BASE) if f.endswith(".pt"))
        if not pts:
            raise SystemExit(f"[x] No encuentro el modelo. Copiad vuestro weights.pt a {BASE}")
        path = os.path.join(BASE, pts[0])
    print(f"[*] Cargando RF-DETR {config.MODEL_SIZE} desde {os.path.basename(path)} …")
    global MODEL_FILE
    MODEL_FILE = os.path.basename(path)
    m = cls(pretrain_weights=path, num_classes=len(config.CLASS_NAMES) - 1)
    try:
        m.optimize_for_inference()   # más rápido; si falla, se usa sin optimizar
    except Exception:
        pass
    return m


MODEL_FILE = config.MODEL_PATH
model = load_model()
lock = threading.Lock()   # el modelo no es thread-safe


def class_name(cid: int) -> str:
    return config.CLASS_NAMES[cid] if 0 <= cid < len(config.CLASS_NAMES) else f"clase_{cid}"


# ---------------------------------------------------------------- lógica de papeleras
def overlap(item, bin_box):
    """Fracción de la caja del residuo que cae dentro de la caja de la papelera."""
    ax1, ay1, ax2, ay2 = item
    bx1, by1, bx2, by2 = bin_box
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    area = max(1e-9, (ax2 - ax1) * (ay2 - ay1))
    return iw * ih / area


def assign_bin(item, bins):
    """En modo automático: ¿en qué papelera está este residuo?"""
    if not bins:
        return None, "sin papelera"
    best = max(bins, key=lambda b: overlap(item["box"], b["box"]))
    if overlap(item["box"], best["box"]) >= config.MIN_OVERLAP:
        return best["bin"], "dentro"
    if len(bins) == 1:
        return bins[0]["bin"], "única papelera"
    cx, cy = (item["box"][0] + item["box"][2]) / 2, (item["box"][1] + item["box"][3]) / 2
    near = min(bins, key=lambda b: ((b["box"][0] + b["box"][2]) / 2 - cx) ** 2 + ((b["box"][1] + b["box"][3]) / 2 - cy) ** 2)
    return near["bin"], "más cercana"


# ---------------------------------------------------------------- rutas
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/info")
def info():
    classes = []
    for cid, name in enumerate(config.CLASS_NAMES):
        if cid == 0:
            continue
        if name in config.BIN_CLASSES:
            kind, b = "papelera", config.BIN_CLASSES[name]
        else:
            kind, b = ("residuo", config.CLASS_TO_BIN[name]) if name in config.CLASS_TO_BIN else ("desconocido", None)
        classes.append({"id": cid, "name": name, "kind": kind, "bin": b})
    examples = sorted(f for f in os.listdir(EXAMPLES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))) \
        if os.path.isdir(EXAMPLES_DIR) else []
    return jsonify({
        "model": f"RF-DETR {config.MODEL_SIZE} · {MODEL_FILE}",
        "bins": config.BINS,
        "classes": classes,
        "default_conf": config.DEFAULT_CONF,
        "examples": [f"/static/ejemplos/{f}" for f in examples],
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Falta la imagen"}), 400
    try:
        img = ImageOps.exif_transpose(Image.open(request.files["image"].stream)).convert("RGB")
    except Exception:
        return jsonify({"error": "No se pudo leer la imagen"}), 400

    selected = request.form.get("bin", "auto")
    conf = float(request.form.get("conf", config.DEFAULT_CONF))
    w, h = img.size

    t0 = time.perf_counter()
    with lock:
        det = model.predict(img, threshold=conf)
    ms = (time.perf_counter() - t0) * 1000

    items, bins = [], []
    for (x1, y1, x2, y2), cid, c in zip(det.xyxy, det.class_id, det.confidence):
        name = class_name(int(cid))
        d = {"name": name, "conf": round(float(c), 3),
             "box": [float(x1) / w, float(y1) / h, float(x2) / w, float(y2) / h]}
        if name in config.BIN_CLASSES:
            d["bin"] = config.BIN_CLASSES[name]
            bins.append(d)
        elif int(cid) != 0:
            d["expected_bin"] = config.CLASS_TO_BIN.get(name)
            items.append(d)

    for d in items:
        if selected in config.BINS:
            d["in_bin"], d["in_bin_source"] = selected, "manual"
        else:
            d["in_bin"], d["in_bin_source"] = assign_bin(d, bins)
        if d["expected_bin"] is None or d["in_bin"] is None:
            d["correct"] = None
        else:
            d["correct"] = d["expected_bin"] == d["in_bin"]

    return jsonify({
        "width": w, "height": h, "ms": round(ms, 1),
        "mode": "manual" if selected in config.BINS else "auto",
        "selected_bin": selected if selected in config.BINS else None,
        "items": items,
        "bins": bins,
        "summary": {
            "total": len(items),
            "correct": sum(d["correct"] is True for d in items),
            "wrong": sum(d["correct"] is False for d in items),
            "unknown": sum(d["correct"] is None for d in items),
            "bins": len(bins),
        },
    })


# ================================================================ contador de dos líneas
sesiones = {}


def sesion_actual():
    sid = request.values.get("id") or (request.get_json(silent=True) or {}).get("id")
    if sid not in sesiones:
        return None
    return sesiones[sid]


@app.route("/api/contador/sesion", methods=["POST"])
def contador_sesion():
    s = SesionContador(os.path.join(BASE, "registros"))
    sesiones[s.id] = s
    return jsonify({"id": s.id, "ancho_proceso": ANCHO_PROCESO, **s.estado()})


@app.route("/api/contador/lineas", methods=["POST"])
def contador_lineas():
    s = sesion_actual()
    if s is None:
        return jsonify({"error": "Sesión no encontrada"}), 404
    try:
        s.poner_lineas(request.get_json()["puntos"])
    except (ValueError, KeyError, TypeError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(s.estado())


@app.route("/api/contador/reiniciar", methods=["POST"])
def contador_reiniciar():
    s = sesion_actual()
    if s is None:
        return jsonify({"error": "Sesión no encontrada"}), 404
    s.reiniciar()
    return jsonify(s.estado())


@app.route("/api/contador/frame", methods=["POST"])
def contador_frame():
    s = sesion_actual()
    if s is None:
        return jsonify({"error": "Sesión no encontrada"}), 404
    try:
        separacion = int(request.form.get("separacion", 30))
        umbral = float(request.form.get("umbral", 0.50))
        mantener = float(request.form.get("mantener", 0.35))
        validar(separacion, umbral, mantener)
        img = Image.open(request.files["image"].stream).convert("RGB")
    except (ValueError, KeyError) as e:
        return jsonify({"error": str(e)}), 400

    instante = monotonic()
    w, h = img.size
    dets, eventos, ms = [], [], 0.0
    if len(s.lineas) == 3:   # como el script: no detecta hasta tener las 3 líneas
        t0 = time.perf_counter()
        with lock:
            det = model.predict(img, threshold=mantener)
        ms = (time.perf_counter() - t0) * 1000
        crudas = [(*map(float, caja), int(cid), float(c))
                  for caja, cid, c in zip(det.xyxy, det.class_id, det.confidence)]
        with s.lock:
            eventos = s.procesar(crudas, instante, separacion, umbral)
        dets = [{"name": class_name(cid), "conf": round(c, 3), "fuerte": c >= umbral,
                 "box": [x1 / w, y1 / h, x2 / w, y2 / h]} for x1, y1, x2, y2, cid, c in crudas]
    return jsonify({"ms": round(ms, 1), "detecciones": dets, "eventos": eventos, **s.estado()})


@app.route("/api/contador/csv/<sid>")
def contador_csv(sid):
    s = sesiones.get(sid)
    if s is None:
        return "Sesión no encontrada", 404
    s.archivo.flush()
    return send_file(s.ruta, as_attachment=True, download_name=os.path.basename(s.ruta))


def puerto_libre():
    """Windows suele tener puertos reservados (5000, 8080…): busca uno que se pueda usar."""
    import socket
    for p in [8501, 3000, 5050, 7860, 8888, 9000, 0]:   # 0 = cualquiera libre
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", p))
                return sock.getsockname()[1]
        except OSError:
            continue


if __name__ == "__main__":
    port = puerto_libre()
    print(f"[*] Abre http://localhost:{port} en el navegador")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
