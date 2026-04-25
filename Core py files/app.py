"""
Flask web server for DR/DME classification.
"""

import os, io, json, base64, tempfile, traceback
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, send_file

import torch
from config import DEVICE, MODEL_ARTIFACTS_DIR, PRODUCTION_DIR, print_config
from predict import load_all_models, predict, generate_per_slice_comparison

app = Flask(__name__, static_folder="static", static_url_path="/static")
MODELS = None
LAST_RESULT = None
LAST_VOLUME = None
LAST_HEATMAP = None

def get_models():
    global MODELS
    if MODELS is None: MODELS = load_all_models(DEVICE)
    return MODELS

@app.route("/api/status", methods=["GET"])
def api_status():
    m = get_models()
    return jsonify({"loaded_models": list(m.keys()), "device": str(DEVICE),
                    "model_artifacts_exists": MODEL_ARTIFACTS_DIR.exists()})

@app.route("/api/predict", methods=["POST"])
def api_predict():
    global LAST_RESULT, LAST_VOLUME, LAST_HEATMAP
    oct_npy_path = None
    try:
        models = get_models()
        sel_raw = request.form.get("selected_models", "all")
        sel_keys = None
        if sel_raw != "all":
            try: sel_keys = json.loads(sel_raw)
            except: sel_keys = [s.strip() for s in sel_raw.split(",")]

        oct_slices = []
        if "oct_volume" in request.files:
            f = request.files["oct_volume"]
            if f.filename and f.filename.endswith(".npy"):
                fd, oct_npy_path = tempfile.mkstemp(suffix=".npy")
                os.close(fd)  # close the OS-level file descriptor immediately
                f.save(oct_npy_path)
        if "oct_slices" in request.files and oct_npy_path is None:
            for f in request.files.getlist("oct_slices"):
                if f.filename: oct_slices.append(Image.open(f.stream))

        fundus_image = None
        if "fundus" in request.files:
            f = request.files["fundus"]
            if f.filename: fundus_image = Image.open(f.stream)

        bcva = request.form.get("bcva", None)
        cst = request.form.get("cst", None)
        bcva = float(bcva) if bcva not in (None, "", "null") else None
        cst = float(cst) if cst not in (None, "", "null") else None
        run_xai = request.form.get("xai", "false").lower() == "true"

        active = models
        if sel_keys is not None:
            needed = set(sel_keys)
            for k in list(needed):
                if "r3d" in k and k != "resnet3d": needed.add("resnet3d")
                if "vjepa" in k and k != "vjepa": needed.add("vjepa")
                if "bimodal" in k or "trimodal" in k: needed.add("retfound_fundus")
                if "trimodal" in k: needed.add("tabular")
            active = {k: v for k, v in models.items() if k in needed}

        result = predict(oct_slices=oct_slices if oct_slices else None,
                         oct_npy_path=oct_npy_path, fundus_image=fundus_image,
                         bcva=bcva, cst=cst, models=active, run_xai=run_xai)

        LAST_RESULT = result
        LAST_VOLUME = result.get("_volume")
        LAST_HEATMAP = result.get("_heatmap")

        resp = {
            "ensemble": result["ensemble"],
            "modalities_provided": result["modalities_provided"],
            "modalities_missing": result["modalities_missing"],
            "suggestions": result["suggestions"],
            "oct_mode": result.get("oct_mode"),
            "oct_input_type": result.get("oct_input_type"),
            "single_modality": {}, "fusion": {}, "xai_figures": {}, "models": {},
        }
        if "n_slices" in result:
            resp["n_slices"] = result["n_slices"]
            resp["volume_shape"] = result["volume_shape"]

        for key, mr in result.get("single_modality", {}).items():
            e = {"model_name": mr["model_name"], "prob_dme": round(mr["prob_dme"], 4),
                 "pred_label": mr["pred_label"], "prob_pred": mr["prob_pred"]}
            if "xai" in mr: e["xai"] = mr["xai"]
            resp["single_modality"][key] = e

        for key, mr in result.get("fusion", {}).items():
            resp["fusion"][key] = {"model_name": mr["model_name"], "prob_dme": round(mr["prob_dme"], 4),
                                   "pred_label": mr["pred_label"], "prob_pred": mr["prob_pred"]}

        for key, mr in result["models"].items():
            e = {"model_name": mr["model_name"], "prob_dme": round(mr["prob_dme"], 4),
                 "pred_label": mr["pred_label"], "prob_pred": mr["prob_pred"]}
            if "xai" in mr: e["xai"] = mr["xai"]
            resp["models"][key] = e

        resp["xai_figures"] = {k: v for k, v in result.get("xai_figures", {}).items() if not k.startswith("_")}
        resp["has_heatmap"] = LAST_HEATMAP is not None

        return jsonify(resp)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        if oct_npy_path and os.path.exists(oct_npy_path):
            try:
                os.unlink(oct_npy_path)
            except PermissionError:
                pass  # Windows: file may still be held by numpy mmap; OS will clean up temp

@app.route("/api/xai_slice", methods=["POST"])
def api_xai_slice():
    if LAST_VOLUME is None or LAST_HEATMAP is None:
        return jsonify({"error": "No cached volume/heatmap. Run prediction first."}), 400
    try:
        data = request.get_json()
        si = int(data.get("slice", 0))
        if si < 0 or si >= LAST_VOLUME.shape[0]:
            return jsonify({"error": f"Slice out of range (0-{LAST_VOLUME.shape[0]-1})"}), 400
        fig = generate_per_slice_comparison(LAST_VOLUME, LAST_HEATMAP, si)
        return jsonify({"figure": fig, "slice": si})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/api/download/<figure_id>", methods=["GET"])
def download_figure(figure_id):
    if not LAST_RESULT: return jsonify({"error": "No results"}), 404
    figs = LAST_RESULT.get("xai_figures", {})
    if figure_id not in figs: return jsonify({"error": "Not found"}), 404
    return send_file(io.BytesIO(base64.b64decode(figs[figure_id])),
                     mimetype="image/png", as_attachment=True,
                     download_name=f"xai_{figure_id}.png")

@app.route("/api/download/results", methods=["GET"])
def download_results():
    if not LAST_RESULT: return jsonify({"error": "No results"}), 404
    dl = {"ensemble": LAST_RESULT["ensemble"],
          "modalities_provided": LAST_RESULT["modalities_provided"],
          "models": {k: {"model_name": m["model_name"], "pred_label": m["pred_label"],
                         "prob_pred": m["prob_pred"]}
                     for k, m in LAST_RESULT["models"].items()}}
    return jsonify(dl)

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

if __name__ == "__main__":
    print("=" * 60); print("RetinAI — Startup"); print("=" * 60)
    print_config()
    print("\nPre-loading models...")
    get_models()
    print(f"\nServer ready at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
