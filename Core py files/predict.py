"""
Prediction engine — all 9 production models.
XAI: 3D GradCAM for ResNet3D only (no ViT rollout — avoids GPU OOM).
"""

import io, base64
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm

from config import (
    DEVICE, GRADCAM_ALPHA, NONADJ_GAP, TOP_K_SLICES,
)
from preprocess import (
    slices_to_volume, load_npy_volume,
    preprocess_volume_for_cnn, preprocess_volume_for_vjepa,
    preprocess_slice_for_retfound, preprocess_fundus,
    preprocess_tabular,
    sharpen_and_smooth_heatmap, pick_topk_nonadjacent,
)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-float(x)))

# ---- image utils ----
def _to_b64(img_array):
    if img_array.dtype != np.uint8:
        img_array = np.clip(img_array * 255, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_array).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                transparent=True, facecolor="none")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def overlay_heatmap(gray_img, hm, alpha=GRADCAM_ALPHA):
    g = gray_img.astype(np.float32)
    if g.max() > 1: g = g / 255.0
    base = np.stack([g, g, g], axis=-1)
    colored = mpl_cm.jet(hm.astype(np.float32))[:, :, :3]
    return np.clip((1 - alpha) * base + alpha * colored, 0, 1)

# ---- feature extraction ----
def extract_retfound_feat(backbone, image_tensor, device=DEVICE):
    with torch.no_grad():
        out = backbone(image_tensor.to(device))
        return out[:, 0, :] if out.dim() == 3 else out

def extract_resnet3d_feat(backbone, volume, device=DEVICE):
    x = preprocess_volume_for_cnn(volume).to(device)
    with torch.no_grad():
        feat = backbone(x)
    return feat, x

def extract_vjepa_feat(model, processor, volume, device=DEVICE):
    inputs = preprocess_volume_for_vjepa(volume, processor)
    inp_dev = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    with torch.no_grad():
        outputs = model(**inp_dev)
        tokens = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        return tokens.mean(dim=1).float()

# ---- single-model inference ----
def run_resnet3d(backbone, head, volume, device=DEVICE):
    feat, _ = extract_resnet3d_feat(backbone, volume, device)
    with torch.no_grad(): logit = head(feat).item()
    return logit, feat.squeeze(0).cpu()

def run_vjepa(model, processor, head, volume, device=DEVICE):
    feat = extract_vjepa_feat(model, processor, volume, device)
    with torch.no_grad(): logit = head(feat).squeeze().item()
    return logit, feat.squeeze(0).cpu()

def run_retfound_oct_single(backbone, head, image, device=DEVICE):
    x = preprocess_slice_for_retfound(image).to(device)
    feat = extract_retfound_feat(backbone, x, device)
    with torch.no_grad(): logit = head(feat).squeeze().item()
    return logit, feat.squeeze(0).cpu()

def run_retfound_oct_25d(backbone, head, volume, device=DEVICE):
    feats = []
    for i in range(volume.shape[0]):
        x = preprocess_slice_for_retfound(volume[i]).to(device)
        feats.append(extract_retfound_feat(backbone, x, device))
    avg_feat = torch.stack(feats, dim=0).mean(dim=0)
    with torch.no_grad(): logit = head(avg_feat).squeeze().item()
    return logit, avg_feat.squeeze(0).cpu()

def run_retfound_fundus(backbone, head, fundus_image, device=DEVICE):
    x = preprocess_fundus(fundus_image).to(device)
    feat = extract_retfound_feat(backbone, x, device)
    with torch.no_grad(): logit = head(feat).squeeze().item()
    return logit, feat.squeeze(0).cpu()

def run_tabular(tab_model, norm_stats, bcva, cst):
    x_norm = preprocess_tabular(bcva, cst, norm_stats)
    return float(tab_model.predict_proba(x_norm)[:, 1][0])


# ============================================================
# XAI: 3D GradCAM for ResNet3D ONLY
# ============================================================
def xai_resnet3d(backbone, head, volume, device=DEVICE):
    x = preprocess_volume_for_cnn(volume).to(device)
    D, H, W = x.shape[2], x.shape[3], x.shape[4]
    activation, gradient = {}, {}
    target_layer = backbone.layer4[-1]
    fh = target_layer.register_forward_hook(
        lambda m, i, o: activation.update({"val": o.detach()}))
    bh = target_layer.register_full_backward_hook(
        lambda m, gi, go: gradient.update({"val": go[0].detach()}))
    backbone.eval(); head.eval()
    x.requires_grad_(True)
    feat = backbone(x); logit = head(feat); logit.sum().backward()
    fh.remove(); bh.remove()
    w = gradient["val"].mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((w * activation["val"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(D, H, W), mode="trilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    if cam.max() - cam.min() > 1e-8:
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    return cam.astype(np.float32), logit.item()


def generate_resnet3d_xai_figure(volume, heatmap_raw, prob_dme):
    """En-face + top-3 slices + saliency profile."""
    D = volume.shape[0]
    hm = sharpen_and_smooth_heatmap(heatmap_raw)
    scores = hm.mean(axis=(1, 2))
    top3 = pick_topk_nonadjacent(scores, k=TOP_K_SLICES, gap=NONADJ_GAP)
    vf = volume.astype(np.float32) / 255.0

    fig = plt.figure(figsize=(14, 5), facecolor='#0b0f18')
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.12)

    # En-face
    ax_ef = fig.add_subplot(gs[0])
    ax_ef.imshow(vf.mean(axis=0), cmap='gray', aspect='auto')
    ax_ef.imshow(hm.max(axis=0), cmap='jet', alpha=0.45, aspect='auto')
    for r, s in enumerate(top3):
        ax_ef.text(vf.shape[2] - 5, 10 + r * 18, f'#{r+1} S{s+1}',
                   color='#ffcc00', fontsize=8, fontweight='bold', ha='right', va='top',
                   bbox=dict(boxstyle='round,pad=0.15', fc='black', alpha=0.7))
    ax_ef.set_title('En-face Max Projection + GradCAM', fontsize=11, color='white', pad=8)
    ax_ef.set_xticks([]); ax_ef.set_yticks([])

    # Top-3
    gs_r = gs[1].subgridspec(3, 1, hspace=0.08)
    for r, s in enumerate(top3):
        ax = fig.add_subplot(gs_r[r])
        ax.imshow(overlay_heatmap(vf[s], hm[s]), aspect='auto')
        ax.text(1, 1, f'#{r+1} Slice {s+1} sal={scores[s]:.3f}', color='black',
                fontsize=7, fontweight='bold', va='top',
                bbox=dict(boxstyle='round,pad=0.1', fc='#ffcc00', alpha=0.9, edgecolor='none'))
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title('Top-3 Non-adjacent Salient Slices', fontsize=11, color='white', pad=8)

    pred = "DME" if prob_dme >= 0.5 else "DR"
    prob_display = prob_dme if pred == "DME" else 1 - prob_dme
    fig.suptitle(f'3D ResNet-18 (Kinetics) — {pred} (P={prob_display:.3f})',
                 fontsize=14, fontweight='bold', color='white', y=0.99)

    return _fig_to_b64(fig), {
        "top3_slices": [{"rank": r+1, "slice": int(s+1),
                         "saliency": round(float(scores[s]), 4)} for r, s in enumerate(top3)],
        "peak_slice": int(np.argmax(scores) + 1),
        "slice_scores": [round(float(v), 4) for v in scores],
    }


def generate_single_slice_overlay(volume, heatmap_3d, slice_idx):
    """Generate saliency overlay for one slice. Returns base64 PNG."""
    hm = sharpen_and_smooth_heatmap(heatmap_3d)
    vf = volume.astype(np.float32) / 255.0
    gray = vf[slice_idx]
    ov = overlay_heatmap(gray, hm[slice_idx])
    sal = float(hm[slice_idx].mean())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), facecolor='#0b0f18')
    axes[0].imshow(np.stack([gray, gray, gray], -1), aspect='auto')
    axes[0].set_title(f'Slice {slice_idx+1} — Original', fontsize=10, color='white', pad=6)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[1].imshow(ov, aspect='auto')
    axes[1].set_title(f'GradCAM Overlay — sal={sal:.4f}', fontsize=10, color='#ffcc00', pad=6)
    axes[1].set_xticks([]); axes[1].set_yticks([])
    fig.suptitle(f'3D ResNet-18 — Slice {slice_idx+1} of {volume.shape[0]}',
                 fontsize=12, fontweight='bold', color='white', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return _fig_to_b64(fig)


# exported for app.py
def generate_per_slice_comparison(volume, heatmap_3d, slice_idx):
    return generate_single_slice_overlay(volume, heatmap_3d, slice_idx)


# ============================================================
# Main prediction
# ============================================================
def predict(oct_slices=None, oct_npy_path=None, fundus_image=None,
            bcva=None, cst=None, models=None, run_xai=False):
    if models is None:
        raise ValueError("models dict must be provided")

    results = {
        "models": {}, "modalities_provided": [], "modalities_missing": [],
        "suggestions": [], "oct_mode": None,
        "single_modality": {}, "fusion": {}, "xai_figures": {},
        "_heatmap": None, "_volume": None,
    }

    # Build volume
    volume = None; n_slices = 0
    if oct_npy_path is not None:
        volume = load_npy_volume(oct_npy_path); n_slices = volume.shape[0]
        results["oct_input_type"] = "npy_volume"
    elif oct_slices and len(oct_slices) > 0:
        volume = slices_to_volume(oct_slices); n_slices = volume.shape[0]
        results["oct_input_type"] = "uploaded_slices"

    has_oct = volume is not None
    has_fundus = fundus_image is not None
    has_tabular = bcva is not None or cst is not None
    results["_volume"] = volume

    if has_oct:
        results["modalities_provided"].append("OCT")
        results["n_slices"] = n_slices
        results["volume_shape"] = list(volume.shape)
    else:
        results["modalities_missing"].append("OCT")
        results["suggestions"].append("Upload OCT B-scans or .npy volume for retinal analysis")
    if has_fundus:
        results["modalities_provided"].append("Fundus")
    else:
        results["modalities_missing"].append("Fundus")
        results["suggestions"].append("Upload a fundus image (CFP/IR) for complementary analysis")
    if has_tabular:
        results["modalities_provided"].append("Clinical")
    else:
        results["modalities_missing"].append("Clinical")
        results["suggestions"].append("Enter BCVA and CST for clinical feature integration")

    oct_feat_r3d = oct_feat_vjepa = fundus_feat = None

    def _entry(logit_or_prob, model_name, is_prob=False):
        if is_prob:
            prob = logit_or_prob
        else:
            prob = sigmoid(logit_or_prob)
        pred = "DME" if prob >= 0.5 else "DR"
        return {"prob_dme": prob, "model_name": model_name,
                "pred_label": pred, "prob_pred": round(prob if pred == "DME" else 1 - prob, 4)}

    # ---- OCT single slice ----
    if has_oct and n_slices == 1:
        results["oct_mode"] = "single_slice"
        if "retfound_oct" in models:
            bb, hd, art = models["retfound_oct"]
            logit, _ = run_retfound_oct_single(bb, hd, volume[0])
            e = _entry(logit, "RETFound OCT (single slice)")
            results["models"]["retfound_oct"] = e
            results["single_modality"]["retfound_oct"] = e

    # ---- OCT multi-slice ----
    elif has_oct and n_slices > 1:
        results["oct_mode"] = "multi_slice"

        if "resnet3d" in models:
            bb, hd, art = models["resnet3d"]
            logit, feat = run_resnet3d(bb, hd, volume)
            oct_feat_r3d = feat.unsqueeze(0).to(DEVICE)
            e = _entry(logit, "3D ResNet-18 (Kinetics)")
            if run_xai:
                try:
                    heatmap, _ = xai_resnet3d(bb, hd, volume)
                    fig_b64, meta = generate_resnet3d_xai_figure(volume, heatmap, e["prob_dme"])
                    e["xai"] = {"figure": fig_b64, "method": "3d_gradcam", **meta}
                    results["xai_figures"]["resnet3d"] = fig_b64
                    results["_heatmap"] = heatmap
                except Exception as ex:
                    print(f"  XAI ResNet3D failed: {ex}")
            results["models"]["resnet3d"] = e
            results["single_modality"]["resnet3d"] = e

        if "vjepa" in models:
            mdl, proc, hd, art = models["vjepa"]
            logit, feat = run_vjepa(mdl, proc, hd, volume)
            oct_feat_vjepa = feat.unsqueeze(0).to(DEVICE)
            e = _entry(logit, "V-JEPA v2 (Volume)")
            results["models"]["vjepa"] = e
            results["single_modality"]["vjepa"] = e

        if "retfound_oct" in models:
            bb, hd, art = models["retfound_oct"]
            logit, _ = run_retfound_oct_25d(bb, hd, volume)
            e = _entry(logit, "RETFound OCT (2.5D)")
            results["models"]["retfound_oct"] = e
            results["single_modality"]["retfound_oct"] = e

    # ---- Fundus ----
    if has_fundus and "retfound_fundus" in models:
        bb, hd, art = models["retfound_fundus"]
        logit, feat = run_retfound_fundus(bb, hd, fundus_image)
        fundus_feat = feat.unsqueeze(0).to(DEVICE)
        e = _entry(logit, "RETFound Fundus IR")
        results["models"]["retfound_fundus"] = e
        results["single_modality"]["retfound_fundus"] = e

    # ---- Tabular ----
    if has_tabular and "tabular" in models:
        tab_model, norm_stats, art = models["tabular"]
        prob = run_tabular(tab_model, norm_stats, bcva, cst)
        e = _entry(prob, f"Tabular ({art['model_type']})", is_prob=True)
        results["models"]["tabular"] = e
        results["single_modality"]["tabular"] = e

    # ---- Bimodal ----
    if has_oct and has_fundus and n_slices > 1:
        for key, feat_oct in [("bimodal_r3d", oct_feat_r3d), ("bimodal_vjepa", oct_feat_vjepa)]:
            if key in models and feat_oct is not None and fundus_feat is not None:
                fusion_model, art = models[key]
                with torch.no_grad():
                    logit = fusion_model(feat_oct, fundus_feat)["logits"].item()
                e = _entry(logit, f"Bimodal {art['strategy'].title()} ({art['oct_backbone']})")
                results["models"][key] = e
                results["fusion"][key] = e

    # ---- Trimodal ----
    if has_oct and has_fundus and has_tabular and n_slices > 1:
        for key, feat_oct in [("trimodal_r3d", oct_feat_r3d), ("trimodal_vjepa", oct_feat_vjepa)]:
            if key in models and feat_oct is not None and fundus_feat is not None:
                fusion_model, art = models[key]
                norm = art.get("tabular_normalization", art.get("normalization"))
                x_np = preprocess_tabular(bcva, cst, norm)
                tab_t = torch.tensor(x_np, dtype=torch.float32).to(DEVICE)
                with torch.no_grad():
                    logit = fusion_model(feat_oct, fundus_feat, tab_t)["logits"].item()
                e = _entry(logit, f"Trimodal {art['strategy'].replace('_',' ').title()} ({art['oct_backbone']})")
                results["models"][key] = e
                results["fusion"][key] = e

    # ---- Ensemble: fusion-first ----
    fusion_probs = [m["prob_dme"] for m in results["fusion"].values()]
    single_probs = [m["prob_dme"] for m in results["single_modality"].values()]

    if fusion_probs:
        ens_probs, ens_src = fusion_probs, "fusion"
    elif single_probs:
        ens_probs, ens_src = single_probs, "single_modality"
    else:
        ens_probs, ens_src = [], None

    if ens_probs:
        avg = float(np.mean(ens_probs))
        pred = "DME" if avg >= 0.5 else "DR"
        conf = round(abs(avg - 0.5) * 2, 4)
        prob_pred = round(avg if pred == "DME" else 1 - avg, 4)
        results["ensemble"] = {
            "prob_dme": round(avg, 4), "pred_label": pred,
            "prob_pred": prob_pred, "confidence": conf,
            "n_models": len(ens_probs), "source": ens_src,
        }
        n_mod = len(results["modalities_provided"])
        if n_mod == 1:
            results["ensemble"]["confidence_note"] = "Low confidence: only 1 modality provided."
        elif n_mod == 2:
            results["ensemble"]["confidence_note"] = "Moderate confidence: 2 of 3 modalities."
    else:
        results["ensemble"] = {"prob_dme": None, "pred_label": None,
                               "confidence": 0.0, "confidence_note": "No input provided."}

    return results

def load_all_models(device=DEVICE):
    from models import load_all_models as _load
    return _load(device)
