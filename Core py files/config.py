"""
Configuration — the ONLY file where paths are defined.
Searches upward from this file for model_artifacts/.
Override with env vars: PROJECT_ROOT, MODEL_ARTIFACTS_DIR.
"""

import os
from pathlib import Path
import torch

FILES_DIR = Path(__file__).resolve().parent

def _find_model_artifacts():
    if os.environ.get("MODEL_ARTIFACTS_DIR"):
        p = Path(os.environ["MODEL_ARTIFACTS_DIR"])
        if p.exists(): return p, p.parent
    if os.environ.get("PROJECT_ROOT"):
        root = Path(os.environ["PROJECT_ROOT"])
        p = root / "model_artifacts"
        if p.exists(): return p, root
    search = FILES_DIR
    for _ in range(5):
        if (search / "model_artifacts").exists():
            return search / "model_artifacts", search
        search = search.parent
    return FILES_DIR.parent / "model_artifacts", FILES_DIR.parent

MODEL_ARTIFACTS_DIR, PROJECT_ROOT = _find_model_artifacts()
PRODUCTION_DIR = MODEL_ARTIFACTS_DIR / "production"

RETFOUND_OCT_CKPT  = MODEL_ARTIFACTS_DIR / "RETFound_mae_natureOCT.pth"
RETFOUND_CFP_CKPT  = MODEL_ARTIFACTS_DIR / "RETFound_mae_natureCFP.pth"

MODEL1_RETFOUND_OCT    = PRODUCTION_DIR / "model1_retfound_oct_slice.pt"
MODEL2_RETFOUND_FUNDUS = PRODUCTION_DIR / "model2_retfound_fundus_ir.pt"
MODEL3_VJEPA           = PRODUCTION_DIR / "model3_vjepa_v2_oct_volume.pt"
MODEL4_RESNET3D        = PRODUCTION_DIR / "model4_3dresnet18_kinetics.pt"
MODEL5_TABULAR         = PRODUCTION_DIR / "model5_tabular_cst_bcva.pt"
MODEL6_BIMODAL_R3D     = PRODUCTION_DIR / "model6_bimodal_3dresnet18_kinetics_gated.pt"
MODEL6_BIMODAL_VJEPA   = PRODUCTION_DIR / "model6_bimodal_vjepa_v2_gated.pt"
MODEL7_TRIMODAL_R3D    = PRODUCTION_DIR / "model7_trimodal_3dresnet18_kinetics_cross_attention.pt"
MODEL7_TRIMODAL_VJEPA  = PRODUCTION_DIR / "model7_trimodal_vjepa_v2_cross_attention.pt"

VJEPA_HF_REPO = "facebook/vjepa2-vitl-fpc64-256"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- CUDA warmup at import time to prevent cuBLAS warning ----
if DEVICE.type == "cuda":
    try:
        # Force full CUDA + cuBLAS initialization
        _a = torch.randn(2, 2, device=DEVICE)
        _b = torch.randn(2, 2, device=DEVICE)
        _c = torch.mm(_a, _b)            # cuBLAS matmul
        _c.sum().backward()               # backward pass context
        del _a, _b, _c
        torch.cuda.empty_cache()
    except Exception:
        pass

RESNET3D_FEAT_DIM  = 512
VJEPA_FEAT_DIM     = 1024
RETFOUND_FEAT_DIM  = 1024
HIDDEN_DIM   = 256
DROPOUT      = 0.3
NUM_CA_HEADS = 4
CA_LAYERS    = 1

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

GRADCAM_ALPHA        = 0.45
NONADJ_GAP           = 3
SHARPEN_PERCENTILE   = 50
SHARPEN_SIGMA        = 8
TOP_K_SLICES         = 3

def print_config():
    print(f"  FILES_DIR:           {FILES_DIR}")
    print(f"  PROJECT_ROOT:        {PROJECT_ROOT}")
    print(f"  MODEL_ARTIFACTS_DIR: {MODEL_ARTIFACTS_DIR}")
    print(f"  DEVICE:              {DEVICE}")
    ma_ok = MODEL_ARTIFACTS_DIR.exists()
    pd_ok = PRODUCTION_DIR.exists()
    print(f"  model_artifacts exists: {ma_ok}")
    print(f"  production exists:      {pd_ok}")
    if not ma_ok:
        print(f"\n  *** WARNING: model_artifacts/ not found! ***")
        print(f"  Fix: set PROJECT_ROOT or MODEL_ARTIFACTS_DIR env var")
    elif pd_ok:
        paths = [RETFOUND_OCT_CKPT, RETFOUND_CFP_CKPT,
                 MODEL1_RETFOUND_OCT, MODEL2_RETFOUND_FUNDUS,
                 MODEL3_VJEPA, MODEL4_RESNET3D, MODEL5_TABULAR,
                 MODEL6_BIMODAL_R3D, MODEL6_BIMODAL_VJEPA,
                 MODEL7_TRIMODAL_R3D, MODEL7_TRIMODAL_VJEPA]
        found = sum(1 for p in paths if p.exists())
        print(f"  Weight files: {found}/{len(paths)} found")
        for p in paths:
            s = "✓" if p.exists() else "✗"
            print(f"    {s} {p.name}")
