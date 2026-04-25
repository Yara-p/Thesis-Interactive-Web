"""
Model architectures and loading for ALL production models.

Single-modality:
  1. RETFound OCT  (ViT-L, slice-level)
  2. RETFound Fundus IR (ViT-L)
  3. V-JEPA v2 (ViT-L, volume-level)
  4. 3D ResNet-18 (Kinetics-400, volume-level)
  5. Tabular (XGBoost / sklearn)

Bimodal Fusion (OCT + Fundus):
  6a. Bimodal Gated — 3D ResNet-18 backbone
  6b. Bimodal Gated — V-JEPA backbone

Trimodal Fusion (OCT + Fundus + Tabular):
  7a. Trimodal Cross-Attention — 3D ResNet-18 backbone
  7b. Trimodal Cross-Attention — V-JEPA backbone

Artifacts are dicts saved by full_training_pipeline.ipynb with keys like
  'head_state_dict' (models 1-4) or 'fusion_state_dict' (models 6-7)
  or 'model_bytes' (model 5, pickled sklearn/xgboost).
"""

import pickle
import numpy as np
import torch
import torch.nn as nn

from config import (
    DEVICE,
    RESNET3D_FEAT_DIM, VJEPA_FEAT_DIM, RETFOUND_FEAT_DIM,
    HIDDEN_DIM, DROPOUT, NUM_CA_HEADS, CA_LAYERS,
    RETFOUND_OCT_CKPT, RETFOUND_CFP_CKPT, VJEPA_HF_REPO,
    MODEL1_RETFOUND_OCT, MODEL2_RETFOUND_FUNDUS,
    MODEL3_VJEPA, MODEL4_RESNET3D, MODEL5_TABULAR,
    MODEL6_BIMODAL_R3D, MODEL6_BIMODAL_VJEPA,
    MODEL7_TRIMODAL_R3D, MODEL7_TRIMODAL_VJEPA,
)


# ============================================================
# Shared: Linear Head
# ============================================================
class LinearHead(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.fc = nn.Linear(feature_dim, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


# ============================================================
# Fusion architectures (must match training notebook exactly)
# ============================================================
class GatedFusionHead(nn.Module):
    def __init__(self, oct_dim, fundus_dim, proj_dim=256, dropout=0.3):
        super().__init__()
        self.oct_proj = nn.Sequential(
            nn.Linear(oct_dim, proj_dim), nn.ReLU(), nn.Dropout(dropout))
        self.fundus_proj = nn.Sequential(
            nn.Linear(fundus_dim, proj_dim), nn.ReLU(), nn.Dropout(dropout))
        self.gate_net = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim), nn.Sigmoid())
        self.classifier = nn.Linear(proj_dim, 1)

    def forward(self, f_oct, f_fundus):
        h_oct = self.oct_proj(f_oct)
        h_fun = self.fundus_proj(f_fundus)
        gate = self.gate_net(torch.cat([h_oct, h_fun], -1))
        fused = gate * h_oct + (1 - gate) * h_fun
        return {"logits": self.classifier(fused).squeeze(-1), "gate": gate.mean(-1)}


class LateFusionHead(nn.Module):
    def __init__(self, oct_dim, fundus_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(oct_dim + fundus_dim, hidden_dim),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, f_oct, f_fundus):
        return {"logits": self.mlp(torch.cat([f_oct, f_fundus], -1)).squeeze(-1)}


class CrossAttentionFusionHead(nn.Module):
    def __init__(self, oct_dim, fundus_dim, proj_dim=256, num_heads=4,
                 num_layers=1, dropout=0.3):
        super().__init__()
        self.oct_proj = nn.Linear(oct_dim, proj_dim)
        self.fundus_proj = nn.Linear(fundus_dim, proj_dim)
        ca_layer = nn.TransformerDecoderLayer(
            d_model=proj_dim, nhead=num_heads,
            dim_feedforward=proj_dim * 2, dropout=dropout, batch_first=True)
        self.cross_attn = nn.TransformerDecoder(ca_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(proj_dim)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(proj_dim, 1))

    def forward(self, f_oct, f_fundus):
        q = self.oct_proj(f_oct).unsqueeze(1)
        kv = self.fundus_proj(f_fundus).unsqueeze(1)
        attended = self.cross_attn(q, kv).squeeze(1)
        return {"logits": self.classifier(self.norm(attended)).squeeze(-1)}


# --- Trimodal variants ---
class TrimodalLateFusionHead(nn.Module):
    def __init__(self, oct_dim, fundus_dim, tab_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(oct_dim + fundus_dim + tab_dim, hidden_dim),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, f_oct, f_fundus, f_tab):
        return {"logits": self.mlp(torch.cat([f_oct, f_fundus, f_tab], -1)).squeeze(-1)}


class TrimodalGatedFusionHead(nn.Module):
    def __init__(self, oct_dim, fundus_dim, tab_dim, proj_dim=256, dropout=0.3):
        super().__init__()
        self.oct_proj = nn.Sequential(
            nn.Linear(oct_dim, proj_dim), nn.ReLU(), nn.Dropout(dropout))
        self.fundus_proj = nn.Sequential(
            nn.Linear(fundus_dim, proj_dim), nn.ReLU(), nn.Dropout(dropout))
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, proj_dim), nn.ReLU(), nn.Dropout(dropout))
        self.gate_oct_fun = nn.Sequential(
            nn.Linear(proj_dim * 3, proj_dim), nn.Sigmoid())
        self.gate_tab = nn.Sequential(
            nn.Linear(proj_dim * 3, proj_dim), nn.Sigmoid())
        self.classifier = nn.Linear(proj_dim, 1)

    def forward(self, f_oct, f_fundus, f_tab):
        h_oct = self.oct_proj(f_oct)
        h_fun = self.fundus_proj(f_fundus)
        h_tab = self.tab_proj(f_tab)
        concat = torch.cat([h_oct, h_fun, h_tab], -1)
        g1 = self.gate_oct_fun(concat)
        g2 = self.gate_tab(concat)
        fused = g1 * (h_oct + h_fun) / 2 + g2 * h_tab
        return {"logits": self.classifier(fused).squeeze(-1)}


class TrimodalCrossAttentionHead(nn.Module):
    def __init__(self, oct_dim, fundus_dim, tab_dim, proj_dim=256,
                 num_heads=4, num_layers=1, dropout=0.3):
        super().__init__()
        self.oct_proj = nn.Linear(oct_dim, proj_dim)
        self.fundus_proj = nn.Linear(fundus_dim, proj_dim)
        self.tab_proj = nn.Linear(tab_dim, proj_dim)
        ca_layer = nn.TransformerDecoderLayer(
            d_model=proj_dim, nhead=num_heads,
            dim_feedforward=proj_dim * 2, dropout=dropout, batch_first=True)
        self.cross_attn = nn.TransformerDecoder(ca_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(proj_dim)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(proj_dim, 1))

    def forward(self, f_oct, f_fundus, f_tab):
        q = self.oct_proj(f_oct).unsqueeze(1)
        kv = torch.stack([self.fundus_proj(f_fundus), self.tab_proj(f_tab)], dim=1)
        attended = self.cross_attn(q, kv).squeeze(1)
        return {"logits": self.classifier(self.norm(attended)).squeeze(-1)}


# ============================================================
# Builder functions (match training notebook)
# ============================================================
def build_bimodal_model(strategy, oct_dim, fundus_dim):
    if strategy == "late":
        return LateFusionHead(oct_dim, fundus_dim, HIDDEN_DIM, DROPOUT)
    elif strategy == "gated":
        return GatedFusionHead(oct_dim, fundus_dim, HIDDEN_DIM, DROPOUT)
    elif strategy == "cross_attention":
        return CrossAttentionFusionHead(
            oct_dim, fundus_dim, HIDDEN_DIM, NUM_CA_HEADS, CA_LAYERS, DROPOUT)
    raise ValueError(f"Unknown bimodal strategy: {strategy}")


def build_trimodal_model(strategy, oct_dim, fundus_dim, tab_dim):
    if strategy == "late":
        return TrimodalLateFusionHead(oct_dim, fundus_dim, tab_dim, HIDDEN_DIM, DROPOUT)
    elif strategy == "gated":
        return TrimodalGatedFusionHead(oct_dim, fundus_dim, tab_dim, HIDDEN_DIM, DROPOUT)
    elif strategy == "cross_attention":
        return TrimodalCrossAttentionHead(
            oct_dim, fundus_dim, tab_dim, HIDDEN_DIM, NUM_CA_HEADS, CA_LAYERS, DROPOUT)
    raise ValueError(f"Unknown trimodal strategy: {strategy}")


# ============================================================
# Load individual backbone + head
# ============================================================
def _load_retfound_backbone(ckpt_path, device):
    """Load ViT-L/16 with RETFound pretrained weights (frozen)."""
    import timm
    model = timm.create_model("vit_large_patch16_224", pretrained=False,
                              num_classes=0, global_pool="")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    sd = {k.replace("encoder.", ""): v for k, v in sd.items()
          if not k.startswith("decoder") and not k.startswith("mask_token")}
    model.load_state_dict(sd, strict=False)
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device).eval()


def load_model1_retfound_oct(device=DEVICE):
    """Model 1: RETFound OCT slice-level backbone + head."""
    backbone = _load_retfound_backbone(RETFOUND_OCT_CKPT, device)
    art = torch.load(MODEL1_RETFOUND_OCT, map_location="cpu", weights_only=False)
    head = LinearHead(art["feature_dim"])
    head.load_state_dict(art["head_state_dict"])
    print(f"  Model 1 — RETFound OCT: loaded (dim={art['feature_dim']})")
    return backbone, head.to(device).eval(), art


def load_model2_retfound_fundus(device=DEVICE):
    """Model 2: RETFound Fundus IR backbone + head."""
    backbone = _load_retfound_backbone(RETFOUND_CFP_CKPT, device)
    art = torch.load(MODEL2_RETFOUND_FUNDUS, map_location="cpu", weights_only=False)
    head = LinearHead(art["feature_dim"])
    head.load_state_dict(art["head_state_dict"])
    print(f"  Model 2 — RETFound Fundus IR: loaded (dim={art['feature_dim']})")
    return backbone, head.to(device).eval(), art


def load_model3_vjepa(device=DEVICE):
    """Model 3: V-JEPA v2 backbone + processor + head."""
    from transformers import AutoModel, AutoVideoProcessor
    print(f"  Model 3 — V-JEPA v2: loading from HuggingFace...")
    model = AutoModel.from_pretrained(VJEPA_HF_REPO, trust_remote_code=True)
    processor = AutoVideoProcessor.from_pretrained(VJEPA_HF_REPO)
    for p in model.parameters():
        p.requires_grad = False
    model = model.to(device).eval()

    art = torch.load(MODEL3_VJEPA, map_location="cpu", weights_only=False)
    head = LinearHead(art["feature_dim"])
    head.load_state_dict(art["head_state_dict"])
    print(f"  Model 3 — V-JEPA v2: loaded ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)")
    return model, processor, head.to(device).eval(), art


def load_model4_resnet3d(device=DEVICE):
    """Model 4: 3D ResNet-18 backbone + head."""
    from torchvision.models.video import r3d_18, R3D_18_Weights
    backbone = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    backbone.fc = nn.Identity()
    for p in backbone.parameters():
        p.requires_grad = False
    backbone = backbone.to(device).eval()

    art = torch.load(MODEL4_RESNET3D, map_location="cpu", weights_only=False)
    head = LinearHead(art["feature_dim"])
    head.load_state_dict(art["head_state_dict"])
    print(f"  Model 4 — 3D ResNet-18: loaded (dim={art['feature_dim']})")
    return backbone, head.to(device).eval(), art


def load_model5_tabular(device=DEVICE):
    """Model 5: Tabular (XGBoost or sklearn). Returns (model, normalization_stats)."""
    art = torch.load(MODEL5_TABULAR, map_location="cpu", weights_only=False)
    tab_model = pickle.loads(art["model_bytes"])
    norm = art["normalization"]  # {'mean': [...], 'std': [...]}
    print(f"  Model 5 — Tabular ({art['model_type']}): loaded")
    return tab_model, norm, art


def load_model6_bimodal(artifact_path, device=DEVICE):
    """Model 6: Bimodal fusion head. Returns (fusion_model, artifact_dict)."""
    art = torch.load(artifact_path, map_location="cpu", weights_only=False)
    model = build_bimodal_model(art["strategy"], art["oct_dim"], art["fundus_dim"])
    model.load_state_dict(art["fusion_state_dict"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model 6 — Bimodal {art['oct_backbone']} ({art['strategy']}): "
          f"loaded ({n_params:,} params)")
    return model.to(device).eval(), art


def load_model7_trimodal(artifact_path, device=DEVICE):
    """Model 7: Trimodal fusion head. Returns (fusion_model, artifact_dict)."""
    art = torch.load(artifact_path, map_location="cpu", weights_only=False)
    model = build_trimodal_model(
        art["strategy"], art["oct_dim"], art["fundus_dim"], art["tab_dim"])
    model.load_state_dict(art["fusion_state_dict"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model 7 — Trimodal {art['oct_backbone']} ({art['strategy']}): "
          f"loaded ({n_params:,} params)")
    return model.to(device).eval(), art


# ============================================================
# Master loader — loads everything available
# ============================================================
def load_all_models(device=DEVICE):
    """
    Load all available production models.
    Returns dict keyed by model identifier.
    """
    loaded = {}
    print("Loading models...\n")

    # --- Single-modality backbones + heads ---
    for key, loader, path in [
        ("retfound_oct",    load_model1_retfound_oct,    MODEL1_RETFOUND_OCT),
        ("retfound_fundus", load_model2_retfound_fundus, MODEL2_RETFOUND_FUNDUS),
        ("vjepa",           load_model3_vjepa,           MODEL3_VJEPA),
        ("resnet3d",        load_model4_resnet3d,        MODEL4_RESNET3D),
    ]:
        if path.exists():
            try:
                loaded[key] = loader(device)
            except Exception as e:
                print(f"  FAIL {key}: {e}")
        else:
            print(f"  SKIP {key}: {path.name} not found")

    # --- Tabular ---
    if MODEL5_TABULAR.exists():
        try:
            loaded["tabular"] = load_model5_tabular(device)
        except Exception as e:
            print(f"  FAIL tabular: {e}")

    # --- Bimodal ---
    for key, path in [
        ("bimodal_r3d",   MODEL6_BIMODAL_R3D),
        ("bimodal_vjepa", MODEL6_BIMODAL_VJEPA),
    ]:
        if path.exists():
            try:
                loaded[key] = load_model6_bimodal(path, device)
            except Exception as e:
                print(f"  FAIL {key}: {e}")

    # --- Trimodal ---
    for key, path in [
        ("trimodal_r3d",   MODEL7_TRIMODAL_R3D),
        ("trimodal_vjepa", MODEL7_TRIMODAL_VJEPA),
    ]:
        if path.exists():
            try:
                loaded[key] = load_model7_trimodal(path, device)
            except Exception as e:
                print(f"  FAIL {key}: {e}")

    print(f"\nLoaded {len(loaded)}/9 models: {list(loaded.keys())}")
    return loaded
