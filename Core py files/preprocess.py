"""
Preprocessing: convert user uploads into model-ready tensors.

Handles:
  - OCT slices (any number of images) → 3D volume
  - OCT volume (.npy file) → 3D volume
  - Single OCT slice → 2D tensor for RETFound
  - Fundus image (CFP or IR) → normalized tensor
  - Tabular (BCVA, CST) → z-normalized array
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

from config import (
    IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    SHARPEN_PERCENTILE, SHARPEN_SIGMA,
)


# ============================================================
# OCT Slices → Volume
# ============================================================
def slices_to_volume(images: list, target_size=(IMG_SIZE, IMG_SIZE)) -> np.ndarray:
    slices = []
    for img in images:
        if isinstance(img, np.ndarray):
            if img.ndim == 3:
                img = Image.fromarray(img).convert("L")
            else:
                img = Image.fromarray(img)
        elif isinstance(img, Image.Image):
            img = img.convert("L")
        img = img.resize(target_size, Image.BILINEAR)
        slices.append(np.array(img, dtype=np.uint8))
    return np.stack(slices, axis=0)


def load_npy_volume(npy_path: str, target_size=(IMG_SIZE, IMG_SIZE)) -> np.ndarray:
    vol = np.load(npy_path, mmap_mode=None)
    if vol.ndim == 4:
        vol = vol[..., 0] if vol.shape[-1] <= 4 else vol[:, :, :, 0]
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {vol.shape}")
    if vol.dtype != np.uint8:
        if vol.max() <= 1.0:
            vol = (vol * 255).astype(np.uint8)
        else:
            vol = vol.astype(np.uint8)
    if vol.shape[1] != target_size[0] or vol.shape[2] != target_size[1]:
        resized = []
        for s in range(vol.shape[0]):
            img = Image.fromarray(vol[s]).resize(target_size, Image.BILINEAR)
            resized.append(np.array(img, dtype=np.uint8))
        vol = np.stack(resized, axis=0)
    return vol


# ============================================================
# Volume → 3D CNN tensor
# ============================================================
def preprocess_volume_for_cnn(volume: np.ndarray) -> torch.Tensor:
    x = volume.astype(np.float32) / 255.0
    x = np.stack([x, x, x], axis=0)  # (3, D, H, W)
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1, 1)
    x = (x - mean) / std
    return torch.from_numpy(x).unsqueeze(0).float()


# ============================================================
# Volume → V-JEPA tensor
# ============================================================
def preprocess_volume_for_vjepa(volume: np.ndarray, processor):
    N = volume.shape[0]
    if N % 2 == 1:
        volume = np.concatenate([volume, volume[-1:]], axis=0)
        N = volume.shape[0]
    frames = [np.stack([s, s, s], axis=-1) for s in volume]
    inputs = processor(videos=frames, return_tensors="pt")
    return inputs


# ============================================================
# Single slice → RETFound 2D tensor
# ============================================================
def preprocess_slice_for_retfound(image, target_size=(IMG_SIZE, IMG_SIZE)) -> torch.Tensor:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert("RGB")
    elif isinstance(image, Image.Image):
        image = image.convert("RGB")
    image = image.resize(target_size, Image.BILINEAR)
    x = np.array(image, dtype=np.float32) / 255.0
    x = x.transpose(2, 0, 1)
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    x = (x - mean) / std
    return torch.from_numpy(x).unsqueeze(0).float()


# ============================================================
# Fundus Image
# ============================================================
def preprocess_fundus(image, target_size=(IMG_SIZE, IMG_SIZE)) -> torch.Tensor:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("RGB").resize(target_size, Image.BILINEAR)
    x = np.array(image, dtype=np.float32) / 255.0
    x = x.transpose(2, 0, 1)
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    x = (x - mean) / std
    return torch.from_numpy(x).unsqueeze(0).float()


# ============================================================
# Tabular (BCVA + CST) — uses normalization stats from artifact
# ============================================================
def preprocess_tabular(bcva, cst, norm_stats):
    """
    Z-normalize using stats saved in model5 artifact.
    norm_stats = {'mean': [cst_mean, bcva_mean], 'std': [cst_std, bcva_std]}
    Note: feature order is [CST, BCVA] per training notebook.
    """
    cst_val = cst if cst is not None else norm_stats["mean"][0]
    bcva_val = bcva if bcva is not None else norm_stats["mean"][1]
    x = np.array([[cst_val, bcva_val]], dtype=np.float32)
    mean = np.array(norm_stats["mean"], dtype=np.float32)
    std = np.array(norm_stats["std"], dtype=np.float32)
    return (x - mean) / std  # (1, 2) numpy array


# ============================================================
# XAI: Heatmap post-processing
# ============================================================
def sharpen_and_smooth_heatmap(hm_3d, percentile=SHARPEN_PERCENTILE, sigma=SHARPEN_SIGMA):
    out = np.zeros_like(hm_3d)
    for s in range(hm_3d.shape[0]):
        h = hm_3d[s]
        thresh = np.percentile(h, percentile)
        h = np.clip(h - thresh, 0, None)
        h = gaussian_filter(h, sigma=sigma)
        out[s] = h
    if out.max() > 1e-8:
        out = out / out.max()
    return out


def pick_topk_nonadjacent(slice_scores, k=3, gap=3):
    ranked = np.argsort(slice_scores)[::-1]
    topk = []
    for idx in ranked:
        idx = int(idx)
        if all(abs(idx - t) >= gap for t in topk):
            topk.append(idx)
        if len(topk) == k:
            break
    if len(topk) < k:
        topk = [int(x) for x in np.argsort(slice_scores)[-k:][::-1]]
    return sorted(topk, key=lambda x: slice_scores[x], reverse=True)
