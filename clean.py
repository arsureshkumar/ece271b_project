import os
import numpy as np
import pandas as pd
import torch
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# ---------------- config ----------------
CSV_ROOT = "data/nyu_data/data"
CSV_NAME = "nyu2_test.csv"

N = 50  # images per sweep

NOISE_LEVELS = [0, 5, 10, 15, 20, 30, 40]          # sigma in RGB pixel space (0..255)
SEVERITY_LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8]         # 0..1

MIN_DEPTH_M = 0.1
MAX_DEPTH_M = 10.0

MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
# ---------------------------------------

# -------- data --------
csv_path = os.path.join(CSV_ROOT, CSV_NAME)
df = pd.read_csv(csv_path)

if {"image", "depth"}.issubset(df.columns):
    img_col, depth_col = "image", "depth"
elif {"rgb", "depth"}.issubset(df.columns):
    img_col, depth_col = "rgb", "depth"
else:
    img_col, depth_col = df.columns[0], df.columns[1]

def resolve_path(p: str) -> str:
    p = str(p)
    if os.path.exists(p):
        return p
    p2 = os.path.join(CSV_ROOT, p)
    if os.path.exists(p2):
        return p2
    if p.startswith("data/"):
        stripped = p[len("data/"):]
        p3 = os.path.join(CSV_ROOT, stripped)
        if os.path.exists(p3):
            return p3
        parent = os.path.dirname(CSV_ROOT)
        p4 = os.path.join(parent, stripped)
        if os.path.exists(p4):
            return p4
    raise FileNotFoundError(f"Could not resolve: {p}")

def read_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def read_depth_meters(path: str) -> np.ndarray:
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(path)
    d = d.astype(np.float32)
    # NYU often stores uint16 mm in PNG -> meters
    if d.max() > 100:
        d = d / 1000.0
    return d

# -------- model --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForDepthEstimation.from_pretrained(MODEL_NAME).to(device).eval()
print("Device:", device)
print("CSV:", csv_path)
print("Cols:", img_col, depth_col)

def infer_depth(pil_img: Image.Image) -> np.ndarray:
    x = processor(images=pil_img, return_tensors="pt").to(device)  # internal normalization
    with torch.inference_mode():
        pred = model(**x).predicted_depth  # [1,h,w], relative
    pred = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=pil_img.size[::-1], mode="bicubic", align_corners=False
    ).squeeze()
    return pred.detach().cpu().numpy().astype(np.float32)

def scale_shift_align(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    p = pred[mask].reshape(-1, 1)
    g = gt[mask].reshape(-1, 1)
    A = np.concatenate([p, np.ones_like(p)], axis=1)
    x, *_ = np.linalg.lstsq(A, g, rcond=None)  # [2,1]
    a = float(x[0, 0])
    b = float(x[1, 0])
    return a * pred + b

def compute_metrics(pred_m: np.ndarray, gt_m: np.ndarray, mask: np.ndarray):
    p = pred_m[mask]
    g = gt_m[mask]
    eps = 1e-6
    p = np.clip(p, eps, None)
    g = np.clip(g, eps, None)

    abs_rel = float(np.mean(np.abs(g - p) / g))
    rmse = float(np.sqrt(np.mean((g - p) ** 2)))
    rmse_log = float(np.sqrt(np.mean((np.log(g) - np.log(p)) ** 2)))

    ratio = np.maximum(g / p, p / g)
    d1 = float(np.mean(ratio < 1.25))
    d2 = float(np.mean(ratio < 1.25 ** 2))
    d3 = float(np.mean(ratio < 1.25 ** 3))
    return abs_rel, rmse, rmse_log, d1, d2, d3

def valid_mask(gt_m: np.ndarray):
    return (gt_m > MIN_DEPTH_M) & (gt_m < MAX_DEPTH_M) & np.isfinite(gt_m)

# -------- corruptions (operate on uint8 RGB 0..255) --------
def add_gaussian_noise(img_np_u8: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.normal(0, sigma, img_np_u8.shape).astype(np.float32)
    out = img_np_u8.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)

def apply_fog(img_np_u8: np.ndarray, severity: float, A: float = 255.0) -> np.ndarray:
    I = img_np_u8.astype(np.float32)
    t = 1.0 - 0.8 * severity  # lower t => heavier fog
    out = I * t + A * (1 - t)
    return np.clip(out, 0, 255).astype(np.uint8)

def apply_low_light(img_np_u8: np.ndarray, severity: float) -> np.ndarray:
    I = img_np_u8.astype(np.float32) / 255.0  # normalized to [0,1]
    alpha = 1.0 - 0.7 * severity              # brightness
    gamma = 1.0 + 2.0 * severity              # gamma (>1 darkens)
    I = np.power(np.clip(I * alpha, 0, 1), gamma)
    sigma = 0.01 + 0.04 * severity            # sensor-ish noise in [0,1]
    I = I + np.random.normal(0, sigma, I.shape).astype(np.float32)
    return (np.clip(I, 0, 1) * 255).astype(np.uint8)

# -------- evaluation helpers --------
def eval_on_first_n(transform_fn, levels, level_name="level"):
    """
    transform_fn: (rgb_u8_np, level) -> rgb_u8_np
    returns: levels list, metrics array [len(levels), 6] (AbsRel, RMSE, RMSE_log, d1, d2, d3)
    """
    rows = df.iloc[:N]
    out = []

    for lvl in levels:
        ms = []
        for _, r in tqdm(list(rows.iterrows()), total=len(rows), leave=False, desc=f"{level_name}={lvl}"):
            img_path = resolve_path(r[img_col])
            dep_path = resolve_path(r[depth_col])

            rgb = read_rgb(img_path)
            gt = read_depth_meters(dep_path)

            rgb_np = np.array(rgb)                          # uint8 0..255
            rgb_corrupt = transform_fn(rgb_np, lvl)         # uint8 0..255
            rgb_pil = Image.fromarray(rgb_corrupt)

            pred = infer_depth(rgb_pil)
            m = valid_mask(gt)
            if m.sum() < 100:
                continue

            pred_aligned = scale_shift_align(pred, gt, m)
            ms.append(compute_metrics(pred_aligned, gt, m))

        out.append(np.mean(np.array(ms), axis=0))
    return np.array(out)

# ------------------- run: gaussian noise -------------------
print("\n=== Gaussian noise sweep ===")
noise_metrics = eval_on_first_n(lambda im, s: add_gaussian_noise(im, float(s)),
                                NOISE_LEVELS, level_name="sigma")

# ------------------- run: fog -------------------
print("\n=== Fog sweep ===")
fog_metrics = eval_on_first_n(lambda im, sev: apply_fog(im, float(sev), A=255.0),
                              SEVERITY_LEVELS, level_name="sev")

# ------------------- run: low light -------------------
print("\n=== Low-light sweep ===")
low_metrics = eval_on_first_n(lambda im, sev: apply_low_light(im, float(sev)),
                              SEVERITY_LEVELS, level_name="sev")

# -------- plots (one figure per metric, no custom colors) --------
metric_names = ["AbsRel", "RMSE", "RMSE_log", "d1", "d2", "d3"]

def plot_metric(x, y, xlabel, ylabel, title):
    plt.figure()
    plt.plot(x, y, marker="o")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.show()

# Noise plots
plot_metric(NOISE_LEVELS, noise_metrics[:, 0], "Gaussian noise σ (pixel units)", "AbsRel", "Noise: AbsRel vs σ")
plot_metric(NOISE_LEVELS, noise_metrics[:, 1], "Gaussian noise σ (pixel units)", "RMSE (m)", "Noise: RMSE vs σ")
plot_metric(NOISE_LEVELS, noise_metrics[:, 3], "Gaussian noise σ (pixel units)", "δ1", "Noise: δ1 vs σ")

# Fog plots
plot_metric(SEVERITY_LEVELS, fog_metrics[:, 0], "Fog severity (0..1)", "AbsRel", "Fog: AbsRel vs severity")
plot_metric(SEVERITY_LEVELS, fog_metrics[:, 1], "Fog severity (0..1)", "RMSE (m)", "Fog: RMSE vs severity")
plot_metric(SEVERITY_LEVELS, fog_metrics[:, 3], "Fog severity (0..1)", "δ1", "Fog: δ1 vs severity")

# Low-light plots
plot_metric(SEVERITY_LEVELS, low_metrics[:, 0], "Low-light severity (0..1)", "AbsRel", "Low-light: AbsRel vs severity")
plot_metric(SEVERITY_LEVELS, low_metrics[:, 1], "Low-light severity (0..1)", "RMSE (m)", "Low-light: RMSE vs severity")
plot_metric(SEVERITY_LEVELS, low_metrics[:, 3], "Low-light severity (0..1)", "δ1", "Low-light: δ1 vs severity")

# quick printout
def print_table(levels, metrics, label):
    print(f"\n{label}")
    for lvl, m in zip(levels, metrics):
        print(f"{lvl:>6} | AbsRel {m[0]:.4f}  RMSE {m[1]:.4f}m  d1 {m[3]:.4f}")

print_table(NOISE_LEVELS, noise_metrics, "Noise (sigma)")
print_table(SEVERITY_LEVELS, fog_metrics, "Fog (severity)")
print_table(SEVERITY_LEVELS, low_metrics, "Low-light (severity)")