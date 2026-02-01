import os
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.model import PathPlanningCNN

# =========================
# SETARI
# =========================
idx = 0
model_path = "path_planning_cnn.pth"

input_gray_path  = f"dataset/inputs_gray/{idx}.png"
input_color_path = f"dataset/inputs_color/{idx}.png"
label_path       = f"dataset/labels/{idx}.png"

out_pred = f"dataset/pred_overlay_{idx}.png"
out_gt   = f"dataset/gt_overlay_{idx}.png"
out_heat = f"dataset/pred_heat_{idx}.png"
out_mask = f"dataset/pred_mask_{idx}.png"

device = torch.device("cpu")

# =========================
# INCARCA MODEL
# =========================
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Nu gasesc {model_path}. Ruleaza intai: python -m src.train")

model = PathPlanningCNN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# =========================
# INCARCA INPUT
# =========================
if not os.path.exists(input_gray_path):
    raise FileNotFoundError(f"Nu gasesc {input_gray_path}. Ruleaza intai: python generate_dataset.py")

img = Image.open(input_gray_path).convert("L")
x = transforms.ToTensor()(img).unsqueeze(0).to(device)  # [1,1,H,W]

# =========================
# PREDICT
# =========================
with torch.no_grad():
    logits = model(x).squeeze().cpu().numpy()  # [H,W] logits

probs = 1 / (1 + np.exp(-logits))              # sigmoid => [0..1]
print("PRED probs: max=", float(probs.max()), "mean=", float(probs.mean()))

# =========================
# LOAD BASE + GT
# =========================
base = cv2.imread(input_color_path)
if base is None:
    raise FileNotFoundError(f"Nu pot citi {input_color_path}")

label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
if label is None:
    raise FileNotFoundError(f"Nu pot citi {label_path}")

gt = (label > 0).astype(np.uint8)
gt_pixels = int(gt.sum())

# =========================
# THRESHOLD AUTOMAT
# (alege prag astfel incat pred sa aiba ~ gt_pixels pixeli)
# =========================
flat = probs.flatten()
k = max(1, min(len(flat) - 1, gt_pixels))

thr = np.partition(flat, len(flat) - k)[len(flat) - k]
pred = (probs >= thr).astype(np.uint8)

print("AUTO threshold:", float(thr), "| pred_pixels:", int(pred.sum()), "| gt_pixels:", gt_pixels)

# =========================
# SALVARE MASCA PRED
# =========================
cv2.imwrite(out_mask, (pred * 255).astype(np.uint8))
print("Saved:", out_mask)

# =========================
# OVERLAY PRED
# =========================
pred_img = base.copy()
pred_img[pred == 1] = (255, 0, 0)  # albastru (BGR)
cv2.imwrite(out_pred, pred_img)
print("Saved:", out_pred)

# =========================
# OVERLAY GT
# =========================
gt_img = base.copy()
gt_img[gt == 1] = (255, 0, 0)
cv2.imwrite(out_gt, gt_img)
print("Saved:", out_gt)

# =========================
# HEATMAP
# =========================
heat = (probs * 255).clip(0, 255).astype(np.uint8)
heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
blend = cv2.addWeighted(base, 0.7, heat, 0.3, 0)
cv2.imwrite(out_heat, blend)
print("Saved:", out_heat)
