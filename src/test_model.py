import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from src.model import PathPlanningCNN

# --------------------------
# Setări
# --------------------------
model_path = "path_planning_cnn.pth"
input_color_path = "dataset/inputs_color/0.png"
input_gray_path  = "dataset/inputs_gray/0.png"
output_path      = "dataset/test_output.png"

# --------------------------
# Model
# --------------------------
device = torch.device("cpu")
model = PathPlanningCNN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# --------------------------
# Input
# --------------------------
input_img = Image.open(input_gray_path).convert('L')
transform = transforms.ToTensor()
input_tensor = transform(input_img).unsqueeze(0)

# --------------------------
# Predict
# --------------------------
with torch.no_grad():
   probs = 1 / (1 + np.exp(-output))    # sigmoid
print("Max prob:", probs.max(), "Mean prob:", probs.mean())

pred_path = (probs > 0.3).astype(np.uint8)

pred_path = (output > 0.1).astype(np.uint8)
print("Max output:", output.max())
print("Mean output:", output.mean())

# --------------------------
# Overlay path
# --------------------------
color_img = cv2.imread(input_color_path)
color_img[pred_path == 1] = (255, 0, 0)  # albastru

cv2.imwrite(output_path, color_img)
print(f"✔ Rezultat salvat în: {output_path}")
