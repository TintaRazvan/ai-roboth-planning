import cv2
import numpy as np

idx = 0
input_color_path = f"dataset/inputs_color/{idx}.png"
label_path = f"dataset/labels/{idx}.png"
out_path = f"dataset/gt_overlay_{idx}.png"

color_img = cv2.imread(input_color_path)
label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)

# label e 0..255; path e unde > 0
mask = label > 0
color_img[mask] = (255, 0, 0)  # albastru = path ground truth

cv2.imwrite(out_path, color_img)
print("Saved:", out_path, "| path_pixels:", int(mask.sum()))
