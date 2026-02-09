import os
import cv2
import numpy as np

IDX = 0
out_dir = "dataset/presentation"
os.makedirs(out_dir, exist_ok=True)


in_gray_path   = f"dataset/inputs_gray/{IDX}.png"
in_color_path  = f"dataset/inputs_color/{IDX}.png"
pred_mask_path = f"dataset/pred_mask_{IDX}.png"


gray = cv2.imread(in_gray_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0


obstacles = (gray > 0.9).astype(np.uint8)

initial = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
initial[obstacles == 1] = (255, 255, 255) 
initial[obstacles == 0] = (0, 0, 0)        

cv2.imwrite(os.path.join(out_dir, f"{IDX}_1_initial_map.png"), initial)


sg = cv2.imread(in_color_path)
if sg is None:
    raise FileNotFoundError(f"Nu pot citi {in_color_path}")

cv2.imwrite(os.path.join(out_dir, f"{IDX}_2_start_goal.png"), sg)


mask = cv2.imread(pred_mask_path, cv2.IMREAD_GRAYSCALE)



edges = cv2.Canny(mask, 50, 150)

final_img = sg.copy()
final_img[edges > 0] = (255, 0, 0)  

cv2.imwrite(os.path.join(out_dir, f"{IDX}_3_final_result.png"), final_img)

print("Saved in:", out_dir)
print("1) initial:", f"{IDX}_1_initial_map.png")
print("2) start-goal:", f"{IDX}_2_start_goal.png")
print("3) final:", f"{IDX}_3_final_result.png")
