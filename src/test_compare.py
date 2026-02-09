import torch
import cv2
import numpy as np
import os
import sys
from PIL import Image
from torchvision import transforms


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from src.model import PathPlanningCNN

def test_and_visualize(idx=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "path_planning_cnn.pth"
    
    input_path = os.path.join("dataset", "inputs_rgb", f"{idx}.png")
    bg_path = os.path.join("dataset", "vis_2_sg", f"{idx}.png")
    output_path = os.path.join("dataset", f"ai_prediction_{idx}.png")

    if not os.path.exists(model_path) or not os.path.exists(input_path):
        
        return

    
    model = PathPlanningCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    
    img_pil = Image.open(input_path).convert('RGB')
    input_np = np.array(img_pil)
    
    
    start_pos = np.unravel_index(np.argmax(input_np[:, :, 1]), input_np[:, :, 1].shape)
    goal_pos = np.unravel_index(np.argmax(input_np[:, :, 2]), input_np[:, :, 2].shape)

    input_tensor = transforms.ToTensor()(img_pil).unsqueeze(0).to(device)

    
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.sigmoid(output).squeeze().cpu().numpy()

   
    threshold = 0.5
    mask = (probs > threshold).astype(np.uint8) * 255
    
    if cv2.countNonZero(mask) < 5: 
        threshold = 0.3 
        mask = (probs > threshold).astype(np.uint8) * 255

    
    skeleton = np.zeros(mask.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp_mask = mask.copy()
    while True:
        eroded = cv2.erode(temp_mask, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(temp_mask, temp)
        skeleton = cv2.bitwise_or(skeleton, temp)
        temp_mask = eroded.copy()
        if cv2.countNonZero(temp_mask) == 0:
            break

    
    res_img = cv2.imread(bg_path)
    if res_img is None:
        res_img = cv2.cvtColor(input_np, cv2.COLOR_RGB2BGR)

    
    if cv2.countNonZero(skeleton) > 0:
        
        thick_path = cv2.dilate(skeleton, np.ones((2, 2), np.uint8))
        
        
        glow_mask = cv2.GaussianBlur(thick_path.astype(float), (3, 3), 0)
        glow_mask = np.clip(glow_mask / 255.0, 0, 1)

        
        path_color = np.array([255, 180, 0], dtype=np.uint8) 

        
        for c in range(3):
            res_img[:, :, c] = (res_img[:, :, c] * (1 - glow_mask) + path_color[c] * glow_mask).astype(np.uint8)

    
    cv2.circle(res_img, (start_pos[1], start_pos[0]), 5, (0, 0, 0), -1, cv2.LINE_AA) 
    cv2.circle(res_img, (start_pos[1], start_pos[0]), 4, (0, 255, 0), -1, cv2.LINE_AA) 
    
    
    cv2.circle(res_img, (goal_pos[1], goal_pos[0]), 5, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(res_img, (goal_pos[1], goal_pos[0]), 4, (0, 0, 255), -1, cv2.LINE_AA) 

    
    cv2.imwrite(output_path, res_img)
    

if __name__ == "__main__":
    test_and_visualize(idx=0)