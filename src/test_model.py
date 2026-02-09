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

def run_test(idx=0):
    
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "path_planning_cnn.pth"
    
   
    input_path = os.path.join("dataset", "inputs_rgb", f"{idx}.png")
    output_path = os.path.join("dataset", f"test_output_{idx}.png")

   
    
    
    if not os.path.exists(model_path):
        return
    if not os.path.exists(input_path):
        return

    
    try:
        model = PathPlanningCNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    except Exception as e:
        return

    
    img_pil = Image.open(input_path).convert('RGB')
    input_tensor = transforms.ToTensor()(img_pil).unsqueeze(0).to(device)

    
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.sigmoid(output).squeeze().cpu().numpy()

    
    mask = (probs > 0.5).astype(np.uint8) * 255
    
    
    original_img = cv2.imread(input_path)
    
    
    overlay = original_img.copy()
    overlay[mask > 0] = (255, 0, 0) 

    
    cv2.imwrite(output_path, overlay)
    

if __name__ == "__main__":
    run_test(idx=0)