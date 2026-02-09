import torch
import cv2
import numpy as np
import os
import sys
from PIL import Image
from torchvision import transforms

# Setam calea pentru importuri corecte
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from src.model import PathPlanningCNN

def run_batch_test(num_images=10):
    """
    Proceseaza un numar de imagini si salveaza rezultatele intr-un folder dedicat.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "path_planning_cnn.pth"
    
    # Cream un folder pentru rezultatele colective
    output_folder = os.path.join("dataset", "results_batch")
    os.makedirs(output_folder, exist_ok=True)

    if not os.path.exists(model_path):
        print("❌ EROARE: Modelul nu a fost gasit!")
        return

    # Incarcam modelul
    model = PathPlanningCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"🚀 Incepem procesarea a {num_images} harti...")

    for idx in range(num_images):
        input_path = os.path.join("dataset", "inputs_rgb", f"{idx}.png")
        bg_path = os.path.join("dataset", "vis_2_sg", f"{idx}.png")
        
        if not os.path.exists(input_path):
            continue

        # 1. Pregatire date
        img_pil = Image.open(input_path).convert('RGB')
        input_np = np.array(img_pil)
        
        # Detectie puncte Start/Goal pentru marcaje
        start_pos = np.unravel_index(np.argmax(input_np[:, :, 1]), input_np[:, :, 1].shape)
        goal_pos = np.unravel_index(np.argmax(input_np[:, :, 2]), input_np[:, :, 2].shape)

        input_tensor = transforms.ToTensor()(img_pil).unsqueeze(0).to(device)

        # 2. Predictie
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.sigmoid(output).squeeze().cpu().numpy()

        # 3. Post-procesare (Skeletonization)
        mask = (probs > 0.55).astype(np.uint8) * 255
        skeleton = np.zeros(mask.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        temp_mask = mask.copy()
        
        while True:
            eroded = cv2.erode(temp_mask, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(temp_mask, temp)
            skeleton = cv2.bitwise_or(skeleton, temp)
            temp_mask = eroded.copy()
            if cv2.countNonZero(temp_mask) == 0: break

        # 4. Vizualizare cu efectul "Glow" pe care l-ai apreciat
        res_img = cv2.imread(bg_path)
        if res_img is None:
            res_img = cv2.cvtColor(input_np, cv2.COLOR_RGB2BGR)

        if cv2.countNonZero(skeleton) > 0:
            thick_path = cv2.dilate(skeleton, np.ones((2, 2), np.uint8))
            glow_mask = cv2.GaussianBlur(thick_path.astype(float), (3, 3), 0)
            glow_mask = np.clip(glow_mask / 255.0, 0, 1)
            path_color = np.array([255, 180, 0], dtype=np.uint8) # Neon Blue
            
            for c in range(3):
                res_img[:, :, c] = (res_img[:, :, c] * (1 - glow_mask) + path_color[c] * glow_mask).astype(np.uint8)

        # 5. Marcaje Start/Stop
        for pos, color in [(start_pos, (0, 255, 0)), (goal_pos, (0, 0, 255))]:
            cv2.circle(res_img, (pos[1], pos[0]), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(res_img, (pos[1], pos[0]), 4, color, -1, cv2.LINE_AA)

        # 6. Salvare
        cv2.imwrite(os.path.join(output_folder, f"result_{idx}.png"), res_img)
        if (idx + 1) % 5 == 0:
            print(f"Progres: {idx + 1}/{num_images} harti finalizate.")

    print(f"\n✅ GATA! Toate rezultatele sunt in folderul: {output_folder}")

if __name__ == "__main__":
    # Poti schimba aici numarul de harti pe care vrei sa le vezi
    run_batch_test(num_images=20)