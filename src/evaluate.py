import torch
import numpy as np
import os
import sys
import cv2
from PIL import Image
from torchvision import transforms

# Ne asigurăm că rădăcina proiectului este în path
sys.path.append(os.getcwd())
from src.model import PathPlanningCNN

def evaluate_model(num_tests=100):
    """
    Evaluează modelul pe un set de date și calculează statistici de performanță.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PathPlanningCNN().to(device)
    
    model_path = "path_planning_cnn.pth"
    if not os.path.exists(model_path):
        print(f"❌ EROARE: Fișierul {model_path} nu există!")
        return
        
    # Încărcăm modelul antrenat
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    metrics = {
        "total": 0,
        "reached_goal": 0,    # A ajuns la destinație (indiferent de coliziuni)
        "perfect_trips": 0,   # A ajuns la destinație ȘI are zero coliziuni
        "collisions_detected": 0, # Câte hărți au avut cel puțin o coliziune
        "total_collision_pixels": 0,
        "total_path_pixels": 0
    }
    
    print(f"📊 Evaluare începută pe {num_tests} hărți...")
    print("-" * 50)
    
    for i in range(num_tests):
        input_path = f"dataset/inputs_rgb/{i}.png"
        if not os.path.exists(input_path):
            continue
            
        # 1. Pregătire imagine
        img_pil = Image.open(input_path).convert('RGB')
        img_np = np.array(img_pil)
        input_tensor = transforms.ToTensor()(img_pil).unsqueeze(0).to(device)
        
        # 2. Extragere Obstacole (Canalul Roșu) și Goal (Canalul Albastru)
        # În setul nostru RGB: R=Obstacole, G=Start, B=Goal
        obstacles_mask = (img_np[:, :, 0] > 120).astype(np.uint8)
        goal_channel = img_np[:, :, 2]
        goal_pos = np.unravel_index(np.argmax(goal_channel), goal_channel.shape)
        
        # 3. Predicție AI
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.sigmoid(output).squeeze().cpu().numpy()
            
        # Generăm masca drumului (Prag de 0.5 pentru evaluare standard)
        path_mask = (probs > 0.5).astype(np.uint8)
        path_pixels = np.sum(path_mask)
        
        if path_pixels == 0:
            metrics["total"] += 1
            continue

        # 4. Calcul Coliziuni
        # Un pixel de coliziune este unde drumul se suprapune cu obstacolul
        collision_map = np.logical_and(path_mask, obstacles_mask)
        collision_count = np.sum(collision_map)
        
        # 5. Verificare dacă a ajuns la Goal
        # Verificăm dacă cel mai apropiat punct din drumul AI este la max 3.5 pixeli de Goal
        path_coords = np.argwhere(path_mask > 0)
        reached = False
        if len(path_coords) > 0:
            distances = np.sqrt(np.sum((path_coords - np.array(goal_pos))**2, axis=1))
            if np.min(distances) < 3.5:
                reached = True
        
        # Actualizare metrici
        metrics["total"] += 1
        metrics["total_path_pixels"] += path_pixels
        metrics["total_collision_pixels"] += collision_count
        
        if reached:
            metrics["reached_goal"] += 1
            if collision_count == 0:
                metrics["perfect_trips"] += 1
        
        if collision_count > 0:
            metrics["collisions_detected"] += 1

    # Afișare rezultate
    total = metrics["total"]
    if total == 0:
        print("⚠️ Nu am găsit imagini pentru testare în dataset/inputs_rgb/")
        return

    reach_rate = (metrics["reached_goal"] / total) * 100
    perfect_rate = (metrics["perfect_trips"] / total) * 100
    collision_map_rate = (metrics["collisions_detected"] / total) * 100
    
    avg_collision_px = metrics["total_collision_pixels"] / total
    
    print(f"📈 REZULTATE FINALE (pe {total} hărți):")
    print(f"🎯 Rata de succes (Reached Goal): {reach_rate:.2f}%")
    print(f"🛡️  Drumuri Perfecte (0 Coliziuni): {perfect_rate:.2f}%")
    print(f"💥 Hărți cu coliziuni: {collision_map_rate:.2f}%")
    print(f"📏 Media pixelilor de coliziune/hartă: {avg_collision_px:.2f}")
    print("-" * 50)
    
    # Diagnostic
    if reach_rate > 80 and perfect_rate < 20:
        print("💡 CONCLUZIE: AI-ul știe drumul, dar e 'neglijent'. Mărește penalizarea pentru obstacole.")
    elif reach_rate < 50:
        print("💡 CONCLUZIE: AI-ul nu a învățat încă să navigheze corect. Mai antrenează-l!")
    else:
        print("🔥 Modelul are o performanță echilibrată.")

if __name__ == "__main__":
    evaluate_model(100)