import torch
import cv2
import numpy as np
import os
import sys
from PIL import Image
from torchvision import transforms

# Ne asigurăm că rădăcina proiectului este în calea de căutare
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from src.model import PathPlanningCNN

def run_test(idx=0):
    """
    Încarcă modelul și rulează o predicție simplă pe o imagine RGB.
    """
    # 1. Configurare device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "path_planning_cnn.pth"
    
    # 2. Căi fișiere
    input_path = os.path.join("dataset", "inputs_rgb", f"{idx}.png")
    output_path = os.path.join("dataset", f"test_output_{idx}.png")

    print(f"--- Diagnostic Test Model ---")
    
    # 3. Verificări existență
    if not os.path.exists(model_path):
        print(f"❌ EROARE: Nu am găsit fișierul modelului '{model_path}'.")
        return
    if not os.path.exists(input_path):
        print(f"❌ EROARE: Nu am găsit imaginea de input '{input_path}'.")
        return

    # 4. Încărcare model (U-Net RGB)
    try:
        model = PathPlanningCNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"✅ Model încărcat cu succes pe {device}.")
    except Exception as e:
        print(f"❌ EROARE la inițializarea modelului: {e}")
        return

    # 5. Procesare imagine input
    img_pil = Image.open(input_path).convert('RGB')
    input_tensor = transforms.ToTensor()(img_pil).unsqueeze(0).to(device)

    # 6. Predicție AI
    with torch.no_grad():
        output = model(input_tensor)
        # Aplicăm sigmoid pentru a transforma ieșirea în probabilități (0-1)
        probs = torch.sigmoid(output).squeeze().cpu().numpy()

    # 7. Vizualizare rezultate
    # Mască binară (pixelii unde AI-ul e convins că e drum)
    mask = (probs > 0.5).astype(np.uint8) * 255
    
    # Citim imaginea originală pentru fundal
    original_img = cv2.imread(input_path)
    
    # Overlay: Punem masca peste imaginea originală cu culoarea albastră
    overlay = original_img.copy()
    overlay[mask > 0] = (255, 0, 0) # Albastru (BGR)

    # 8. Salvare
    cv2.imwrite(output_path, overlay)
    print(f"✅ Predicție finalizată! Imaginea a fost salvată în: {output_path}")
    print(f"📈 Încredere maximă detectată pe drum: {probs.max():.4f}")

if __name__ == "__main__":
    # Poți schimba indexul aici pentru a testa alte hărți
    run_test(idx=0)