import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys


sys.path.append(os.getcwd())
from src.dataset import get_dataloader
from src.model import PathPlanningCNN

def dice_loss(pred, target):
    pred = torch.sigmoid(pred)
    smooth = 1e-6
    iflat = pred.view(-1)
    tflat = target.view(-1)
    intersection = (iflat * tflat).sum()
    return 1 - ((2. * intersection + smooth) / (iflat.sum() + tflat.sum() + smooth))

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    

    
    batch_size = 16
    epochs = 150 
    lr = 0.0005  
    
    dataloader = get_dataloader("dataset/inputs_rgb", "dataset/labels", batch_size=batch_size)
    model = PathPlanningCNN().to(device)

   
    if os.path.exists("path_planning_cnn.pth"):
        model.load_state_dict(torch.load("path_planning_cnn.pth", map_location=device))

    
    criterion_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([30.0]).to(device))
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        collision_loss_total = 0.0

        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            
            out = model(x)
            
            
            loss_path = criterion_bce(out, y) + dice_loss(out, y)
            
            
            obstacles = x[:, 0:1, :, :] 
            probs = torch.sigmoid(out)
            
            collision_penalty = (probs * obstacles).mean() * 100.0 
            
            total_loss = loss_path + collision_penalty
            
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
            collision_loss_total += collision_penalty.item()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            avg_l = epoch_loss / len(dataloader)
            avg_c = collision_loss_total / len(dataloader)
            print(f"Epoca [{epoch+1}/{epochs}] | Loss Total: {avg_l:.4f} | Penalizare Coliziuni: {avg_c:.4f}")

    torch.save(model.state_dict(), "path_planning_cnn.pth")
    
if __name__ == "__main__":
    train()