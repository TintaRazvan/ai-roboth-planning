import torch
import torch.nn as nn
import torch.optim as optim

from src.dataset import get_dataloader
from src.model import PathPlanningCNN

input_dir = "dataset/inputs_gray"
label_dir = "dataset/labels"

batch_size = 8
epochs = 30
lr = 1e-3

device = torch.device("cpu")

dataloader = get_dataloader(input_dir, label_dir, batch_size=batch_size, shuffle=True)

model = PathPlanningCNN().to(device)

# dezechilibru: path pixeli putini -> pos_weight mare
pos_weight = torch.tensor([5.0]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = optim.Adam(model.parameters(), lr=lr)

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        logits = model(inputs)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(dataloader)

    # debug: verificam daca modelul incepe sa produca probabilitati > 0.3
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        print(
            f"Epoch [{epoch+1}/{epochs}] Loss={avg_loss:.4f} | "
            f"prob_max={probs.max().item():.3f} prob_mean={probs.mean().item():.3f}"
        )

torch.save(model.state_dict(), "path_planning_cnn.pth")
print("Saved: path_planning_cnn.pth")
