import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class PathDataset(Dataset):
    def __init__(self, input_dir, label_dir):
        self.input_dir = input_dir
        self.label_dir = label_dir
        self.images = sorted([f for f in os.listdir(input_dir) if f.endswith('.png')])
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        # Forțăm RGB (3 canale) pentru a rezolva eroarea de "1 channel vs 3 channels"
        img = Image.open(os.path.join(self.input_dir, img_name)).convert('RGB')
        # Label-ul rămâne Grayscale (1 canal)
        lbl = Image.open(os.path.join(self.label_dir, img_name)).convert('L')
        
        return self.transform(img), self.transform(lbl)

def get_dataloader(input_dir, label_dir, batch_size=16, shuffle=True):
    dataset = PathDataset(input_dir, label_dir)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)