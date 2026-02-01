import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class PathPlanningDataset(Dataset):
    def __init__(self, input_dir, label_dir, transform=None):
        self.input_dir = input_dir
        self.label_dir = label_dir
        self.transform = transform
        self.inputs = sorted(os.listdir(input_dir))
        self.labels = sorted(os.listdir(label_dir))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        input_path = os.path.join(self.input_dir, self.inputs[idx])
        input_img = Image.open(input_path).convert('L')  # grayscale
        label_path = os.path.join(self.label_dir, self.labels[idx])
        label_img = Image.open(label_path).convert('L')

        if self.transform:
            input_tensor = self.transform(input_img)
            label_tensor = self.transform(label_img)
        else:
            input_tensor = transforms.ToTensor()(input_img)
            label_tensor = transforms.ToTensor()(label_img)

        return input_tensor, label_tensor

def get_dataloader(input_dir, label_dir, batch_size=8, shuffle=True):
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = PathPlanningDataset(input_dir, label_dir, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
