import torch
from torch.utils.data import DataLoader
from preprocessing.dataset_loader import DeepfakeDataset
from models.fusion_model import HybridModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = DeepfakeDataset("data/raw/train")
loader = DataLoader(dataset, batch_size=32, shuffle=False)

model = HybridModel().to(device)
model.load_state_dict(torch.load("models/trained/best_model.pth", map_location=device))
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, fft_images, labels in loader:
        images = images.to(device)
        fft_images = fft_images.to(device)
        labels = labels.to(device)

        outputs = model(images, fft_images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"\n✅ Accuracy: {accuracy:.2f}%")