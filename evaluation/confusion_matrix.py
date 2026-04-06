import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from preprocessing.dataset_loader import DeepfakeDataset
from models.fusion_model import HybridModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
dataset = DeepfakeDataset("data/raw/train")
loader = DataLoader(dataset, batch_size=32, shuffle=False)

# Load model
model = HybridModel().to(device)
model.load_state_dict(torch.load("models/trained/best_model.pth", map_location=device))
model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, fft_images, labels in loader:
        images = images.to(device)
        fft_images = fft_images.to(device)

        outputs = model(images, fft_images)
        _, predicted = torch.max(outputs, 1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

# Plot
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
disp.plot()

plt.title("Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png")
plt.show()