import torch
from torch.utils.data import DataLoader
from preprocessing.dataset_loader import DeepfakeDataset
from models.fusion_model import HybridModel
import torch.nn as nn
import torch.optim as optim

print("🚀 Starting training script...")

# Load dataset
train_dataset = DeepfakeDataset("data/raw/train")
print("✅ Dataset loaded:", len(train_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)
print("✅ DataLoader ready")

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Using device:", device)

# Model
model = HybridModel().to(device)
print("✅ Hybrid Model loaded")

# Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("🔥 Starting training loop...")

epochs = 5

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch_idx, (images, fft_images, labels) in enumerate(train_loader):
        images = images.to(device)
        fft_images = fft_images.to(device)
        labels = labels.to(device)

        outputs = model(images, fft_images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 20 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")

    print(f"Epoch [{epoch+1}/{epochs}], Total Loss: {total_loss:.4f}")

# Save model
torch.save(model.state_dict(), "models/trained/best_model.pth")

print("✅ Hybrid Training Complete!")