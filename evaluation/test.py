import torch
from PIL import Image
import torchvision.transforms as transforms
from models.cnn_model import DeepfakeCNN

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepfakeCNN().to(device)
model.load_state_dict(torch.load("models/trained/best_model.pth"))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    output = model(image)
    _, predicted = torch.max(output, 1)

    return "FAKE" if predicted.item() == 1 else "REAL"


# TEST IMAGE (change path)
result = predict("test.png")
print("Prediction:", result)