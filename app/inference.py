import torch
from PIL import Image
import torchvision.transforms as transforms
import cv2
from models.fusion_model import HybridModel
from preprocessing.fft_transform import compute_fft

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridModel().to(device)
model.load_state_dict(torch.load("models/trained/best_model.pth", map_location=device))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict(image_path):
    # Read image
    image = cv2.imread(image_path)
    image = cv2.resize(image, (224, 224))

    # RGB
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_rgb = transform(Image.fromarray(img_rgb)).unsqueeze(0).to(device)

    # FFT
    fft_img = compute_fft(image)
    fft_img = Image.fromarray(fft_img).convert("RGB")
    fft_img = transform(fft_img).unsqueeze(0).to(device)

    # Prediction
    output = model(img_rgb, fft_img)
    probs = torch.softmax(output, dim=1)

    confidence = probs[0][1].item()
    prediction = "FAKE" if confidence > 0.5 else "REAL"

    return prediction, confidence