import os
import cv2
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
from preprocessing.fft_transform import compute_fft

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir):
        self.image_paths = []
        self.labels = []

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        # Real images
        real_path = os.path.join(root_dir, "real")
        for img in os.listdir(real_path):
            self.image_paths.append(os.path.join(real_path, img))
            self.labels.append(0)

        # Fake images
        fake_path = os.path.join(root_dir, "fake")
        for img in os.listdir(fake_path):
            self.image_paths.append(os.path.join(fake_path, img))
            self.labels.append(1)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        image = cv2.imread(img_path)
        image = cv2.resize(image, (224, 224))

        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Spatial image
        img_rgb = self.transform(Image.fromarray(img_rgb))

        # FFT image
        fft_img = compute_fft(image)
        fft_img = Image.fromarray(fft_img)
        fft_img = fft_img.convert("RGB")   # 🔥 FIX
        fft_img = self.transform(fft_img)

        label = self.labels[idx]

        return img_rgb, fft_img, label