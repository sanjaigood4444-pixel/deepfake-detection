import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class HybridModel(nn.Module):
    def __init__(self):
        super(HybridModel, self).__init__()

        self.cnn1 = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.cnn1.fc = nn.Identity()

        self.cnn2 = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.cnn2.fc = nn.Identity()

        self.fc = nn.Linear(512 * 2, 2)

    def forward(self, x1, x2):
        f1 = self.cnn1(x1)   # spatial features
        f2 = self.cnn2(x2)   # frequency features

        # 🔥 Proper fusion
        combined = torch.cat([f1, f2], dim=1)

        combined = nn.functional.relu(
            nn.functional.normalize(combined)
        )

        out = self.fc(combined)
        return out

      