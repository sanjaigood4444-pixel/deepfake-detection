import torch.nn as nn
import torchvision.models as models

class DeepfakeCNN(nn.Module):
    def __init__(self):
        super(DeepfakeCNN, self).__init__()

        self.model = models.resnet18(pretrained=True)

        # Change last layer
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)

    def forward(self, x):
        return self.model(x)