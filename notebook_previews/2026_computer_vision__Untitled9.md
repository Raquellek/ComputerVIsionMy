# 2026_computer_vision/Untitled9.ipynb

Source notebook: [`2026_computer_vision/Untitled9.ipynb`](../2026_computer_vision/Untitled9.ipynb)

## Cell 1

```python
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
```

## Cell 2

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class KeypointDetectionAndClassification(nn.Module):
    def __init__(self, num_keypoints=17, num_classes=17):
        super(KeypointDetectionAndClassification, self).__init__()

        # Backbone: Pretrained ResNet-50
        self.backbone = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])

        # Fully connected layers for keypoint (x, y) positions
        self.fc_keypoints = nn.Sequential(
            nn.Linear(131072, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_keypoints * 2)
        )

        # Fully connected layers for keypoint classification
        self.fc_classifications = nn.Sequential(
            nn.Linear(131072, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_keypoints * num_classes),
            nn.Softmax(dim=-1)  # Assuming we want a probability distribution
        )

    def forward(self, x):
        # Extract features using the backbone
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        # print(features.shape)
        # Predict keypoint (x, y) positions
        keypoint_positions = self.fc_keypoints(features)

        # Predict keypoint classifications
        keypoint_classifications = self.fc_classifications(features)

        # Reshape classifications to (batch_size, num_keypoints, num_classes)
        keypoint_classifications = keypoint_classifications.view(-1, 17, 17)

        return keypoint_positions, keypoint_classifications

# Example usage:
num_keypoints = 17
num_classes = 17
model = KeypointDetectionAndClassification(num_keypoints, num_classes)

# Sample input (batch size of 1, 3 color channels, 256x256 image)
input_tensor = torch.randn(1, 3, 256, 256)

# Forward pass
keypoint_positions, keypoint_classifications = model(input_tensor)

print("Keypoint Positions:", keypoint_positions.shape)  # Expected: [1, 34]
print("Keypoint Classifications:", keypoint_classifications.shape)  # Expected: [1, 17, 3]
```

## Cell 3

```python
criterion_positions = nn.MSELoss()
criterion_classifications = nn.CrossEntropyLoss()

positions_loss = criterion_positions(predicted_positions, true_positions)
classifications_loss = criterion_classifications(predicted_classifications.view(-1, num_classes), true_labels.view(-1))

total_loss = positions_loss + classifications_loss
```

