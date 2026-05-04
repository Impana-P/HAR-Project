import torch
import torch.nn as nn
import torchvision.models as models

class Model(nn.Module):
    def __init__(self):
        super().__init__()

        # 🔹 Load pretrained MobileNetV2
        backbone = models.mobilenet_v2(weights="DEFAULT")
        self.cnn = backbone.features

        # 🔹 Freeze backbone (IMPORTANT for small dataset)
        for param in self.cnn.parameters():
            param.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d((1,1))

        # 🔹 Feature layers
        self.fc_v = nn.Linear(1280, 128)
        self.fc_s = nn.Linear(75, 128)

        # 🔹 Fusion classifier
        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 27)
        )

    def forward(self, v, s):
        # v shape: (B, T, C, H, W)
        # s shape: (B, T, 75)

        B, T, C, H, W = v.shape

        # 🔹 Video branch
        v = v.reshape(B*T, C, H, W)
        v = self.cnn(v)
        v = self.pool(v)
        v = v.view(B, T, -1)
        v = v.mean(dim=1)      # temporal pooling
        v = self.fc_v(v)

        # 🔹 Skeleton branch
        s = s.float()
        s = s.mean(dim=1)
        s = self.fc_s(s)

        # 🔹 Fusion
        x = torch.cat([v, s], dim=1)

        return self.fc(x)