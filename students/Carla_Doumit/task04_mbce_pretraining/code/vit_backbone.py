import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class ViTB16(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = vit_b_16(weights=weights)
        self.backbone.heads = nn.Identity()
        self.feature_dim = 768

        for param in self.backbone.parameters():
            param.requires_grad = False

        for block in list(self.backbone.encoder.layers)[-2:]:
            for param in block.parameters():
                param.requires_grad = True

        for param in self.backbone.encoder.ln.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)
