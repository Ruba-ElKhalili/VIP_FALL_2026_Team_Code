from mbce.models.mbce import MBCE
from mbce.models.vit_backbone import ViTB16

class ViTMBCE(MBCE):
    def __init__(self, pretrained=True):
        super().__init__(pretrained=False, dim=768)

        # Replace ResNet-50 with ViT-B/16
        self.encoder = ViTB16(pretrained=pretrained)
        self.feature_dim = 768
