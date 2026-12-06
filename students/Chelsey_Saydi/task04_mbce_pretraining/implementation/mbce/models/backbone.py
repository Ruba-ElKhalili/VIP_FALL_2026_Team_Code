"""Shared ResNet-50 backbone for MBCE.

The paper uses a single shared ResNet-50 encoder, initialized with pretrained
(ImageNet) weights and truncated at the global average pooling layer, to embed
both the spatial view and the three spectral sub-band views into a common
``D = 2048`` dimensional feature space (Eqs. 13-14).
"""

import torch.nn as nn
import torchvision
from torchvision.models import resnet50


class ResNet50(nn.Module):
    """ResNet-50 feature extractor (no classification head).

    Parameters
    ----------
    pretrained : bool
        Load ImageNet-pretrained weights (default ``True``, as in the paper).
    """

    def __init__(self, pretrained=True):
        super().__init__()
        try:
            weights = (
                torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            )
            backbone = resnet50(weights=weights)
        except Exception:  # older torchvision fallback
            backbone = resnet50(pretrained=pretrained)

        self.feature_dim = backbone.fc.in_features  # 2048
        backbone.fc = nn.Identity()                 # drop classification head
        self.backbone = backbone

    # Expose the last convolutional stage so Grad-CAM can hook onto it.
    @property
    def layer4(self):
        return self.backbone.layer4

    def forward_features(self, x):
        """Return the pre-pooling feature map of shape (B, 2048, H', W')."""
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        return x

    def forward(self, x):
        """Return the global-average-pooled 2048-d embedding."""
        return self.backbone(x)


# ---------------------------------------------------------------------------
# Task 4: interchangeable pretrained image encoders
# ---------------------------------------------------------------------------
#
# Every encoder below follows the same small contract so MBCE can use any of
# them without further changes:
#
#   * ``forward(x)`` takes a normalized batch of shape (B, 3, H, W) and returns
#     one feature vector per image, shape (B, D).
#   * ``feature_dim``  -- D (not always 2048).
#   * ``input_size``, ``mean``, ``std`` -- what the pretrained weights expect.
#   * ``weights_id``   -- the exact pretrained checkpoint that was loaded.
#   * ``set_train_mode("partial" | "full")`` -- freezes all but the final part
#     of the encoder ("partial") or makes everything trainable ("full").
#
# In "partial" mode the frozen early layers run under ``torch.no_grad()``: no
# gradient is needed there, so this only saves memory and time. Frozen
# sub-modules are also kept in eval mode even when ``model.train()`` is called,
# so frozen BatchNorm running statistics never change.

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _EncoderBase(nn.Module):
    name = "base"

    def __init__(self):
        super().__init__()
        self.train_mode = "full"
        self._frozen_modules = []      # (name, module) kept in eval mode
        self._trainable_modules = []   # (name, module) updated in "partial"
        self._frozen_tail = []         # frozen modules *after* trainable ones

    # -- subclasses fill these in --------------------------------------------
    def _partial_split(self):
        """Return (frozen_prefix, trainable, frozen_tail) lists of (name, module)."""
        raise NotImplementedError

    def _forward_prefix(self, x):
        raise NotImplementedError

    def _forward_rest(self, h):
        raise NotImplementedError

    # -- shared logic ----------------------------------------------------------
    def set_train_mode(self, mode):
        if mode not in ("partial", "full"):
            raise ValueError(mode)
        self.train_mode = mode
        prefix, trainable, tail = (self._real_names(x) for x in self._partial_split())
        if mode == "full":
            for p in self.parameters():
                p.requires_grad_(True)
            self._frozen_modules = []
            self._trainable_modules = [("", self)]
            self._frozen_tail = []
        else:
            for p in self.parameters():
                p.requires_grad_(False)
            for _, m in trainable:
                for p in m.parameters():
                    p.requires_grad_(True)
            self._frozen_modules = prefix + tail
            self._trainable_modules = trainable
            self._frozen_tail = tail
        self.train(self.training)
        return self

    def _real_names(self, items):
        """Replace descriptive labels with the module's exact attribute path."""
        path = {id(m): n for n, m in self.named_modules()}
        out = []
        for label, m in items:
            note = label[label.index(" ("):] if " (" in label else ""
            out.append((path.get(id(m), label.split(" (")[0]) + note, m))
        return out

    def trainable_module_names(self):
        return [n for n, _ in self._trainable_modules]

    def frozen_module_names(self):
        return [n for n, _ in self._frozen_modules]

    def train(self, mode=True):
        super().train(mode)
        for _, m in self._frozen_modules:
            m.eval()   # keeps frozen BatchNorm statistics fixed
        return self

    def forward(self, x):
        if self.train_mode == "partial":
            with torch.no_grad():
                h = self._forward_prefix(x)
            h = h.detach()
        else:
            h = self._forward_prefix(x)
        return self._forward_rest(h)


class ResNet50Encoder(_EncoderBase):
    """ImageNet ResNet-50 (as in MBCE). Vector = global average pool, D=2048."""

    name = "resnet50"
    input_size = 256
    mean, std = IMAGENET_MEAN, IMAGENET_STD
    weights_id = "torchvision ResNet50_Weights.IMAGENET1K_V2"
    vector_source = "global average pooling of the layer4 feature map"

    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        self.feature_dim = backbone.fc.in_features   # 2048
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.set_train_mode("full")

    @property
    def layer4(self):
        return self.backbone.layer4

    def _partial_split(self):
        b = self.backbone
        prefix = [(f"backbone.{n}", getattr(b, n))
                  for n in ("conv1", "bn1", "layer1", "layer2", "layer3")]
        return prefix, [("backbone.layer4", b.layer4)], []

    def _forward_prefix(self, x):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        return b.layer3(b.layer2(b.layer1(x)))

    def _forward_rest(self, h):
        b = self.backbone
        return torch.flatten(b.avgpool(b.layer4(h)), 1)


class ViTB16Encoder(_EncoderBase):
    """ImageNet ViT-B/16 (torchvision). Vector = final [CLS] token, D=768."""

    name = "vit_b16"
    input_size = 224
    mean, std = IMAGENET_MEAN, IMAGENET_STD
    weights_id = "torchvision ViT_B_16_Weights.IMAGENET1K_V1"
    vector_source = "[CLS] token after the final LayerNorm (encoder.ln)"

    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        self.feature_dim = vit.hidden_dim                 # 768
        vit.heads = nn.Identity()                         # drop ImageNet classifier
        self.vit = vit
        self.set_train_mode("full")

    def _partial_split(self):
        enc = self.vit.encoder
        n = len(enc.layers)
        prefix = [("vit.conv_proj", self.vit.conv_proj),
                  ("vit.class_token+encoder.pos_embedding", None)] + \
                 [(f"vit.encoder.layers.{i}", enc.layers[i]) for i in range(n - 2)]
        trainable = [(f"vit.encoder.layers.{i}", enc.layers[i]) for i in (n - 2, n - 1)] + \
                    [("vit.encoder.ln", enc.ln)]
        return [p for p in prefix if p[1] is not None], trainable, []

    def _forward_prefix(self, x):
        vit, enc = self.vit, self.vit.encoder
        x = vit._process_input(x)
        cls = vit.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = enc.dropout(x + enc.pos_embedding)
        for blk in enc.layers[:-2]:
            x = blk(x)
        return x

    def _forward_rest(self, h):
        enc = self.vit.encoder
        for blk in enc.layers[-2:]:
            h = blk(h)
        return enc.ln(h)[:, 0]


BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class BiomedCLIPEncoder(_EncoderBase):
    """BiomedCLIP image tower only (text tower is discarded).

    Vector = the CLIP image embedding: [CLS] token after the trunk's final
    LayerNorm, passed through BiomedCLIP's pretrained linear image projection
    (768 -> 512). The projection is kept frozen in "partial" mode.
    """

    name = "biomedclip"
    input_size = 224
    weights_id = BIOMEDCLIP_ID
    vector_source = "[CLS] token -> trunk.norm -> frozen CLIP projection head (512-d)"

    def __init__(self, pretrained=True):
        super().__init__()
        import open_clip
        model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
        norm = [t for t in preprocess.transforms if t.__class__.__name__ == "Normalize"][0]
        self.mean, self.std = tuple(float(v) for v in norm.mean), tuple(float(v) for v in norm.std)
        self.visual = model.visual          # keep only the image encoder
        del model                           # text encoder is not used
        self.trunk = self.visual.trunk      # timm VisionTransformer
        with torch.no_grad():
            self.feature_dim = int(self.visual(torch.zeros(1, 3, 224, 224)).shape[-1])
        self.set_train_mode("full")

    def _partial_split(self):
        t = self.trunk
        n = len(t.blocks)
        prefix = [("visual.trunk.patch_embed", t.patch_embed)] + \
                 [(f"visual.trunk.blocks.{i}", t.blocks[i]) for i in range(n - 2)]
        trainable = [(f"visual.trunk.blocks.{i}", t.blocks[i]) for i in (n - 2, n - 1)] + \
                    [("visual.trunk.norm", t.norm)]
        tail = [("visual.trunk.fc_norm (pooling)", t.fc_norm), ("visual.head (projection)", self.visual.head)]
        return prefix, trainable, tail

    def _forward_prefix(self, x):
        t = self.trunk
        x = t.patch_embed(x)
        x = t._pos_embed(x)
        x = t.patch_drop(x)
        x = t.norm_pre(x)
        for blk in t.blocks[:-2]:
            x = blk(x)
        return x

    def _forward_rest(self, h):
        t = self.trunk
        for blk in t.blocks[-2:]:
            h = blk(h)
        h = t.norm(h)
        h = t.forward_head(h)               # token pooling (+ fc_norm, identity here)
        return self.visual.head(h)          # frozen CLIP projection


MEDSIGLIP_ID = "google/medsiglip-448"


class MedSigLIPEncoder(_EncoderBase):
    """MedSigLIP image tower only (google/medsiglip-448, gated on Hugging Face).

    Vector = SigLIP pooled image feature: patch tokens -> post_layernorm ->
    attention-pooling head (MAP), D=1152. The pooling head stays frozen in
    "partial" mode. Requires accepting the model terms on Hugging Face and an
    HF token (``huggingface-cli login`` or HF_TOKEN).
    """

    name = "medsiglip"
    input_size = 448
    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    weights_id = MEDSIGLIP_ID
    vector_source = "post_layernorm -> frozen multi-head attention pooling head (pooler_output)"

    def __init__(self, pretrained=True):
        super().__init__()
        from transformers import SiglipVisionModel, AutoImageProcessor
        loaded = SiglipVisionModel.from_pretrained(MEDSIGLIP_ID, output_loading_info=True)
        model, info = loaded if isinstance(loaded, tuple) else (loaded, {})
        if info.get("missing_keys"):
            raise RuntimeError(f"MedSigLIP vision weights missing: {info['missing_keys'][:5]}")
        try:
            proc = AutoImageProcessor.from_pretrained(MEDSIGLIP_ID)
            self.mean, self.std = tuple(proc.image_mean), tuple(proc.image_std)
            self.input_size = int(proc.size.get("height", 448))
        except Exception:
            pass
        self.weights_revision = getattr(model.config, "_commit_hash", None)
        # transformers<5 wraps the tower in .vision_model; transformers>=5 does not.
        self.vm = getattr(model, "vision_model", model)
        self.feature_dim = int(model.config.hidden_size)   # 1152
        self.set_train_mode("full")

    def _partial_split(self):
        vm = self.vm
        n = len(vm.encoder.layers)
        prefix = [("vision_model.embeddings", vm.embeddings)] + \
                 [(f"vision_model.encoder.layers.{i}", vm.encoder.layers[i]) for i in range(n - 2)]
        trainable = [(f"vision_model.encoder.layers.{i}", vm.encoder.layers[i]) for i in (n - 2, n - 1)] + \
                    [("vision_model.post_layernorm", vm.post_layernorm)]
        tail = [("vision_model.head (attention pooling)", vm.head)]
        return prefix, trainable, tail

    @staticmethod
    def _run_layer(layer, h):
        out = layer(h, None)
        return out[0] if isinstance(out, (tuple, list)) else out

    def _forward_prefix(self, x):
        vm = self.vm
        h = vm.embeddings(x)
        for layer in vm.encoder.layers[:-2]:
            h = self._run_layer(layer, h)
        return h

    def _forward_rest(self, h):
        vm = self.vm
        for layer in vm.encoder.layers[-2:]:
            h = self._run_layer(layer, h)
        h = vm.post_layernorm(h)
        return vm.head(h)


ENCODERS = {
    "resnet50": ResNet50Encoder,
    "vit_b16": ViTB16Encoder,
    "biomedclip": BiomedCLIPEncoder,
    "medsiglip": MedSigLIPEncoder,
}


def build_encoder(name, pretrained=True):
    if name not in ENCODERS:
        raise ValueError(f"Unknown encoder {name!r}; choose from {sorted(ENCODERS)}")
    if not pretrained:
        raise ValueError("Task 4 requires pretrained weights; random init is not allowed.")
    return ENCODERS[name](pretrained=True)
