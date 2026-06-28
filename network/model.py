from depth_anything_v2.dpt import DepthAnythingV2


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


class RePer360DepthModel(DepthAnythingV2):
    """RePer360 depth model built on the Depth Anything V2 DPT pipeline."""


def build_reper360_model(encoder="vitl", max_depth=1.0):
    model = RePer360DepthModel(**{**MODEL_CONFIGS[encoder], "max_depth": max_depth})
    freeze_depth_anything_encoder(model)
    return model


def freeze_depth_anything_encoder(model):
    """Freeze the reused DA-V2 encoder while keeping RePer360 adapters trainable."""
    trainable_pretrained = ("dattn", "reper_adapter", "panomlp")
    for name, param in model.pretrained.named_parameters():
        param.requires_grad = any(key in name for key in trainable_pretrained)
    return model
