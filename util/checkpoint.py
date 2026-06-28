from collections import OrderedDict

import torch


def load_model_checkpoint(model, checkpoint_path, strict=True, map_location="cpu"):
    state_dict = _load_state_dict(checkpoint_path, map_location=map_location)
    return model.load_state_dict(_normalize_state_dict_keys(state_dict), strict=strict)


def load_pretrained_depth_anything(model, checkpoint_path, map_location="cpu"):
    """Load a Depth Anything V2 checkpoint before RePer360 fine-tuning.

    The checkpoint does not contain RePer360-specific modules, so only keys that
    exist in the current model and have matching tensor shapes are loaded.
    """
    state_dict = _normalize_state_dict_keys(_load_state_dict(checkpoint_path, map_location=map_location))
    model_state = model.state_dict()

    compatible_state = OrderedDict()
    skipped_keys = []
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            compatible_state[key] = value
        else:
            skipped_keys.append(key)

    incompatible = model.load_state_dict(compatible_state, strict=False)
    return incompatible, skipped_keys


def _load_state_dict(checkpoint_path, map_location="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"]
    return checkpoint


def _normalize_state_dict_keys(state_dict):
    clean_state_dict = OrderedDict()
    for key, value in state_dict.items():
        key = key[7:] if key.startswith("module.") else key
        key = _rename_legacy_reper360_key(key)
        if key is None:
            continue
        clean_state_dict[key] = value
    return clean_state_dict


def _rename_legacy_reper360_key(key):
    legacy_unused_keys = {
        "pretrained.C2E.sample_grid",
    }
    if key in legacy_unused_keys:
        return None

    legacy_prefixes = {
        "pretrained.fusion.E2C.": "pretrained.reper_adapter.gag.e2c.",
        "pretrained.fusion.C2E.": "pretrained.reper_adapter.gag.c2e.",
        "pretrained.fusion.gate_conv.": "pretrained.reper_adapter.gag.gate.",
        "pretrained.adaLN_modulation.": "pretrained.reper_adapter.sc_adaln_zero.net.",
    }
    for old, new in legacy_prefixes.items():
        if key.startswith(old):
            return new + key[len(old):]
    return key
