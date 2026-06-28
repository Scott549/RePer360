import torch.nn as nn

from .gag import GeometryAlignedGuidance


class SelfConditionedAdaLNZero(nn.Module):
    """Self-Conditioned AdaLN-Zero (SCAdaLN-zero)."""

    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.Conv2d(channels, 6 * channels, kernel_size=1),
        )
        self.reset_parameters()

    def reset_parameters(self):
        last = self.net[-1]
        nn.init.constant_(last.weight, 0)
        if last.bias is not None:
            nn.init.constant_(last.bias, 0)

    def forward(self, guidance):
        return self.net(guidance)


class RePer360Adapter(nn.Module):
    """Paper-level RePer360 encoder adapter.

    GAG builds geometry-aligned ERP/cube guidance. SCAdaLN-zero converts that
    guidance into zero-initialized shift, scale, and gate parameters for the
    panoramic self-attention and MLP residual paths.
    """

    def __init__(self, channels):
        super().__init__()
        self.gag = GeometryAlignedGuidance(channels)
        self.sc_adaln_zero = SelfConditionedAdaLNZero(channels)

    @staticmethod
    def modulate(x, shift, scale):
        return x * (1 + scale) + shift

    def predict_prompt(self, erp_feat, cube_feat):
        guidance = self.gag(erp_feat, cube_feat)
        return self.sc_adaln_zero(guidance)

    def forward(self, tokens, erp_feat, cube_feat, norm1, norm2, dattn, panomlp, ref_points):
        prompt = self.predict_prompt(erp_feat, cube_feat)
        prompt = prompt.flatten(2).transpose(1, 2)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = prompt.chunk(6, dim=2)

        attn_input = self.modulate(norm1(tokens), shift_msa, scale_msa)
        attn_input = attn_input.view(-1, ref_points.shape[1], ref_points.shape[2], attn_input.shape[2])
        attn_out = dattn(attn_input, attn_input.unsqueeze(0), ref_points)
        attn_out = attn_out.view(tokens.shape[0], tokens.shape[1], tokens.shape[2])

        tokens = tokens + gate_msa * attn_out
        mlp_input = self.modulate(norm2(tokens), shift_mlp, scale_mlp)
        return tokens + gate_mlp * panomlp(mlp_input)
