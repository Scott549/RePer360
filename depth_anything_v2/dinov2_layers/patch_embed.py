# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/patch_embed.py

from typing import Callable, Optional, Tuple, Union

from torch import Tensor
import torch.nn as nn
import torch

def make_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x

    assert isinstance(x, int)
    return (x, x)


class PatchEmbed(nn.Module):
    """
    2D image to patch embedding: (B,C,H,W) -> (B,N,D)

    Args:
        img_size: Image size.
        patch_size: Patch token size.
        in_chans: Number of input image channels.
        embed_dim: Number of linear projection output channels.
        norm_layer: Normalization layer.
    """

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Optional[Callable] = None,
        flatten_embedding: bool = False,
    ) -> None:
        super().__init__()

        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        patch_grid_size = (
            image_HW[0] // patch_HW[0],
            image_HW[1] // patch_HW[1],
        )
        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.flatten_embedding = flatten_embedding

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        _, _, H, W = x.shape
        patch_H, patch_W = self.patch_size

        assert H % patch_H == 0, f"Input image height {H} is not a multiple of patch height {patch_H}"
        assert W % patch_W == 0, f"Input image width {W} is not a multiple of patch width: {patch_W}"

        x = self.proj(x)  # B C H W
        H, W = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)  # B HW C
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)  # B H W C
        return x

    def flops(self) -> float:
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

class UnPatchEmbed(nn.Module):
    """
    Reverse of PatchEmbed: (B, N, D) -> (B, C, H, W)

    Args:
        img_size: Original image size (H, W).
        patch_size: Patch size used in PatchEmbed.
        in_chans: Number of input image channels (default=3).
        embed_dim: Embedding dimension of patches (D).
        norm_layer: Optional normalization layer (applied before projection).
    """
    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Optional[Callable] = None,
    ) -> None:
        super().__init__()

        # 计算原始 patch 网格大小
        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        self.patch_grid_size_1 = (
            18,
            18,
        )
        self.patch_grid_size_2 = (
                    36,
                    72,
                )
        self.img_size = image_HW
        self.patch_size = patch_HW
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        # 可选：归一化层（如果 PatchEmbed 用了 norm，这里可以反向）
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

        # 用 ConvTranspose2d 进行 patch -> image 的反向投影
        self.proj = nn.ConvTranspose2d(
            embed_dim,
            in_chans,
            kernel_size=patch_HW,
            stride=patch_HW,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, N, D)  # N = num_patches = (H/patch_H) * (W/patch_W)
        Output: (B, C, H, W)
        """
        B, N, D = x.shape
        H, W = self.patch_grid_size_1 if N==324 else self.patch_grid_size_2
        # 可选：归一化
        x = self.norm(x)  # (B, N, D)

        # 恢复空间结构 (B, N, D) -> (B, H, W, D) -> (B, D, H, W)
        x = x.reshape(B, H, W, D).permute(0, 3, 1, 2)  # (B, D, H, W)

        # 用转置卷积恢复原始图像
        x = self.proj(x)  # (B, C, H * patch_H, W * patch_W)

        return x  # (B, C, H_orig, W_orig)