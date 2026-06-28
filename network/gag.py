import torch
import torch.nn as nn

from depth_anything_v2.util.Cube2Equire import Cube2Equirec as Cube2Equire
from depth_anything_v2.util.Equire2Cube import Equire2Cube


class GeometryAlignedGuidance(nn.Module):
    """Geometry-Aligned Guidance (GAG)."""

    def __init__(self, channels):
        super().__init__()
        self.e2c = Equire2Cube(18, 36).cuda()
        self.c2e = Cube2Equire(18, 36, 72).cuda()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 4, kernel_size=3, padding=1),
            nn.GroupNorm(max(1, channels // 32), channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _match_statistics(content, style):
        content_mean = content.mean(dim=[2, 3], keepdim=True)
        content_std = content.std(dim=[2, 3], keepdim=True) + 1e-5
        style_mean = style.mean(dim=[2, 3], keepdim=True)
        style_std = style.std(dim=[2, 3], keepdim=True) + 1e-5
        return (content - content_mean) / content_std * style_std + style_mean

    def _cube_to_erp_with_seam_alignment(self, cube_feat):
        batch_size = cube_feat.shape[0] // 6
        face_order = [2, 4, 0, 3, 5, 1]
        adjacency = {
            0: (4, 3, 5, 1),
            1: (3, 4, 2, 0),
            2: (3, 4, 5, 1),
            3: (0, 2, 5, 1),
            4: (2, 0, 5, 1),
            5: (3, 4, 0, 2),
        }

        with torch.no_grad():
            faces = [cube_feat[i * batch_size:(i + 1) * batch_size] for i in range(6)]
            corrected = []
            for face_idx, face in enumerate(faces):
                left_idx, right_idx, up_idx, down_idx = adjacency[face_idx]
                left_diff = (face[:, :, :, :2] - faces[left_idx][:, :, :, -2:]).abs().mean()
                right_diff = (face[:, :, :, -2:] - faces[right_idx][:, :, :, :2]).abs().mean()
                up_diff = (face[:, :, :2, :] - faces[up_idx][:, :, -2:, :]).abs().mean()
                down_diff = (face[:, :, -2:, :] - faces[down_idx][:, :, :2, :]).abs().mean()
                correction = 1.0 / (1.0 + 0.5 * (left_diff + right_diff + up_diff + down_diff) / 4)
                corrected.append(face * correction)

            cube_strip = torch.cat([corrected[i] for i in face_order], dim=-1)
            return self.c2e(cube_strip)

    def forward(self, erp_feat, cube_feat):
        erp_as_cube = self.e2c(erp_feat)
        aligned_cube = self._match_statistics(cube_feat, erp_as_cube)
        cube_as_erp = self._cube_to_erp_with_seam_alignment(aligned_cube)
        gate = self.gate(torch.cat([cube_as_erp, erp_feat], dim=1))
        return gate * cube_as_erp + (1.0 - gate) * erp_feat
