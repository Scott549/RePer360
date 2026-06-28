from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PanoSelfAttention(nn.Module):
    def __init__(
        self,
        h,
        d_model,
        k,
        last_feat_height,
        last_feat_width,
        scales=1,
        dropout=0.1,
        need_attn=False,
    ):
        super().__init__()
        assert d_model % h == 0

        self.d_k = int(d_model / h)
        self.h = h
        self.k = k
        self.scales = scales
        self.last_feat_height = last_feat_height
        self.last_feat_width = last_feat_width

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.offset_proj = nn.Linear(d_model, 2 * h * k * scales)
        self.A_proj = nn.Linear(d_model, h * k * scales)
        self.wm_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout) if dropout else None

        self.need_attn = need_attn
        self.last_attn_info = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.offset_proj.weight, 0.0)
        nn.init.constant_(self.A_proj.weight, 0.0)
        nn.init.constant_(self.A_proj.bias, 1 / (self.scales * self.k))

    def forward(
        self,
        query: torch.Tensor,
        keys: List[torch.Tensor],
        ref_point: torch.Tensor,
        query_mask: torch.Tensor = None,
        key_masks: Optional[List[torch.Tensor]] = None,
    ):
        if key_masks is None:
            key_masks = [None] * len(keys)
        assert len(keys) == self.scales

        nbatches, query_height, query_width, _ = query.shape
        query = self.q_proj(query)

        offset = self.offset_proj(query)
        offset = offset.view(nbatches, query_height, query_width, self.h, -1)

        attn = self.A_proj(query)
        if query_mask is not None:
            query_mask = query_mask.unsqueeze(dim=-1)
            query_mask = query_mask.expand(nbatches, query_height, query_width, attn.shape[-1])
            attn = torch.masked_fill(attn, mask=query_mask, value=float("-inf"))

        attn = attn.view(nbatches, query_height, query_width, self.h, -1)
        attn = F.softmax(attn, dim=-1)

        if query_mask is not None:
            query_mask = query_mask.unsqueeze(dim=-1)
            attn = torch.masked_fill(attn, query_mask.expand_as(attn), 0.0)

        if self.need_attn:
            self.last_attn_info = {
                "attn": attn.detach().float().cpu(),
                "offset": offset.detach().float().cpu(),
                "query_hw": (query_height, query_width),
            }

        offset = offset.view(nbatches, query_height, query_width, self.h, self.scales, self.k, 2)
        offset = offset.permute(0, 3, 4, 5, 1, 2, 6).contiguous()
        offset = offset.view(nbatches * self.h, self.scales, self.k, query_height, query_width, 2)

        attn = attn.permute(0, 3, 1, 2, 4).contiguous()
        attn = attn.view(nbatches * self.h, query_height * query_width, -1)

        scale_features = []
        sampled_points = [] if self.need_attn else None
        for scale_idx in range(self.scales):
            feat_map = keys[scale_idx]
            _, h, w, _ = feat_map.shape
            key_mask = key_masks[scale_idx]

            points_base = ref_point.repeat(self.h, 1, 1, 1, 1)
            scale_feature = self.k_proj(feat_map).view(nbatches, h, w, self.h, self.d_k)

            if key_mask is not None:
                key_mask = key_mask.unsqueeze(dim=-1).unsqueeze(dim=-1)
                key_mask = key_mask.expand(nbatches, h, w, self.h, self.d_k)
                scale_feature = torch.masked_fill(scale_feature, mask=key_mask, value=0)

            scale_feature = scale_feature.permute(0, 3, 4, 1, 2).contiguous()
            scale_feature = scale_feature.view(-1, self.d_k, h, w)

            k_features = []
            scale_points = [] if self.need_attn else None
            for point_idx in range(self.k):
                points = points_base[:, :, :, point_idx, :] + offset[:, scale_idx, point_idx, :, :, :]
                if self.need_attn:
                    scale_points.append(points.detach().float().cpu())

                grid_x = 2.0 * points[:, :, :, 1] / max(w - 1, 1) - 1.0
                grid_y = 2.0 * points[:, :, :, 0] / max(h - 1, 1) - 1.0
                grid = torch.stack((grid_x, grid_y), dim=3)
                feat = F.grid_sample(scale_feature, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                k_features.append(feat)

            scale_features.append(torch.stack(k_features, dim=1))
            if self.need_attn:
                scale_points = torch.stack(scale_points, dim=1)
                scale_points = scale_points.view(nbatches, self.h, self.k, query_height, query_width, 2)
                sampled_points.append(scale_points)

        if self.need_attn and self.last_attn_info is not None:
            self.last_attn_info["sampled_points"] = torch.stack(sampled_points, dim=2)

        scale_features = torch.stack(scale_features, dim=1)
        scale_features = scale_features.permute(0, 4, 5, 3, 1, 2).contiguous()
        scale_features = scale_features.view(nbatches * self.h, query_height * query_width, self.d_k, -1)

        feat = torch.einsum("nlds,nls->nld", scale_features, attn)
        feat = feat.view(nbatches, self.h, query_height, query_width, self.d_k)
        feat = feat.permute(0, 2, 3, 1, 4).contiguous()
        feat = feat.view(nbatches, query_height, query_width, self.d_k * self.h)
        feat = self.wm_proj(feat)

        if self.dropout:
            feat = self.dropout(feat)
        return feat
