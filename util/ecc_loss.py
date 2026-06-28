import torch
import torch.nn as nn

from depth_anything_v2.util.Equire2Cube import Equire2Cube


class EquiCubeConsistencyLoss(nn.Module):
    """Equi-Cube Consistency loss (ECC loss)."""

    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.eps = 1e-6
        self.e2c = Equire2Cube(252, 504).cuda()

    def _ssi_mae(self, target, prediction, mask):
        valid_pixels = torch.sum(mask) + self.eps
        gt_median = torch.median(target) if target.numel() > 0 else 0
        gt_scale = torch.abs(target - gt_median).sum() / valid_pixels
        gt_normalized = (target - gt_median) / (gt_scale + self.eps)

        pred_median = torch.median(prediction) if prediction.numel() > 0 else 0
        pred_scale = torch.abs(prediction - pred_median).sum() / valid_pixels
        pred_normalized = (prediction - pred_median) / (pred_scale + self.eps)
        return torch.sum(torch.abs(gt_normalized - pred_normalized)), valid_pixels

    def forward(self, target_erp, prediction_erp, valid_mask):
        target_cube = self.e2c(target_erp.float())
        prediction_cube = self.e2c(prediction_erp.float())
        converted_mask = self.e2c(valid_mask.float())
        mask = torch.isclose(converted_mask, torch.tensor(1.0, device=converted_mask.device), rtol=0, atol=1e-6)

        total_loss = 0
        total_valid_pixels = 0
        for i in range(prediction_cube.shape[0]):
            mask_i = mask[i]
            target_i = target_cube[i][mask_i]
            prediction_i = prediction_cube[i][mask_i]
            loss_i, valid_pixels = self._ssi_mae(target_i, prediction_i, mask_i)
            total_loss += loss_i
            total_valid_pixels += valid_pixels

        return self.loss_weight * total_loss / (total_valid_pixels + self.eps)
