import torch
from torch import nn


class SiLogLoss(nn.Module):
    def __init__(self, lambd=0.5, epsilon=1e-6):
        super().__init__()
        self.lambd = lambd
        self.epsilon = epsilon

    def forward(self, pred, target, valid_mask):
        assert pred.shape == target.shape, "prediction and target must have the same shape"
        assert valid_mask.shape == target.shape, "valid mask must have the same shape as target"

        valid_mask = valid_mask.detach()
        pred_valid = pred[valid_mask] + self.epsilon
        target_valid = target[valid_mask] + self.epsilon

        diff_log = torch.log(target_valid) - torch.log(pred_valid)
        term1 = torch.mean(diff_log ** 2)
        term2 = torch.mean(diff_log) ** 2
        loss = torch.sqrt(torch.clamp(term1 - self.lambd * term2, min=0) + self.epsilon)
        return loss


def gradient_log_loss(log_prediction, log_target, mask, eps=1e-6):
    log_diff = log_prediction - log_target

    v_gradient = torch.abs(log_diff[:, :, :-2, :] - log_diff[:, :, 2:, :])
    v_mask = mask[:, :, :-2, :] * mask[:, :, 2:, :]

    h_gradient = torch.abs(log_diff[:, :, :, :-2] - log_diff[:, :, :, 2:])
    h_mask = mask[:, :, :, :-2] * mask[:, :, :, 2:]

    num_valid = (h_mask.sum() + v_mask.sum()).clamp(min=eps)
    return ((h_gradient * h_mask).sum() + (v_gradient * v_mask).sum()) / num_valid


class GradientLoss_Li(nn.Module):
    def __init__(self, scale_num=4, loss_weight=1, eps=1e-6):
        super().__init__()
        self.scales = scale_num
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self, prediction, target, mask, **kwargs):
        target_filled = torch.where(mask, target, 100.0)
        pred_log = torch.log(prediction.clamp(min=self.eps))
        target_log = torch.log(target_filled.clamp(min=self.eps))

        total_loss = 0.0
        for scale in range(self.scales):
            step = 2 ** scale
            total_loss += gradient_log_loss(
                pred_log[:, ::step, ::step],
                target_log[:, ::step, ::step],
                mask[:, ::step, ::step],
                eps=self.eps,
            )

        loss = total_loss / self.scales
        if not torch.isfinite(loss):
            return prediction.sum() * 0
        return loss * self.loss_weight


class SSILoss(nn.Module):
    """Scale-shift-invariant loss for normalized zero-shot depth training."""

    def __init__(self, loss_weight=1.0, eps=1e-6):
        super().__init__()
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self, prediction, target, mask):
        assert prediction.shape == target.shape, "prediction and target must have the same shape"
        assert mask.shape == target.shape, "valid mask must have the same shape as target"

        mask = mask.detach().bool()
        total = prediction.sum() * 0
        valid_images = 0

        for pred_i, target_i, mask_i in zip(prediction, target, mask):
            if mask_i.sum() == 0:
                continue
            pred_valid = pred_i[mask_i]
            target_valid = target_i[mask_i]

            pred_median = pred_valid.median()
            target_median = target_valid.median()
            pred_scale = torch.mean(torch.abs(pred_valid - pred_median)).clamp(min=self.eps)
            target_scale = torch.mean(torch.abs(target_valid - target_median)).clamp(min=self.eps)

            pred_norm = (pred_valid - pred_median) / pred_scale
            target_norm = (target_valid - target_median) / target_scale
            total = total + torch.mean(torch.abs(pred_norm - target_norm))
            valid_images += 1

        if valid_images == 0:
            return prediction.sum() * 0
        return total / valid_images * self.loss_weight
