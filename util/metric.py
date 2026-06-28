import torch


METRIC_KEYS = ["d1", "d2", "d3", "abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog"]


def eval_depth(pred, target, median_align=False):
    assert pred.shape == target.shape

    if median_align:
        pred = pred * (torch.median(target) / torch.median(pred))

    target = target.clamp(0.1, 10)
    pred = pred.clamp(0.1, 10)

    thresh = torch.max(target / pred, pred / target)
    d1 = torch.sum(thresh < 1.25).float() / len(thresh)
    d2 = torch.sum(thresh < 1.25 ** 2).float() / len(thresh)
    d3 = torch.sum(thresh < 1.25 ** 3).float() / len(thresh)

    diff = pred - target
    diff_log = torch.log(pred) - torch.log(target)

    abs_rel = torch.mean(torch.abs(diff) / target)
    sq_rel = torch.mean(torch.pow(diff, 2) / target)
    rmse = torch.sqrt(torch.mean(torch.pow(diff, 2)))
    rmse_log = torch.sqrt(torch.mean(torch.pow(diff_log, 2)))
    log10 = torch.mean(torch.abs(torch.log10(pred) - torch.log10(target)))
    silog = torch.sqrt(torch.pow(diff_log, 2).mean() - 0.5 * torch.pow(diff_log.mean(), 2))

    return {
        "d1": d1.item(),
        "d2": d2.item(),
        "d3": d3.item(),
        "abs_rel": abs_rel.item(),
        "sq_rel": sq_rel.item(),
        "rmse": rmse.item(),
        "rmse_log": rmse_log.item(),
        "log10": log10.item(),
        "silog": silog.item(),
    }


def compute_scale_and_shift(prediction, target, mask):
    """Least-squares scale and shift for scale-shift-invariant depth eval."""
    if prediction.ndim == 2:
        prediction = prediction.unsqueeze(0)
        target = target.unsqueeze(0)
        mask = mask.unsqueeze(0)

    mask = mask.float()
    a00 = torch.sum(mask * prediction * prediction, dim=(1, 2))
    a01 = torch.sum(mask * prediction, dim=(1, 2))
    a11 = torch.sum(mask, dim=(1, 2))
    b0 = torch.sum(mask * prediction * target, dim=(1, 2))
    b1 = torch.sum(mask * target, dim=(1, 2))

    det = a00 * a11 - a01 * a01
    scale = torch.zeros_like(b0)
    shift = torch.zeros_like(b1)
    valid = det != 0
    scale[valid] = (a11[valid] * b0[valid] - a01[valid] * b1[valid]) / det[valid]
    shift[valid] = (-a01[valid] * b0[valid] + a00[valid] * b1[valid]) / det[valid]
    return scale, shift


def align_depth_scale_shift(prediction, target, mask):
    squeeze = prediction.ndim == 2
    scale, shift = compute_scale_and_shift(prediction, target, mask)
    if squeeze:
        return scale[0] * prediction + shift[0]
    return scale[:, None, None] * prediction + shift[:, None, None]


def eval_depth_scale_shift(prediction, target, mask):
    aligned = align_depth_scale_shift(prediction, target, mask)
    return eval_depth(aligned[mask], target[mask])
