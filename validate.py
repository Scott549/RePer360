import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset.matterport3d import Matterport3D
from dataset.stanford2d3d import Stanford2D3D
from network import MODEL_CONFIGS, build_reper360_model
from util.checkpoint import load_model_checkpoint
from util.metric import eval_depth, eval_depth_scale_shift


def build_dataset(args):
    size = tuple(int(v) for v in args.img_size.split(","))
    if args.dataset == "matterport3d":
        if args.data_root is None:
            raise ValueError("--data-root is required for Matterport3D validation")
        return Matterport3D(args.split, root_dir=args.data_root, size=size, is_training=False)
    if args.dataset == "stanford2d3d":
        if args.data_root is None:
            raise ValueError("--data-root is required for Stanford2D3D validation")
        return Stanford2D3D(args.split, root_dir=args.data_root, size=size, is_training=False)
    raise ValueError(f"Unsupported dataset: {args.dataset}")


@torch.no_grad()
def validate(model, loader, max_depth, depth_type):
    metrics = {k: 0.0 for k in ["d1", "d2", "d3", "abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog"]}
    nsamples = 0

    model.eval()
    for sample in loader:
        image = sample["image"].cuda().float()
        depth = sample["depth"].cuda()
        valid_mask = sample["valid_mask"].cuda().bool()

        pred = model(image)
        if depth_type == "metric":
            pred = pred * max_depth
        pred = F.interpolate(pred[:, None], depth.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        if depth_type == "ssi":
            cur = eval_depth_scale_shift(pred, depth, valid_mask)
        else:
            cur = eval_depth(pred[valid_mask], depth[valid_mask])

        for key, value in cur.items():
            metrics[key] += value
        nsamples += 1

    return {key: value / max(nsamples, 1) for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description="Validate RePer360 depth")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="matterport3d", choices=["matterport3d", "stanford2d3d"])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--encoder", default="vitl", choices=sorted(MODEL_CONFIGS))
    parser.add_argument("--img-size", default="504,1008")
    parser.add_argument("--depth-type", default="metric", choices=["metric", "ssi"])
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    dataset = build_dataset(args)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_reper360_model(encoder=args.encoder, max_depth=1.0).cuda()
    load_model_checkpoint(model, args.checkpoint, strict=True)
    metrics = validate(model, loader, args.max_depth, args.depth_type)

    print(" ".join(f"{key}: {value:.4f}" for key, value in metrics.items()))


if __name__ == "__main__":
    main()
