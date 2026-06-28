import argparse
import cv2
import glob
import matplotlib
import numpy as np
import os
import torch

from network import MODEL_CONFIGS, build_reper360_model
from util.checkpoint import load_model_checkpoint


def depth_to_erp_pointcloud(depth, image_bgr, stride=1):
    if stride > 1:
        depth = depth[::stride, ::stride]
        image_bgr = image_bgr[::stride, ::stride]

    height, width = depth.shape
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")

    lon = (xs / width - 0.5) * 2.0 * np.pi
    lat = (0.5 - ys / height) * np.pi

    valid = np.isfinite(depth) & (depth > 0)
    radius = depth[valid]
    lon = lon[valid]
    lat = lat[valid]

    points = np.stack(
        [
            radius * np.cos(lat) * np.sin(lon),
            radius * np.sin(lat),
            radius * np.cos(lat) * np.cos(lon),
        ],
        axis=1,
    )
    colors = image_bgr[valid][:, ::-1]
    return points, colors


def write_ply(path, points, colors):
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for point, color in zip(points, colors):
            f.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RePer360 depth estimation')

    parser.add_argument('--img-path', type=str)
    parser.add_argument('--input-size', type=int, default=504)
    parser.add_argument('--outdir', type=str, default='./vis_depth')

    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
    parser.add_argument('--load-from', type=str, default='checkpoints/depth_anything_v2_metric_hypersim_vitl.pth')
    parser.add_argument('--depth-type', type=str, default='metric', choices=['metric', 'ssi'])
    parser.add_argument('--max-depth', type=float, default=20)

    parser.add_argument('--save-numpy', dest='save_numpy', action='store_true', help='save the model raw output')
    parser.add_argument('--save-pointcloud', dest='save_pointcloud', action='store_true', help='save colored ERP point cloud as .ply')
    parser.add_argument('--pointcloud-stride', type=int, default=1, help='subsample point cloud pixels by this stride')
    parser.add_argument('--pred-only', dest='pred_only', action='store_true', help='only display the prediction')
    parser.add_argument('--grayscale', dest='grayscale', action='store_true', help='do not apply colorful palette')

    args = parser.parse_args()

    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

    model = build_reper360_model(encoder=args.encoder, max_depth=args.max_depth)
    load_model_checkpoint(model, args.load_from, strict=True)
    model = model.to(DEVICE).eval()

    if os.path.isfile(args.img_path):
        if args.img_path.endswith('txt'):
            with open(args.img_path, 'r') as f:
                filenames = f.read().splitlines()
        else:
            filenames = [args.img_path]
    else:
        filenames = glob.glob(os.path.join(args.img_path, '**/*'), recursive=True)

    os.makedirs(args.outdir, exist_ok=True)

    cmap = matplotlib.colormaps.get_cmap('Spectral_r')

    for k, filename in enumerate(filenames):
        print(f'Progress {k+1}/{len(filenames)}: {filename}')

        raw_image = cv2.imread(filename)

        depth = model.infer_image(raw_image, args.input_size)
        if args.depth_type == 'ssi':
            depth = np.clip(depth, 0.0, 1.0)
        assert np.isfinite(depth).all(), f'Non-finite depth values in {filename}'
        print(f'Depth range ({args.depth_type}): min={depth.min():.6f}, max={depth.max():.6f}')

        if args.save_numpy:
            suffix = '_raw_ssi_depth.npy' if args.depth_type == 'ssi' else '_raw_depth_meter.npy'
            output_path = os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + suffix)
            np.save(output_path, depth)

        if args.save_pointcloud and args.depth_type == 'ssi':
            print('Skipping point cloud for SSI depth because it has no metric scale.')
        elif args.save_pointcloud:
            points, colors = depth_to_erp_pointcloud(depth, raw_image, stride=args.pointcloud_stride)
            output_path = os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + '.ply')
            write_ply(output_path, points, colors)

        depth = (depth - depth.min()) / max(depth.max() - depth.min(), 1e-6) * 255.0
        depth = depth.astype(np.uint8)

        if args.grayscale:
            depth = np.repeat(depth[..., np.newaxis], 3, axis=-1)
        else:
            depth = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)

        output_path = os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + '.png')
        if args.pred_only:
            cv2.imwrite(output_path, depth)
        else:
            split_region = np.ones((raw_image.shape[0], 50, 3), dtype=np.uint8) * 255
            combined_result = cv2.hconcat([raw_image, split_region, depth])

            cv2.imwrite(output_path, combined_result)
