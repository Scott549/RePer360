import os
import argparse
import logging
import pprint
import random
import ast
import warnings
import numpy as np
import torch.optim as optim
import torch
import torch.backends.cudnn as cudnn
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.distributed as dist
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from dataset.mobius_utils import make_coord, warp_mobius_image, get_random_mobius
from dataset.matterport3d import Matterport3D
from dataset.stanford2d3d import Stanford2D3D
from dataset.deep360 import Deep360
from dataset.structured3d import Structured3D
from network import build_reper360_model, freeze_depth_anything_encoder
from util.dist_helper import setup_distributed
from util.ecc_loss import EquiCubeConsistencyLoss
from util.loss import SiLogLoss, GradientLoss_Li, SSILoss
from util.checkpoint import load_model_checkpoint, load_pretrained_depth_anything
from util.metric import METRIC_KEYS, eval_depth, eval_depth_scale_shift
from util.utils import init_log

def load_checkpoint_for_train(model, checkpoint_path):
    if checkpoint_path is None:
        return model
    try:
        load_model_checkpoint(model, checkpoint_path, strict=False)
    except Exception as e:
        if dist.get_rank() == 0:
            print(f"Error loading state dict: {str(e)}")
        raise
    if dist.get_rank() == 0:
        print(f"Successfully resumed model weights from {checkpoint_path}")
    return model


parser = argparse.ArgumentParser(description='RePer360 metric depth estimation')

parser.add_argument('--encoder', default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
parser.add_argument('--dataset', default='stanford2d3d', choices=['stanford2d3d', 'matterport3d', 'synthetic'])
parser.add_argument('--depth-type', default='metric', choices=['metric', 'ssi'])
parser.add_argument('--img-size', default="504,1088", type=str)
parser.add_argument('--min-depth', default=0.001, type=float)
parser.add_argument('--max-depth', default=10, type=float)
parser.add_argument('--epochs', default=30, type=int)
parser.add_argument('--bs', default=2, type=int)
parser.add_argument('--lr', default=0.000005, type=float)
parser.add_argument('--pretrained-from', type=str)
parser.add_argument('--resume-from', type=str, default=None)
parser.add_argument('--save-path', type=str, required=True)
parser.add_argument('--split-root', type=str, default='dataset/splits')
parser.add_argument('--matterport-root', type=str, default=None)
parser.add_argument('--stanford-root', type=str, default=None)
parser.add_argument('--structured3d-root', type=str, default=None)
parser.add_argument('--deep360-root', type=str, default=None)
parser.add_argument('--port', default=None, type=int)


def main():
    args = parser.parse_args()
    split_path = lambda *parts: os.path.join(args.split_root, *parts)

    warnings.simplefilter('ignore', np.RankWarning)

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    if rank == 0:
        all_args = {**vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        writer = SummaryWriter(args.save_path)

    cudnn.enabled = True
    cudnn.benchmark = True

    size = ast.literal_eval(args.img_size)
    if args.dataset == 'matterport3d':
        if args.matterport_root is None:
            raise ValueError('--matterport-root is required for matterport3d training')
        trainset = Matterport3D(split_path('matterport3d', 'train.txt'), root_dir=args.matterport_root, size=size,is_training=True)
    elif args.dataset == 'stanford2d3d':
        if args.stanford_root is None:
            raise ValueError('--stanford-root is required for stanford2d3d training')
        trainset = Stanford2D3D(split_path('stanford2d3d', 'train.txt'), root_dir=args.stanford_root, size=size,is_training=True)
    elif args.dataset == 'synthetic':
        if args.structured3d_root is None or args.deep360_root is None:
            raise ValueError('--structured3d-root and --deep360-root are required for synthetic training')
        train_structured3d=Structured3D(args.structured3d_root,
                                     split_path('structured3d', 'Structure3D_train.txt'),
                                     504,
                                     1008,
                                     True,
                                     True,
                                     True,
                                        1,
                                     is_training=True)
        train_deep360=Deep360(args.deep360_root,
                                     split_path('deep360', 'deep360_train.txt'),
                                     504,
                                     1008,
                                     True,
                                     True,
                                     True,
                                        1,
                                     is_training=True)
        trainset = torch.utils.data.ConcatDataset([train_structured3d, train_deep360])
    else:
        raise NotImplementedError
    trainsampler = torch.utils.data.distributed.DistributedSampler(trainset)
    trainloader = DataLoader(trainset, batch_size=args.bs, pin_memory=True, num_workers=4, drop_last=True, sampler=trainsampler)
    if args.dataset == 'matterport3d':
        if args.matterport_root is None:
            raise ValueError('--matterport-root is required for matterport3d evaluation')
        evalset = Matterport3D(split_path('matterport3d', 'test.txt'), root_dir=args.matterport_root, size=size,is_training=False)
    elif args.dataset == 'stanford2d3d':
        if args.stanford_root is None:
            raise ValueError('--stanford-root is required for stanford2d3d evaluation')
        evalset = Stanford2D3D(split_path('stanford2d3d', 'test.txt'), root_dir=args.stanford_root, size=size,is_training=False)
    else:
        if args.stanford_root is None or args.matterport_root is None:
            raise ValueError('--stanford-root and --matterport-root are required for synthetic evaluation')
        evalset = Stanford2D3D(split_path('matterport3d', 'test.txt'), root_dir=args.matterport_root, size=size,is_training=False)
    valsampler_2 = torch.utils.data.distributed.DistributedSampler(evalset,shuffle=False, drop_last=False)
    valloader_2 = DataLoader(evalset, batch_size=1, pin_memory=True, num_workers=4, drop_last=False,sampler=valsampler_2)
    model = build_reper360_model(encoder=args.encoder, max_depth=1.0)
    if args.pretrained_from:
        incompatible, skipped_keys = load_pretrained_depth_anything(model, args.pretrained_from)
        if rank == 0:
            logger.info(f"Loaded Depth Anything V2 initialization from {args.pretrained_from}")
            logger.info(f"Missing keys after initialization: {len(incompatible.missing_keys)}")
            logger.info(f"Unexpected keys after initialization: {len(incompatible.unexpected_keys)}")
            logger.info(f"Skipped incompatible checkpoint keys: {len(skipped_keys)}")

    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device)
    model = load_checkpoint_for_train(model, args.resume_from)
    freeze_depth_anything_encoder(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        trainable_count = sum(p.numel() for p in trainable_params)
        frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        logger.info(f"Trainable parameters: {trainable_count:,}")
        logger.info(f"Frozen parameters: {frozen_count:,}")
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=True
    )
    basic_criterion = SiLogLoss().cuda(local_rank)
    second_criterion = GradientLoss_Li().cuda(local_rank)
    thrid_criterion = EquiCubeConsistencyLoss(loss_weight=0.2).cuda(local_rank)
    ssi_criterion = SSILoss().cuda(local_rank)

    optimizer = optim.Adam(trainable_params, lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1.e-5)

    previous_best_2 = {'d1': 0, 'd2': 0, 'd3': 0, 'abs_rel': 100, 'sq_rel': 100, 'rmse': 100, 'rmse_log': 100, 'log10': 100, 'silog': 100}
    best_rmse_2 = float('inf')
    best_epoch_2 = 0
    for epoch in range(args.epochs):
        if rank == 0:
            logger.info(f"===== ({evalset.__class__.__name__}) =====")
            logger.info('===========> Epoch: {:}/{:}, d1: {:.4f}, d2: {:.4f}, d3: {:.4f}'.format(epoch, args.epochs, previous_best_2['d1'], previous_best_2['d2'], previous_best_2['d3']))
            logger.info('===========> Epoch: {:}/{:}, abs_rel: {:.4f}, sq_rel: {:.4f}, rmse: {:.4f}, rmse_log: {:.4f}, '
                        'log10: {:.4f}, silog: {:.4f}'.format(
                            epoch, args.epochs, previous_best_2['abs_rel'], previous_best_2['sq_rel'], previous_best_2['rmse'],
                            previous_best_2['rmse_log'], previous_best_2['log10'], previous_best_2['silog']))
        trainloader.sampler.set_epoch(epoch + 1)

        model.train()
        model.module.pretrained.current_epoch = epoch

        for i, sample in enumerate(trainloader):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            img, depth, valid_mask = sample['image'].cuda(), sample['depth'].cuda(), sample['valid_mask'].cuda()
            depth=depth.squeeze(1)
            valid_mask=valid_mask.squeeze(1)
            if random.random() < 0.5:
                img = img.flip(-1)
                depth = depth.flip(-1)
                valid_mask = valid_mask.flip(-1)
                M = get_random_mobius(18,0.5).cuda()
                coord_hr = make_coord([504, 1008], flatten=True).unsqueeze(0)
                img = warp_mobius_image(img, M, coord_hr, pole='Equator')
                assert not torch.allclose(M, torch.zeros_like(M)), "M is a zero matrix!"
                depth = warp_mobius_image(depth.unsqueeze(0), M, coord_hr, pole='Equator')
                depth=depth.squeeze(0)
                valid_mask = ((depth > args.min_depth) & (depth <= args.max_depth)& ~torch.isnan(depth))

            pred = model(img)
            loss_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
            if args.depth_type == 'ssi':
                loss = ssi_criterion(pred, depth, loss_mask)
                basic_loss = loss
                second_loss = pred.sum() * 0
                thrid_loss = pred.sum() * 0
            else:
                pred = pred * args.max_depth
                basic_loss = basic_criterion(pred, depth, loss_mask)

                pred = pred.unsqueeze(1)
                depth = depth.unsqueeze(1)
                valid_mask = valid_mask.unsqueeze(1)
                metric_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
                second_loss = second_criterion(pred, depth, metric_mask)
                thrid_loss = thrid_criterion(depth, pred, metric_mask)
                loss = basic_loss + second_loss + thrid_loss
            torch.cuda.synchronize()
            dist.barrier()

            loss.backward()
            optimizer.step()
            iters = epoch * len(trainloader) + i

            if rank == 0:
                writer.add_scalar('train/loss', loss.item(), iters)

            if rank == 0 and i % 100 == 0:
                logger.info('Iter: {}/{}, LR: {:.7f},Total: {:.3f},SiLog: {:.3f}, Gradient: {:.3f},ECC: {:.3f}'.format(
                    i, len(trainloader),
                    optimizer.param_groups[0]['lr'],
                    loss.item(),
                    basic_loss.item(),
                    second_loss.item(),
                    thrid_loss.item()
                ))
        scheduler.step()
        model.eval()


        results = {key: torch.tensor([0.0]).cuda() for key in METRIC_KEYS}
        nsamples = torch.tensor(0).cuda()
        for i, sample in enumerate(valloader_2):
            img, depth, valid_mask = sample['image'].cuda().float(), sample['depth'].cuda(), sample['valid_mask'].cuda()
            with torch.no_grad():
                pred = model(img)
            if args.depth_type == 'metric':
                pred = pred * args.max_depth
            pred = F.interpolate(pred[:, None], depth.shape[-2:], mode='bilinear', align_corners=True)[:, 0]
            valid_mask = valid_mask.bool()
            if args.depth_type == 'ssi':
                cur_results = eval_depth_scale_shift(pred, depth, valid_mask)
            else:
                cur_results = eval_depth(pred[valid_mask], depth[valid_mask])
            for k in results.keys():
                results[k] += cur_results[k]
            nsamples += 1

        torch.distributed.barrier()

        for k in results.keys():
            dist.reduce(results[k], dst=0)
        dist.reduce(nsamples, dst=0)

        if rank == 0:
            avg_metrics = {k: (v / nsamples).item() for k, v in results.items()}
            current_rmse = avg_metrics['rmse']  # 当前 epoch 的 RMSE

            logger.info(f"\n===== Final Metrics ({evalset.__class__.__name__}) =====")

            logger.info('=== 深度估计指标 ===')
            logger.info('==========================================================================================')
            logger.info('{:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}'.format(*tuple(results.keys())))
            logger.info('{:8.4f}, {:8.4f}, {:8.4f}, {:8.4f}, {:8.4f}, {:8.4f}, {:8.4f}, {:8.4f}, {:8.4f}'.format(*tuple(avg_metrics.values())))
            logger.info('==========================================================================================')

            for name, metric in results.items():
                writer.add_scalar(f'eval/{name}', (metric / nsamples).item(), epoch)
            if current_rmse < best_rmse_2:
                best_rmse_2 = current_rmse
                best_epoch_2 = epoch
                checkpoint = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': best_epoch_2,
                    'Matterport3D_best_rmse': best_rmse_2,
                    'other_metrics': avg_metrics,  # 可选：保存其他指标
                }
                torch.save(checkpoint, os.path.join(args.save_path, 'Matterport3D_best_rmse.pth'))
                logger.info(f"New {evalset.__class__.__name__} best RMSE: {best_rmse_2:.4f} at epoch {best_epoch_2}")

        for k in results.keys():
            if k in ['d1', 'd2', 'd3']:
                previous_best_2[k] = max(previous_best_2[k], (results[k] / nsamples).item())
            else:
                previous_best_2[k] = min(previous_best_2[k], (results[k] / nsamples).item())


if __name__ == '__main__':
    main()
