import os
import subprocess

import torch
import torch.distributed as dist

def setup_distributed(backend="nccl", port=None):
    """Initialize distributed training with proper device assignment"""
    # 确保CUDA可用
    assert torch.cuda.is_available(), "CUDA is not available"

    # 获取rank信息
    if "SLURM_JOB_ID" in os.environ:
        # SLURM环境
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        local_rank = int(os.environ["SLURM_LOCALID"])

        # 设置主节点地址和端口
        if port is not None:
            os.environ["MASTER_PORT"] = str(port)
        elif "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = "29500"

        if "MASTER_ADDR" not in os.environ:
            node_list = os.environ["SLURM_NODELIST"]
            addr = subprocess.getoutput(f"scontrol show hostname {node_list} | head -n1")
            os.environ["MASTER_ADDR"] = addr
    else:
        # 非SLURM环境 (torchrun/手动启动)
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])

    # 关键修改1: 先设置当前GPU设备
    torch.cuda.set_device(local_rank)

    # 关键修改2: 创建torch.device对象
    device = torch.device(f"cuda:{local_rank}")

    # 初始化进程组
    dist.init_process_group(
        backend=backend,
        world_size=world_size,
        rank=rank,
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        # 关键修改3: 使用device对象而不是直接传local_rank
        device_id=device
    )


    return rank, world_size


# def setup_distributed(backend="nccl", port=None):
#     """AdaHessian Optimizer
#     Lifted from https://github.com/BIGBALLON/distribuuuu/blob/master/distribuuuu/utils.py
#     Originally licensed MIT, Copyright (c) 2020 Wei Li
#     """
#     num_gpus = torch.cuda.device_count()

#     if "SLURM_JOB_ID" in os.environ:
#         rank = int(os.environ["SLURM_PROCID"])
#         world_size = int(os.environ["SLURM_NTASKS"])
#         node_list = os.environ["SLURM_NODELIST"]
#         addr = subprocess.getoutput(f"scontrol show hostname {node_list} | head -n1")
#         # specify master port
#         if port is not None:
#             os.environ["MASTER_PORT"] = str(port)
#         elif "MASTER_PORT" not in os.environ:
#             os.environ["MASTER_PORT"] = "10685"
#         if "MASTER_ADDR" not in os.environ:
#             os.environ["MASTER_ADDR"] = addr
#         os.environ["WORLD_SIZE"] = str(world_size)
#         os.environ["LOCAL_RANK"] = str(rank % num_gpus)
#         os.environ["RANK"] = str(rank)
#     else:
#         rank = int(os.environ["RANK"])
#         world_size = int(os.environ["WORLD_SIZE"])

#     torch.cuda.set_device(rank % num_gpus)

#     dist.init_process_group(
#         backend=backend,
#         world_size=world_size,
#         rank=rank,
#     )
#     return rank, world_size
