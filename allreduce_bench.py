import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import csv

def setup(rank, world_size):
    # Placeholder for setup code
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def benchmark(rank, world_size, data_size, iterations, result_file):
    """Benchmark the allreduce operation"""
    setup(rank, world_size)

    # warm-up
    data = torch.randn((data_size,), device=f"cuda:{rank}", dtype=torch.float32)
    for _ in range(10):
        dist.all_reduce(data, op=dist.ReduceOp.SUM)
    dist.barrier()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(iterations):
        dist.all_reduce(data, op=dist.ReduceOp.SUM)
    end_event.record()

    torch.cuda.synchronize()
    elapsed_time = start_event.elapsed_time(end_event)
    print(f"Rank {rank}: {elapsed_time} ms")

    if rank == 0:  # only one report throughput
        throughput = (
            (data_size * 4 * iterations) / (elapsed_time / 1000) / (1024**2)
        )  # MB/s
        data_size_mb = data_size / (1024**2)
        
        with open(result_file, "a") as f:
            writer = csv.writer(f)
            writer.writerow([world_size, data_size_mb, throughput])
    cleanup()


if __name__ == "__main__":
    print("Starting Allreduce Benchmark...")
    world_sizes = [2, 4, 8]
    mb_size = 1024 * 1024  # 1 MB
    data_sizes = [
        1 * mb_size,
        10 * mb_size,
        100 * mb_size,
        1024 * mb_size,
    ]  # 1MB, 10MB, 100MB, 1GB
    
    iterations = 20

    result_file = "allreduce.csv"
    with open(result_file, "w") as f:
        writer = csv.writer(f)
        writer.writerow(["num_gpus", "data_size_mb", "throughput_mb_s"])

    for world_size in world_sizes:
        print(f"Benchmarking with {world_size} GPUs...")
        for data_size in data_sizes:
            mp.spawn(
                benchmark,
                args=(world_size, data_size, iterations, result_file,),
                nprocs=world_size,
            join=True,
        )
            
    print(f"Benchmark results saved to {result_file}")