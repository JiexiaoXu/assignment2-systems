# benchmark_naive_ddp.py
# -------------------------------------------------------------
# CSE 599O: Distributed Training Basics
#
# Implement a naive DDP version that reproduces the same model
# state as single-process training.
#
# The TA will test your implementation with the following commands:
#
# 1. To verify that DDP matches baseline (toy model):
#     srun --gpus-per-node=2 uv run benchmark_naive_ddp.py --model toy
# Expected output: "Naive DDP matches baseline!"
#
# 2. To output communication and step time (transformer model):
#     srun --gpus-per-node=2 uv run benchmark_naive_ddp.py --model transformer
# Expected output: communication and step time statistics
#
# -------------------------------------------------------------

# Any necessary imports can be added here.
import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cse599o_basics import AdamW
from tests.common import ToyModel

# Any necessary helper functions can be defined here.

# You can change the function and variable names as needed.
def run_naive_ddp_worker(rank, world_size, data, num_steps, result_queue):
    """Run one DDP worker process."""
    def setup(rank, world_size):
        import os
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "29500"

        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(rank)
    
    setup(rank, world_size)
    model = ToyModel().to(f"cuda:{rank}")
    batch_size = data.size(0) // world_size
    data_chunk = data[rank * batch_size:(rank + 1) * batch_size]
    
    optimizer = AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    
    for _ in range(num_steps):
        optimizer.zero_grad()
        
        outputs = model(data_chunk.to(f"cuda:{rank}"))
        loss = outputs.sum()
        loss.backward()
        
        # Naive all-reduce of gradients
        for param in model.parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
                param.grad.data /= world_size
        
        optimizer.step()
    
    if rank == 0:
        result_queue.put({name: param.detach().clone() for name, param in model.state_dict().items()})

# You can change the function and variable names as needed.
def run_baseline(data, num_steps):
    """Run single-process baseline for comparison."""
    model = ToyModel()
    
    optimizer = AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    
    for _ in range(num_steps):
        optimizer.zero_grad()
        
        outputs = model(data)
        loss = outputs.sum()
        loss.backward()
        optimizer.step()
    
    return {name: param.detach().clone() for name, param in model.state_dict().items()}

# You can change the function and variable names as needed.
def verify_naive_ddp():
    """Benchmark and verify naive DDP."""
    world_size = 2
    num_steps = 5
    data = torch.randn(10, 5)

    # Run baseline
    no_ddp_state = run_baseline(data, num_steps)

    # Set up multiprocessing for DDP
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_queue = manager.Queue()

    mp.spawn(
        run_naive_ddp_worker,
        args=(world_size, data, num_steps, result_queue),
        nprocs=world_size,
        join=True,
    )

    # Get model state from DDP
    ddp_state = result_queue.get()
    
    assert len(no_ddp_state) > 0, "model state from baseline is empty"
    for name in no_ddp_state:
        assert torch.allclose(no_ddp_state[name], ddp_state[name], atol=1e-6)
    print("Naive DDP matches baseline!")
  
# You can change the function and variable names as needed.  
def timing_naive_ddp():
    """Timing benchmark for naive DDP with transformer model."""
    # TODO
    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["toy", "transformer"], default="toy")
    args = parser.parse_args()

    if args.model == "toy":
        verify_naive_ddp()
    elif args.model == "transformer":
        timing_naive_ddp()