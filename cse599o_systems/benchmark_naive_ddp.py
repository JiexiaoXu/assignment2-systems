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
from cse599o_basics.optimizer import AdamW
from cse599o_basics.transformer_lm import TransformerLM
from tests.common import ToyModel
import numpy as np
import random

# Any necessary helper functions can be defined here.
def set_seed(seed):
    """Sets the seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # for all GPUs
    np.random.seed(seed)
    random.seed(seed)

def run_transformer_ddp_worker(rank, world_size, data, num_steps, result_queue):
    """Run one DDP worker process."""
    def setup(rank, world_size):
        import os
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "29500"

        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(rank)

    def cleanup():
        dist.barrier()
        dist.destroy_process_group()

    setup(rank, world_size)
    set_seed(42)

    vocab_size = 50257
    ctx_len = 20
    d_model = 1280
    dff = 5120
    num_layers = 16
    num_heads = 20
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=ctx_len,
        d_model=d_model,
        dff=dff,
        num_layers=num_layers,
        num_heads=num_heads,
        theta=10000,
        device=f"cuda:{rank}"
    )

    optimizer = AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    batch_size = data.size(0) // world_size
    data_chunk = data[rank * batch_size:(rank + 1) * batch_size]

    itr_start = torch.cuda.Event(enable_timing=True)
    itr_end = torch.cuda.Event(enable_timing=True)
    itr_times = []

    comm_start = torch.cuda.Event(enable_timing=True)
    comm_end = torch.cuda.Event(enable_timing=True)
    comm_times = []
    
    for _ in range(num_steps):
        itr_start.record()
        optimizer.zero_grad()
        
        outputs = model(data_chunk.to(f"cuda:{rank}"))
        loss = outputs.mean()
        loss.backward()
        comm_time = 0

        # Naive all-reduce of gradients
        for param in model.parameters():
            if param.grad is not None:
                comm_start.record()
                dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
                comm_end.record()

                torch.cuda.synchronize()
                comm_time += comm_start.elapsed_time(comm_end)
                
                param.grad.data /= world_size

        comm_times.append(comm_time)
        itr_end.record()
        torch.cuda.synchronize()
        itr_times.append(itr_start.elapsed_time(itr_end))

    # Only one device return the data
    if rank == 0:
        ddp_state_cpu = {
            name: param.detach().cpu().clone() 
            for name, param in model.state_dict().items()
        }
        result_queue.put(ddp_state_cpu)
        print(f"Average iteration time per step: {np.mean(itr_times):.2f} ms")
        print(f"Average communication time per step: {np.mean(comm_times):.2f} ms")

    cleanup()

# You can change the function and variable names as needed.
def run_naive_ddp_worker(rank, world_size, data, num_steps, result_queue):
    """Run one DDP worker process."""
    def setup(rank, world_size):
        import os
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "29500"

        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(rank)

    def cleanup():
        dist.barrier()
        dist.destroy_process_group()

    setup(rank, world_size)
    set_seed(42)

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
        loss = outputs.mean()
        loss.backward()
        
        # Naive all-reduce of gradients
        for param in model.parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
                param.grad.data /= world_size
        
        optimizer.step()
    
    # Only one device return the data
    if rank == 0:
        ddp_state_cpu = {
            name: param.detach().cpu().clone() 
            for name, param in model.state_dict().items()
        }
        result_queue.put(ddp_state_cpu)

    cleanup()

# You can change the function and variable names as needed.
def run_baseline(data, num_steps):
    """Run single-process baseline for comparison."""
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ToyModel().to(device)
    data = data.to(device)
    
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
        loss = outputs.mean()
        loss.backward()
        optimizer.step()

    return {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}

# You can change the function and variable names as needed.
def verify_naive_ddp():
    """Benchmark and verify naive DDP."""
    world_size = 2
    num_steps = 5
    data = torch.randn(10, 10)
    assert data.size(0) % world_size == 0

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    world_size = 2
    num_steps = 5

    vocab_size = 50257
    ctx_len = 20
    batch_size = 8

    data = torch.randint(0, vocab_size, (batch_size, ctx_len))

    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_queue = manager.Queue()

    mp.spawn(
        run_transformer_ddp_worker,
        args=(world_size, data, num_steps, result_queue),
        nprocs=world_size,
        join=True,
    )
    print("Transformer DDP benchmark completed.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["toy", "transformer"], default="toy")
    args = parser.parse_args()

    if args.model == "toy":
        verify_naive_ddp()
    elif args.model == "transformer":
        timing_naive_ddp()