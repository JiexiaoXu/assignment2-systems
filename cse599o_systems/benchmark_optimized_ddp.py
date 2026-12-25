# benchmark_optimized_ddp.py
# -------------------------------------------------------------
# CSE 599O
#
# Extend your DDP benchmark to evaluate three optimized variants
# for the Transformer model:
#   (1) run_flat       
#   (2) run_individual 
#   (3) run_bucketed   
#
# The TA will execute your script using commands like:
#     srun --gpus-per-node=2 uv run benchmark_optimized_ddp.py --mode flat
#     srun --gpus-per-node=2 uv run benchmark_optimized_ddp.py --mode individual
#     srun --gpus-per-node=2 uv run benchmark_optimized_ddp.py --mode bucketed --bucket-mb 10
#
# Each function should measure and print out the following statistics:
#   - iteration time per step  → append to iteration_times
#   - communication time per step → append to comm_times
# -------------------------------------------------------------

import argparse
import torch
import torch.distributed as dist
# Any other necessary imports can be added here.
from cse599o_basics.optimizer import AdamW
from cse599o_basics.transformer_lm import TransformerLM
import os
import torch.multiprocessing as mp

BATCH_SIZE = 10
NUM_WARMUP = 5
NUM_ITERS = 5
VOCAB_SIZE = 50257
CTX_LEN = 20

# Any necessary helper functions can be defined here.
class DDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module):
        super(DDP, self).__init__()
        self.module = module
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self.all_reduce_hook_fn)

        self.all_reduce_handlers = []

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)
    
    def all_reduce_hook_fn(self, param):
        param.grad.data.div_(dist.get_world_size())
        handler = dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM, async_op=True)
        self.all_reduce_handlers.append(handler)


    def finish_gradient_synchronization(self):
        for handler in self.all_reduce_handlers:
            handler.wait()

        self.all_reduce_handlers.clear()

class BucketDDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module, bucket_mb: float):
        super(BucketDDP, self).__init__()
        self.module = module
        self.bucket_bytes = bucket_mb * 1024 * 1024
        self.in_bucket_params = []
        self.in_bucket_size = 0

        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self.all_reduce_hook_fn)

        self.all_reduce_handlers = []

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)
    
    def all_reduce_hook_fn(self, param):
        param_size_bytes = param.grad.data.numel() * param.grad.data.element_size()
        param.grad.data.div_(dist.get_world_size())

        self.in_bucket_params.append(param)
        self.in_bucket_size += param_size_bytes

        # Process the bucket if the current parameter exceeds the bucket size
        if self.in_bucket_size > self.bucket_bytes:
            self.process_bucket()

    def process_bucket(self):
        if not self.in_bucket_params:
            return

        bucket_grads = torch.cat([p.grad.data.view(-1) for p in self.in_bucket_params])
        bucket_params = list(self.in_bucket_params)
        handler = dist.all_reduce(bucket_grads, op=dist.ReduceOp.SUM, async_op=True)
        self.all_reduce_handlers.append((handler, bucket_params, bucket_grads))

        self.in_bucket_params.clear()
        self.in_bucket_size = 0


    def finish_gradient_synchronization(self):
        # process remaining grads
        self.process_bucket()  

        for handler, params, grads in self.all_reduce_handlers:
            handler.wait()
            offset = 0

            # reshape and copy the reduced grads
            for param in params:
                numel = param.grad.data.numel()
                param.grad.data.copy_(grads[offset:offset + numel].view_as(param.grad.data))
                offset += numel

        self.all_reduce_handlers.clear()

# You can change the function and variable names as needed.
def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
        dist.barrier()
        dist.destroy_process_group()

def get_model(rank):
    vocab_size = 50257

    d_model = 1280
    dff = 5120
    num_layers = 16
    num_heads = 20
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=CTX_LEN,
        d_model=d_model,
        dff=dff,
        num_layers=num_layers,
        num_heads=num_heads,
        theta=10000,
        device=f"cuda:{rank}"
    )
    return model

def get_optimizer(model):
    optimizer = AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    return optimizer

def get_data_per_rank(data, rank, world_size):
    batch_size = data.size(0) // world_size
    return data[rank * batch_size:(rank + 1) * batch_size].to(f"cuda:{rank}")

def warmup(model, data_chunk):
    model.eval()
    for _ in range(NUM_WARMUP):
        outputs = model(data_chunk)
        loss = outputs.mean()
        loss.backward()

def run_naive_ddp_worker(rank, world_size, data, iteration_times_p, comm_times_p):
    """Run one DDP worker process."""
    setup(rank, world_size)

    model = get_model(rank)
    optimizer = get_optimizer(model)
    data_chunk = get_data_per_rank(data, rank, world_size)

    warmup(model, data_chunk)

    model.train()
    itr_times = []
    itr_start = torch.cuda.Event(enable_timing=True)
    itr_end = torch.cuda.Event(enable_timing=True)

    comm_times = []
    comm_start = torch.cuda.Event(enable_timing=True)
    comm_end = torch.cuda.Event(enable_timing=True)

    for _ in range(NUM_ITERS):
        itr_start.record()
        
        optimizer.zero_grad()

        outputs = model(data_chunk)
        loss = outputs.mean()
        loss.backward()
        
        # Naive all-reduce of gradients
        comm_time = 0
        for param in model.parameters():
            if param.grad is not None:
                comm_start.record()
                dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
                comm_end.record()

                torch.cuda.synchronize()
                comm_time += comm_start.elapsed_time(comm_end)

                param.grad.data /= world_size
        comm_times.append(comm_time)
        optimizer.step()
        itr_end.record()
        torch.cuda.synchronize()
        itr_times.append(itr_start.elapsed_time(itr_end))

    # Only one device return the data
    if rank == 0:
        iteration_times_p.extend(itr_times)
        comm_times_p.extend(comm_times)

    cleanup()


def run_flat_worker_ddp(rank, world_size, data, iteration_times_p, comm_times_p):
    """A naive DDP training loop for reference."""
    setup(rank, world_size)

    model = get_model(rank)
    optimizer = get_optimizer(model)
    batch_size = data.size(0) // world_size
    data_chunk = data[rank * batch_size:(rank + 1) * batch_size]
    data_chunk = data_chunk.to(f"cuda:{rank}")
    
    model.eval()
    for _ in range(NUM_WARMUP):
        outputs = model(data_chunk)
        loss = outputs.mean()
        loss.backward()

    model.train()
    itr_times = []
    itr_start = torch.cuda.Event(enable_timing=True)
    itr_end = torch.cuda.Event(enable_timing=True)

    comm_times = []
    comm_start = torch.cuda.Event(enable_timing=True)
    comm_end = torch.cuda.Event(enable_timing=True)

    for _ in range(NUM_ITERS):
        itr_start.record()
        
        optimizer.zero_grad()

        outputs = model(data_chunk)
        loss = outputs.mean()
        loss.backward()
        
        # concat gradients
        concat_grads = torch.cat([param.grad.data.view(-1) for param in model.parameters() if param.grad is not None])
        comm_start.record()
        dist.all_reduce(concat_grads, op=dist.ReduceOp.SUM)
        comm_end.record()

        torch.cuda.synchronize()
        comm_times.append(comm_start.elapsed_time(comm_end))

        # reshaped the reduced gradients by offsets
        offset = 0
        for param in model.parameters():
            if param.grad is not None:
                numel = param.grad.data.numel()
                param.grad.data.copy_(concat_grads[offset:offset + numel].view_as(param.grad.data) / world_size)
                offset += numel
        
        optimizer.step()
        itr_end.record()
        torch.cuda.synchronize()
        itr_times.append(itr_start.elapsed_time(itr_end))

    # Only one device return the data
    if rank == 0:
        iteration_times_p.extend(itr_times)
        comm_times_p.extend(comm_times)

    cleanup()


def run_indiv_worker_ddp(rank, world_size, data, iteration_times_p, comm_times_p):
    """A naive DDP training loop for reference."""
    setup(rank, world_size)

    model = DDP(get_model(rank))
    optimizer = get_optimizer(model)
    batch_size = data.size(0) // world_size
    data_chunk = data[rank * batch_size:(rank + 1) * batch_size]
    data_chunk = data_chunk.to(f"cuda:{rank}")
    
    model.eval()
    for _ in range(NUM_WARMUP):
        outputs = model(data_chunk)
        loss = outputs.mean()
        loss.backward()

    model.finish_gradient_synchronization() 
    optimizer.zero_grad()

    model.train()
    itr_times = []
    itr_start = torch.cuda.Event(enable_timing=True)
    itr_end = torch.cuda.Event(enable_timing=True)

    comm_times = []
    comm_start = torch.cuda.Event(enable_timing=True)
    comm_end = torch.cuda.Event(enable_timing=True)

    for _ in range(NUM_ITERS):
        itr_start.record()
        optimizer.zero_grad()

        outputs = model(data_chunk)
        loss = outputs.mean()
        loss.backward()
        model.finish_gradient_synchronization()
        optimizer.step()

        itr_end.record()
        torch.cuda.synchronize()
        itr_times.append(itr_start.elapsed_time(itr_end))

    # Only one device return the data
    if rank == 0:
        iteration_times_p.extend(itr_times)
        comm_times_p.extend(comm_times)

    cleanup()


def run_bucket_worker_ddp(rank, world_size, data, bucket_mb, iteration_times_p, comm_times_p):
    """A naive DDP training loop for reference."""
    setup(rank, world_size)

    model = BucketDDP(get_model(rank), bucket_mb)
    optimizer = get_optimizer(model)
    batch_size = data.size(0) // world_size
    data_chunk = data[rank * batch_size:(rank + 1) * batch_size]
    data_chunk = data_chunk.to(f"cuda:{rank}")
    
    model.eval()
    for _ in range(NUM_WARMUP):
        outputs = model(data_chunk)
        loss = outputs.mean()
        loss.backward()

    model.finish_gradient_synchronization() 
    optimizer.zero_grad()

    model.train()
    itr_times = []
    itr_start = torch.cuda.Event(enable_timing=True)
    itr_end = torch.cuda.Event(enable_timing=True)

    comm_times = []
    comm_start = torch.cuda.Event(enable_timing=True)
    comm_end = torch.cuda.Event(enable_timing=True)

    for _ in range(NUM_ITERS):
        itr_start.record()
        optimizer.zero_grad()

        outputs = model(data_chunk)
        loss = outputs.mean()
        loss.backward()
        model.finish_gradient_synchronization()
        optimizer.step()

        itr_end.record()
        torch.cuda.synchronize()
        itr_times.append(itr_start.elapsed_time(itr_end))

    # Only one device return the data
    if rank == 0:
        iteration_times_p.extend(itr_times)
        comm_times_p.extend(comm_times)

    cleanup()

# ============================================================
# (0) Naive DDP
# ============================================================
# You can change the function and variable names as needed.
def run_naive(world_size, data, iteration_times, comm_times):
    """A naive DDP training loop for reference."""
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    itr_list = manager.list()
    comm_list = manager.list()

    mp.spawn(
        run_naive_ddp_worker,
        args=(world_size, data, itr_list, comm_list),
        nprocs=world_size,
        join=True,
    )

    iteration_times.extend(list(itr_list))
    comm_times.extend(list(comm_list))
    print("Transformer DDP benchmark naive completed.")

# ============================================================
# (1) Flat DDP
# ============================================================
# You can change the function and variable names as needed.
def run_flat(world_size, data, iteration_times, comm_times):
    """All-reduce a single flattened gradient tensor."""
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    itr_list = manager.list()
    comm_list = manager.list()

    mp.spawn(
        run_flat_worker_ddp,
        args=(world_size, data, itr_list, comm_list),
        nprocs=world_size,
        join=True,
    )

    iteration_times.extend(list(itr_list))
    comm_times.extend(list(comm_list))
    print("Transformer DDP benchmark flat completed.")


# ============================================================
# (2) Individual DDP
# ============================================================
# You can change the function and variable names as needed.
def run_individual(world_size, data, iteration_times, comm_times):
    """All-reduce each parameter's gradient individually."""
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    itr_list = manager.list()
    comm_list = manager.list()

    mp.spawn(
        run_indiv_worker_ddp,
        args=(world_size, data, itr_list, comm_list),
        nprocs=world_size,
        join=True,
    )

    iteration_times.extend(list(itr_list))
    comm_times.extend(list(comm_list))
    print("Transformer DDP benchmark individual completed.")


# ============================================================
# (3) Bucketed DDP
# ============================================================
# You can change the function and variable names as needed.
def run_bucketed(world_size, data, bucket_mb, iteration_times, comm_times):
    """Group gradients into buckets and all-reduce each bucket."""
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    itr_list = manager.list()
    comm_list = manager.list()

    mp.spawn(
        run_bucket_worker_ddp,
        args=(world_size, data, bucket_mb, itr_list, comm_list),
        nprocs=world_size,
        join=True,
    )

    iteration_times.extend(list(itr_list))
    comm_times.extend(list(comm_list))
    print("Transformer DDP benchmark bucketed completed.")


# ============================================================
# Benchmark Function
# ============================================================
# You can change the function and variable names as needed.
def benchmark_optimized_ddp():
    """Benchmark DDP variants on the Transformer model."""
    parser = argparse.ArgumentParser(description="Benchmark optimized DDP variants.")
    parser.add_argument(
        "--mode",
        type=str,
        default="flat",
        choices=["naive", "flat", "individual", "bucketed"],
        help="Select which DDP variant to benchmark.",
    )
    parser.add_argument(
        "--bucket-mb",
        type=int,
        default=10,
        help="Bucket size (in MB) for the bucketed DDP variant.",
    )
    args = parser.parse_args()

    world_size = 2
    assert world_size == torch.cuda.device_count()
    data = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, CTX_LEN))

    iteration_times = []
    comm_times = []

    if args.mode == "naive":
        run_naive(world_size, data, iteration_times, comm_times)
    elif args.mode == "flat":
        run_flat(world_size, data, iteration_times, comm_times)
    elif args.mode == "individual":
        run_individual(world_size, data, iteration_times, comm_times)
    elif args.mode == "bucketed":
        run_bucketed(world_size, data, args.bucket_mb, iteration_times, comm_times)
    print(f"Mode: {args.mode}")
    print(f"Iteration times: {iteration_times}")
    print(f"Communication times: {comm_times}")


if __name__ == "__main__":
    benchmark_optimized_ddp()
