"""Run loop-trainer train and print torch peak memory at exit (the CLI prints it only for Hy4)."""
import atexit, json, sys
import torch
from loop_trainer.cli import main
atexit.register(lambda: print(json.dumps({
    "peak_torch_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
    "peak_torch_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)}), flush=True))
main(sys.argv[1:])
