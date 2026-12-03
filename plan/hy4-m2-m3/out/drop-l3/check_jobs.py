"""Run collect.jobs (the --eval loader with the hy4 codec) over a frozen set without a server."""
import sys
from argparse import Namespace
from pathlib import Path

from loop_data.collect import jobs
from loop_data.shards import Codec

codec = Codec("hy4", Path(sys.argv[2]))
args = Namespace(evaluation=True, splits=None, buckets=None, sources=None, difficulties=None, profile="hy4",
                 mode=None, max_tokens=3072, sequence_length=6144)  # __main__ sets 6144 for --eval
rows = list(jobs(Path(sys.argv[1]), set(), args, codec))
print(Path(sys.argv[1]).name, "jobs", len(rows), "control-token rows", sum(limit < 0 for _, limit in rows),
      "min limit", min(limit for _, limit in rows))
