"""Command line entry point for the data preparation pipeline."""
import argparse
import json
import math
import sys
from pathlib import Path

from .collect import collect, fake_endpoint
from .pool import SOURCES, SPLITS, build_pool, fetch_sources
from .shards import SEQUENCE_LENGTH, Codec, radiance_preflight, write_shards
from .verify import verify

PROFILES = ("hy4", "qwen", "moonlight")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive duration")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    pool = commands.add_parser("pool", help="Build a licensed, decontaminated prompt pool")
    pool.add_argument("--cache", type=Path, default=Path(".cache/data/sources"))
    pool.add_argument("--profile", choices=("pilot", "full"), default="pilot")
    pool.add_argument("--exclude", type=Path, required=True, action="append",
                      help="Evaluation or BetterBench JSONL with a prompt field (repeatable)")
    pool.add_argument("--output", type=Path, required=True)
    pool.add_argument("--tokenizer-dir", type=Path,
                      help="Filter Hy4 prompt controls and reserve at least 128 response tokens")
    pool.add_argument("--download", action="store_true", help="Download the pinned training files")

    gather = commands.add_parser("collect", help="Query the T=1 teacher or exercise the loopback stub")
    gather.add_argument("--pool", type=Path, required=True)
    gather.add_argument("--output", type=Path, required=True)
    gather.add_argument("--journal", type=Path, required=True)
    gather.add_argument("--model", required=True, help="API model ID")
    gather.add_argument("--teacher", required=True, help="Immutable model/container and serving settings label")
    gather.add_argument("--profile", choices=PROFILES, required=True)
    gather.add_argument("--tokenizer-dir", type=Path)
    gather.add_argument("--base-url", help="OpenAI-compatible base URL ending in /v1")
    gather.add_argument("--clients", type=positive_int, default=16)
    gather.add_argument("--attempts", type=positive_int, default=3)
    gather.add_argument("--timeout", type=positive_seconds, default=600.0)
    gather.add_argument("--temperature", type=float)
    gather.add_argument("--top-p", type=float)
    gather.add_argument("--top-k", type=nonnegative_int)
    gather.add_argument("--repetition-penalty", type=positive_seconds)
    gather.add_argument("--seed", type=nonnegative_int)
    gather.add_argument("--return-token-ids", action=argparse.BooleanOptionalAction,
                        help="Request the endpoint's return_token_ids extension (Hy4 default)")
    gather.add_argument("--eval", dest="evaluation", action="store_true",
                        help="Use frozen evaluation rows with a uniform response cap and a 6144-token context")
    gather.add_argument("--max-tokens", type=positive_int, help="Default 1800 for training, 3072 for evaluation")
    gather.add_argument("--max-new", type=positive_int, help="Number of additional requests this invocation")
    gather.add_argument("--split", dest="splits", choices=SPLITS, action="append")
    gather.add_argument("--bucket", dest="buckets", choices=SOURCES, action="append")
    gather.add_argument("--source", dest="sources", action="append", help="Source dataset repo (repeatable)")
    gather.add_argument("--difficulty", dest="difficulties", action="append",
                        help="Difficulty label from the pool or attrition report (repeatable)")
    gather.add_argument("--mode", choices=("direct", "think"))
    gather.add_argument("--dry-run", action="store_true")

    checks = commands.add_parser("verify", help="Keep verified responses and retention chat")
    checks.add_argument("--input", type=Path, required=True)
    checks.add_argument("--output", type=Path, required=True)
    checks.add_argument("--test-timeout", type=positive_seconds, default=2.0)
    checks.add_argument("--allow-dry-run", action="store_true")

    shards = commands.add_parser("tokenize", help="Write padded JSONL training shards")
    shards.add_argument("--input", type=Path, required=True)
    shards.add_argument("--output-dir", type=Path, required=True)
    shards.add_argument("--profile", choices=PROFILES, required=True)
    shards.add_argument("--tokenizer-dir", type=Path, required=True)
    shards.add_argument("--rows-per-shard", type=positive_int, default=1024)
    shards.add_argument("--allow-dry-run", action="store_true")

    preflight = commands.add_parser("preflight", help="Compare tokenizer output with Radiance without generation")
    preflight.add_argument("--pool", type=Path, required=True)
    preflight.add_argument("--tokenizer-dir", type=Path, required=True)
    preflight.add_argument("--base-url", required=True, help="Radiance root URL, without /v1")
    preflight.add_argument("--model", required=True)
    preflight.add_argument("--samples", type=positive_int, default=100)
    preflight.add_argument("--timeout", type=positive_seconds, default=10.0)
    return parser


def run(args):
    if args.command == "pool":
        if args.download:
            fetch_sources(args.cache)
        codec = Codec("hy4", args.tokenizer_dir) if args.tokenizer_dir else None
        return build_pool(args.cache, args.profile, args.exclude, args.output,
                          codec=codec, max_prefix_tokens=SEQUENCE_LENGTH - 129, balance=args.profile == "pilot")
    if args.command == "collect":
        args.sequence_length = 6144 if args.evaluation else SEQUENCE_LENGTH
        max_output = 3072 if args.evaluation else SEQUENCE_LENGTH
        if args.max_tokens is None:
            args.max_tokens = max_output if args.evaluation else 1800
        if args.clients > 128 or args.attempts > 5 or args.max_tokens > max_output:
            raise ValueError(f"Limits are 128 clients, 5 attempts and {max_output} new tokens")
        if args.evaluation and (args.profile != "hy4" or args.dry_run):
            raise ValueError("--eval requires a real Hy4 endpoint")
        if args.temperature is not None and not 0 <= args.temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2")
        if args.top_p is not None and not 0 < args.top_p <= 1:
            raise ValueError("Top-p must be greater than 0 and at most 1")
        codec = Codec(args.profile, args.tokenizer_dir) if args.tokenizer_dir else None
        if args.dry_run:
            if args.base_url:
                raise ValueError("Dry run uses its own stub URL")
            with fake_endpoint() as url:
                return collect(args, url, codec)
        if args.base_url is None or codec is None:
            raise ValueError("Real collection requires --base-url and --tokenizer-dir")
        url = args.base_url.rstrip("/") + "/chat/completions"
        return collect(args, url, codec)
    if args.command == "verify":
        return verify(args.input, args.output, args.test_timeout, args.allow_dry_run)
    if args.command == "tokenize":
        codec = Codec(args.profile, args.tokenizer_dir)
        return write_shards(args.input, args.output_dir, codec, args.rows_per_shard, args.allow_dry_run)
    codec = Codec("hy4", args.tokenizer_dir)
    return radiance_preflight(args.pool, args.base_url, args.model, args.samples, codec, args.timeout)


def main():
    args = build_parser().parse_args()
    try:
        result = run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"loop_data: {exc}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
