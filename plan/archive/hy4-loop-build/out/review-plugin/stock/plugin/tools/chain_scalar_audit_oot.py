#!/usr/bin/env python3
"""chain_scalar_audit_oot.py BUILD_DIR OUT_DIR [--check] [--list] [--reuse]

A chained wait ends with an acquire: the agent-scope fence for the vector caches and, unless the
kernel's wait leaves it out, `s_dcache_inv` for the scalar data cache. A kernel may use the
vector-only wait only when nothing it reads behind the wait goes through a scalar load.

This audit compiles every OOT HIP unit under /plugins/exl3i/ or /plugins/libr4d_*/ to gfx1201
assembly using compile_commands.json and checks each chained (`r4dchain`) kernel: one that has no
`s_dcache_inv` must have no scalar load from a base other than the kernel argument segment (s[0:1])
behind its in-kernel acquire (`global_inv` at device or system scope).

--list also lists the kernels that keep s_dcache_inv, with their scalar-load counts.
--check exits 1 when a kernel breaks the rule or when zero OOT HIP units are found.
"""
import concurrent.futures as cf
import json
import os
import re
import shlex
import subprocess
import sys


def sregs(t):
    """Return the scalar register indices named by an operand, or [] for non-SGPR operands."""
    m = re.fullmatch(r"s\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"s(\d+)", t)
    return [int(m.group(1))] if m else []


def compile_unit(entry, out_dir, reuse):
    args = shlex.split(entry["command"])
    cmd = []
    i = 0
    while i < len(args):
        if args[i] == "-o":
            i += 2
            continue
        if args[i] == "-c":
            i += 1
            continue
        if args[i].startswith("--offload-arch=") and args[i] != "--offload-arch=gfx1201":
            i += 1
            continue
        if args[i] == "--no-offload-compress":
            i += 1
            continue
        cmd.append(args[i])
        i += 1
    out_s = os.path.join(out_dir, os.path.basename(entry["file"]) + ".s")
    cmd += shlex.split(os.environ.get("AUDIT_FLAGS", ""))
    if reuse and os.path.exists(out_s):
        return out_s, True
    cmd = [x for x in cmd if x != entry["file"]] + [
        "--offload-device-only",
        "-S",
        "-o",
        out_s,
        entry["file"],
    ]
    res = subprocess.run(cmd, cwd=entry["directory"], capture_output=True, text=True)
    if res.returncode:
        print("FAIL", entry["file"], res.stderr[-400:])
        return None, False
    return out_s, True


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        print("usage: chain_scalar_audit_oot.py BUILD_DIR OUT_DIR [--check] [--list] [--reuse]",
              file=sys.stderr)
        return 2
    bd, out = os.path.abspath(args[0]), os.path.abspath(args[1])
    check = "--check" in sys.argv
    list_kept = "--list" in sys.argv
    reuse = "--reuse" in sys.argv
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(bd, "compile_commands.json"), "r", encoding="utf-8") as fh:
        cc = json.load(fh)
    units = [
        e for e in cc
        if e["file"].endswith(".hip")
        and ("/plugins/exl3i/" in e["file"] or "/plugins/libr4d_" in e["file"])
    ]
    if not units:
        print("ERROR: no OOT HIP translation units found under /plugins/exl3i/ or /plugins/libr4d_*/ "
              "in %s" % os.path.join(bd, "compile_commands.json"), file=sys.stderr)
        return 1 if check else 0

    jobs = int(os.environ.get("J", "12"))
    sfs = []
    compile_fail = 0
    with cf.ThreadPoolExecutor(jobs) as ex:
        for out_s, ok in ex.map(lambda e: compile_unit(e, out, reuse), units):
            if ok and out_s:
                sfs.append(out_s)
            else:
                compile_fail += 1

    bad = nk = skip = keep = 0
    for fn in sorted(sfs):
        cur = None
        rows = []
        with open(fn, "r", errors="replace") as fh:
            for line in fh:
                m = re.match(r"^(_Z\S+):\s*; @", line)
                if m:
                    cur = {"name": m.group(1), "inv": 0, "dc": 0, "after": 0, "ex": [], "k": {0, 1}}
                    rows.append(cur)
                    continue
                if cur is None:
                    continue
                s = line.strip()
                if not s or s.startswith((".", ";")):
                    continue
                if s.startswith("global_inv") and ("SCOPE_DEV" in s or "SCOPE_SYS" in s):
                    cur["inv"] += 1
                if s.startswith("s_dcache_inv"):
                    cur["dc"] += 1
                ops = [o.strip() for o in s.split(None, 1)[1].split(",")] if " " in s else []
                op = s.split()[0]
                if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
                    base = None if op.startswith("s_buffer") else sregs(ops[1])
                    if cur["inv"] > 0 and not (base and all(r in cur["k"] for r in base)):
                        cur["after"] += 1
                        if len(cur["ex"]) < 2:
                            cur["ex"].append(s)
                    for r in sregs(ops[0]):
                        cur["k"].discard(r)
                elif ops and sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
                    d = sregs(ops[0])
                    srcs = [sregs(o) for o in ops[1:]]
                    src0 = srcs[0] if srcs else []
                    derived = False
                    if op in ("s_mov_b64", "s_mov_b32") and src0:
                        derived = all(r in cur["k"] for r in src0)
                    elif op in (
                        "s_add_nc_u64",
                        "s_add_u32",
                        "s_add_co_u32",
                        "s_add_nc_u32",
                        "s_add_co_ci_u32",
                        "s_addc_u32",
                    ) and src0:
                        derived = all(r in cur["k"] for r in src0)
                    elif op == "s_cselect_b32" and src0:
                        derived = all(r in cur["k"] for r in src0)
                    if derived:
                        cur["k"].update(d)
                    else:
                        for r in d:
                            cur["k"].discard(r)
        for r in rows:
            if "r4dchain" not in r["name"]:
                continue
            nk += 1
            if r["dc"]:
                keep += 1
                if list_kept:
                    print("keeps s_dcache_inv: %-90s scalar loads behind the acquire: %d" %
                          (r["name"][:90], r["after"]))
                continue
            skip += 1
            if r["after"]:
                bad += 1
            print("%s skips s_dcache_inv: %-90s scalar loads behind the acquire: %d %s" %
                  ("BAD" if r["after"] else "ok ", r["name"][:90], r["after"], r["ex"]))

    print("chained kernels %d: keep s_dcache_inv %d, skip it %d, of those with a scalar load behind the acquire %d" %
          (nk, keep, skip, bad))
    if check and (bad or compile_fail or nk == 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
