# M3 m350 decoder and frozen base

## CPU reference

`RadFile` maps RAD2 read-only and validates the section, entry and plane bounds. The normal loader
checks the configured SHA-256 before opening the mapping. The pinned m350 config uses keptn revision
`39c05295bc8cdf3bf08415d02cb760a64989be95` and file SHA-256
`c4761bd3df5769e4d0427e643ca96fd1747c82b157da84f7c5da8632d5ccc913`.
The first successful verification streams all 139 GB and writes an atomic marker to
`state/rad-verified/` in the trainer project. Cache, train, and reference-check commands reuse it
while the file's resolved path, revision, expected hash, size, mtime, inode, device and ctime match.
`--verify-rad-sha256` forces a new check. The full hash of the SERVE copy is queued for the heavy
lane. A toy RAD test verifies marker creation, reuse, staleness and forced rehash.

Use `trainer/configs/hy4-flash-m350-mi300x.json` for both `cache` and `train`. Set `rad_path`
to the pinned file. The config pins the tokenizer directory, Tencent revision and SHA-256 of
the vocabulary, tokenizer configuration and chat template. The loader verifies these against
the dataset manifest and local files. Hy4 architecture metadata and Engram hash constants come
from the RAD itself. The existing FP8 config and the scalar `base: "fp8"` switch are accepted.
Cache manifests and checkpoints include the RAD SHA-256 and revision.

`RadWeightProvider.decode` is the CPU reference for contiguous FP32 row ranges. The loader
decodes the needed trunk once into resident BF16 linears and keeps the FP32 head on the base
device in train and online phases. A shape inventory of cached train layers 11–41 totals
9,264,260,272 bytes of resident non-head weights, including the Engram projections. Engram tables
stay packed on the host and gather only requested rows. The stored E4M3 already accounts for
embedding quantization in all phases. For parity, serve with `RADIANCE_HY4_ENGRAM_EPS=f32`.

The routed path stages FP32 results in chunks of 256 rows into one reused BF16 gate-up/down pair
per base device. The pair occupies about 14.2 MB. It leases the scratch through each forward or
backward layer visit and consumes one expert at a time. CUDA stream events protect the final
read before the next visit overwrites the storage. Backward re-decodes the active experts and
computes activation and router gradients with the existing nonreentrant checkpointing. The T=1
teacher and the student traverse the same frozen weights.

## Device implementation and MI300X budget

- Load packed expert planes for cached training layers 11–41 into HBM, grouped by layer, projection
  and rate. Stage descriptors and the MAD lookup data alongside them. Prepare only the prefix
  needed by the cache command. Keep packed Engram mmap-backed on the host.
- Decode tiles with a Triton kernel that gathers bit windows, applies the MAD lookup and restores
  tile order. For each 128-row by 128-column block, apply K Hadamard, the appropriate input
  scale half, N Hadamard and output scale in FP32, then round once to BF16. Trunk kernels follow
  the same row-range interface and use the reference scale product and butterfly order.
- Start with device parity against FP32 reference slices and BF16 round-to-nearest-even. Batch
  decode by expert and use grouped BF16 GEMMs for dispatch. Advance scratch ownership with
  stream events after the last GEMM reader, including backward. Fuse checkpoint replay and
  backward scratch lifetimes before profiling so the replayed decode can serve both.
- Budget about 127–128 GB at a 16k-token microbatch, in decimal GB. This includes 52.1 packed
  experts, about 9.26 for the resident non-routed trunk, 14.5 for two 7.25 GB BF16 expert layer buffers,
  11 for the FP32 head, adapter, optimizer, loss chunking and slack, and about 40.2 for the
  activation and attention envelope. The 128 GB target assumes the future staged device
  implementation. The current reference uses 14.2 MB of device expert scratch and maps the
  packed weights on the host.
- The planning estimate is 5–7 ms of compiled decode per layer visit, pending MI300X measurement.
  At a mean T of 2.5, about 103 visits per microbatch with shared checkpoint replay/backward
  scratch give 0.52–0.72 s, or about 2–6% of an estimated 12–25 s step per microbatch.
  Separate backward decoding as in the CPU reference can raise this to about 139 visits,
  0.70–0.97 s, or roughly 3–8%. Profile HBM bandwidth, occupancy, synchronization and decode
  wall time at the actual pilot shapes before sizing the microbatch.

## Engine-linked verification

The desk oracle compiled keptn's two C sources and a standalone trunk shim using
`encoding.cpp` and the unmodified `grid_tcq_decode` from `lq_grid.cpp`. It compared
the FP32 arrays as uint32 bits. The shim passes the exact RAD file encoding descriptors to
`enc_view`. The 46 real m350 comparisons cover both u5 trellis run lengths, i8 with and
without FWHT, E4M3 Engram, plain BF16 and FP32, and EXL3 MAD gate-up and down at all five
stored rates. The samples include layer 0's dense MLP, shared and latent projections, and the
first, middle and last expert rows. The tests build only temporary host oracles.

For M3 step 5, use the pinned serving build's RadFile reader and registered libquant and EXL3
decoders with `enc_decode_rows`. Dump the same named slices as FP32. Give trellis the full
containing run and compare its requested subrange. Use both fused expert scale halves and a
row range crossing their boundary. The oracle tests establish arithmetic parity. The engine-linked
check still needs to verify the shipped decoder registration, the serving build's reader and
layer mapping. Compare T=1 activations to Radiance taps in step 6, conditioning on dispatch and
indexer selection and accounting for the serving kernels' activation quantization.
