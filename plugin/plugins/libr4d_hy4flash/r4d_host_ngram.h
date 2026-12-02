/* r4d_host_ngram.h -- host-side quantised embedding gather for embed_lookup_q.
 *
 * Pure host C++ (no HIP or ROCm headers). Implements RAD_DOMAIN_HOST embed_lookup_q with
 * single-scale FP8, per-row BF16/F32 FP8 scales, and plain BF16 tables, backed by a shared
 * row cache and O_DIRECT reads (io_uring with synchronous pread fallback).
 */
#ifndef RAD_R4D_HOST_NGRAM_H
#define RAD_R4D_HOST_NGRAM_H

#include "rad_abi.h"

#include <cstdint>

extern "C" {

/* Checks io_uring availability once per process and logs once if falling back to pread. */
int hy4_rad_init_ngram(const RadParam* p, int n_p, int rank, int world_size, void** out);

/* Executes embed_lookup_q on the host. */
int hy4_rad_embed_lookup_q(const RadArgs* a, RadStream stream);

/* Returns rows read from table files after draining the background ahead reader. */
uint64_t hy4_rad_ngram_reads(void);

}  /* extern "C" */

#endif  /* RAD_R4D_HOST_NGRAM_H */
