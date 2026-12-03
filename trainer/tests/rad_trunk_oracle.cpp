// Standalone test shim. pytest extracts the unmodified trellis routines into
// trellis.inc and compiles core/format/encoding.cpp without an engine build.
#include "encoding.h"
#include "lq_common.h"

#include <algorithm>
#include <cstring>
#include <vector>

using rad::fwht_inplace;
using lq::round_to;
#include "trellis.inc"

static int decode_trellis(const RadEncoding* encoding, const RadQuantWeight* weight,
                          const void* const* planes, int64_t row0, int64_t n, float* out) {
    return grid_tcq_decode(encoding, weight->rows, weight->cols, planes, row0, n, out);
}

extern "C" int decode_trunk(const char* descriptor, int64_t rows, int64_t cols, int64_t row0,
                            int64_t count, const void* const* planes, float* out) {
    RadEncoding encoding;
    std::memcpy(&encoding, descriptor, sizeof(encoding));
    rad::EncodedView view;
    rad::enc_view(encoding, rows, cols, planes, &view);
    rad::enc_add_decoder(decode_trellis);
    int result = rad::enc_decode_rows(view, row0, count, out);
    rad::enc_remove_decoder(decode_trellis);
    return result;
}
