#include "loop_lerp.h"
#include "rad_abi_layout.h"

#include <cmath>

namespace {

const RadParamSpec params[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },
    { "n", RAD_P_INT, RAD_REQUIRED, 0 },
    { "lambda", RAD_P_F64, RAD_REQUIRED, 0 },
};
const RadOperandSpec operands[] = {
    { "input", RAD_OPD_IN, 0 },
    { "block", RAD_OPD_IN, 0 },
    { "output", RAD_OPD_OUT, 0 },
};
const RadOpSchema schema = {
    "loop_lerp", params, 3, operands, 3,
    "BF16 output = input + lambda * (block - input) on [M,n] rows. Output may alias block.",
};
const RadPluginInfo info = {
    RAD_PLUGIN_KERNEL, "hy4loop", "0.1.0", "Hy4-flash loop damping", "gfx1201",
};
const RadConstraint constraints[] = { RAD_CGE("M", 1), RAD_CGE("n", 1) };

bool row_view(const RadTensor* t, int64_t rows, int64_t cols) {
    return t && t->data && t->dtype == RAD_BF16 && t->rank == 2 &&
           t->shape[0] == rows && t->shape[1] == cols &&
           t->stride[0] >= cols && t->stride[1] == 1;
}

int reference(const RadArgs* a, RadStream) {
    LoopLerpCall c{};
    const int rc = loop_lerp_args(a, c);
    if (rc != RAD_OK) return rc;
    for (int64_t row = 0; row < c.rows; ++row) {
        const auto* input = c.input + row * c.input_stride;
        const auto* block = c.block + row * c.block_stride;
        auto* output = c.output + row * c.output_stride;
        for (int64_t col = 0; col < c.cols; ++col) {
            const uint16_t x = input[col], y = block[col];
            const float x32 = rad_bf16_to_f32(x), y32 = rad_bf16_to_f32(y);
            output[col] = c.lambda == 0 ? x : c.lambda == 1 ? y :
                          rad_f32_to_bf16(x32 + c.lambda * (y32 - x32));
        }
    }
    return RAD_OK;
}

RadKernelInfo row(const char* name, RadLaunchFn launch, int domain) {
    RadKernelInfo r{};
    r.name = name;
    r.op = schema.op;
    r.family = "elem";
    r.computes = "Damp a repeated Hy4-flash block or layer";
    r.shape = "Any [M,n] row views";
    r.dtypes = "bf16, f32 arithmetic";
    r.constraints = constraints;
    r.n_constraints = 2;
    r.domain = domain;
    r.priority = domain == RAD_DOMAIN_DEVICE ? 100 : 0;
    r.launch = launch;
    return r;
}

} // namespace

int loop_lerp_args(const RadArgs* args, LoopLerpCall& c) {
    if (!args) return RAD_E_INVAL;
    const RadTensor* input = rad_arg_in(args, 0);
    const RadTensor* block = rad_arg_in(args, 1);
    const RadTensor* output = rad_arg_in(args, 2);
    const int64_t cols = rad_args_geti_or(args, "n", 0);
    const double lambda = rad_args_getf_or(args, "lambda", -1);
    if (!output || output->rank != 2 || cols <= 0 || output->shape[0] <= 0 ||
        !std::isfinite(lambda) || lambda < 0 || lambda > 1)
        return RAD_E_SHAPE;
    const int64_t rows = output->shape[0];
    if (!row_view(input, rows, cols) || !row_view(block, rows, cols) ||
        !row_view(output, rows, cols))
        return RAD_E_SHAPE;
    c = {static_cast<const uint16_t*>(input->data), static_cast<const uint16_t*>(block->data),
         static_cast<uint16_t*>(output->data), rows, cols, input->stride[0], block->stride[0],
         output->stride[0], static_cast<float>(lambda)};
    return RAD_OK;
}

extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info() { return &info; }
extern "C" int rad_plugin_reference() { return 0; }
extern "C" int rad_kernel_schema_count() { return 1; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i == 0 ? &schema : nullptr; }
extern "C" int rad_kernel_count() { return 2; }
extern "C" int rad_kernel_reference(int i) { return i == 1; }
extern "C" int rad_kernel_concurrent(int i) { return i == 0; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    static const RadKernelInfo rows[] = {
        row("hy4_loop_lerp", loop_lerp_device, RAD_DOMAIN_DEVICE),
        row("ref_hy4_loop_lerp", reference, RAD_DOMAIN_HOST),
    };
    return i >= 0 && i < 2 ? &rows[i] : nullptr;
}
