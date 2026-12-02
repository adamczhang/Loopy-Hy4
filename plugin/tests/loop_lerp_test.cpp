// Launch both registered loop_lerp rows with a padded view and in-place output.
#include "rad_plugin.h"

#include <array>
#include <cstdio>
#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <string_view>

namespace {

constexpr int rows = 2, cols = 4, stride = 6;
using Values = std::array<uint16_t, rows * stride>;
constexpr Values x = {0x3F80, 0xC080, 0x4120, 0xBF80, 1, 2,
                      0x3F80, 0x3F81, 0x8000, 0x40A0, 3, 4};
constexpr Values y = {0x4040, 0x4000, 0x40C0, 0xBF80, 5, 6,
                      0x3F81, 0x3F82, 0x8000, 0x4040, 7, 8};
constexpr Values half = {0x4000, 0xBF80, 0x4100, 0xBF80, 5, 6,
                         0x3F80, 0x3F82, 0x0000, 0x4080, 7, 8};

RadTensor view(void* data) {
    RadTensor t{};
    t.data = data;
    t.dtype = RAD_BF16;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = cols;
    t.stride[0] = stride;
    t.stride[1] = 1;
    return t;
}

int launch(RadLaunchFn fn, void* input, void* block) {
    const RadTensor operands[] = {view(input), view(block), view(block)};
    const RadParam params[] = {RAD_INT("M", rows), RAD_INT("n", cols), RAD_F64("lambda", 0.5)};
    RadArgs args{};
    args.n_p = 3;
    args.p = params;
    args.n_t = 3;
    args.t = operands;
    return fn(&args, nullptr);
}

bool device_case(RadLaunchFn fn) {
    void* input = nullptr;
    void* block = nullptr;
    Values got{};
    const bool ok = hipMalloc(&input, sizeof(x)) == hipSuccess &&
                    hipMalloc(&block, sizeof(y)) == hipSuccess &&
                    hipMemcpy(input, x.data(), sizeof(x), hipMemcpyHostToDevice) == hipSuccess &&
                    hipMemcpy(block, y.data(), sizeof(y), hipMemcpyHostToDevice) == hipSuccess &&
                    launch(fn, input, block) == RAD_OK &&
                    hipMemcpy(got.data(), block, sizeof(got), hipMemcpyDeviceToHost) == hipSuccess &&
                    got == half;
    const bool freed_input = !input || hipFree(input) == hipSuccess;
    const bool freed_block = !block || hipFree(block) == hipSuccess;
    return ok && freed_input && freed_block;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && (argc != 3 || std::string_view(argv[2]) != "--device")) {
        std::fprintf(stderr, "usage: %s hy4loop.so [--device]\n", argv[0]);
        return 2;
    }
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    const auto row = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(lib, "rad_kernel_at"));
    const bool device = argc == 3;
    const RadKernelInfo* kernel = row ? row(device ? 0 : 1) : nullptr;
    Values input = x, output = y;
    const bool ok = kernel && (device ? device_case(kernel->launch) :
                                launch(kernel->launch, input.data(), output.data()) == RAD_OK &&
                                output == half);
    dlclose(lib);
    if (!ok) std::fprintf(stderr, "loop_lerp expected BF16 output differs or launch failed\n");
    return ok ? 0 : 1;
}
