#include "format/encoding.h"
#include "format/radfile.h"
#include "plugin/registry.h"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

int64_t number(const char* arg) {
    int64_t value = 0;
    const char* end = arg + std::strlen(arg);
    const auto result = std::from_chars(arg, end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::runtime_error(std::string("Invalid row argument: ") + arg);
    return value;
}

void dump(rad::RadFile& file, const char* name, int64_t start, int64_t count, const char* path) {
    const auto* entry = file.find(name);
    if (!entry || entry->rank < 1)
        throw std::runtime_error(std::string("Missing tensor: ") + name);
    const int64_t cols = entry->shape[entry->rank - 1];
    int64_t rows = 1;
    for (unsigned i = 0; i + 1 < entry->rank; ++i) {
        if (rows > std::numeric_limits<int64_t>::max() / entry->shape[i])
            throw std::runtime_error("Logical row count overflow");
        rows *= entry->shape[i];
    }
    if (start < 0) start += rows;
    if (start < 0 || start >= rows || count < 1 || count > rows - start)
        throw std::runtime_error(std::string("Invalid row range for ") + name);

    const auto& enc = file.encoding(*entry);
    const void* planes[RAD_ENC_MAX_PLANES] = {};
    int64_t run = 1;
    for (int i = 0; i < enc.n_planes; ++i) {
        planes[i] = file.data(file.plane(*entry, i));
        if (std::strcmp(enc.plane[i].role, "trellis") == 0)
            run = enc.plane[i].block[0];
    }
    if (run < 1) throw std::runtime_error("Invalid trellis run size");
    const int64_t end = start + count;
    const int64_t lo = start - start % run;
    const int64_t hi = end % run ? end + std::min(run - end % run, rows - end) : end;
    if (hi - lo > std::numeric_limits<std::streamsize>::max() / static_cast<int64_t>(sizeof(float)) / cols)
        throw std::runtime_error("Decoded slice size overflow");
    rad::EncodedView view;
    rad::enc_view(enc, rows, cols, planes, &view);
    std::vector<float> values(static_cast<size_t>(hi - lo) * cols);
    std::string why;
    const int status = rad::enc_decode_rows(view, lo, hi - lo, values.data(), &why);
    if (status != RAD_OK)
        throw std::runtime_error(std::string(name) + ": decoder error " + std::to_string(status) + " " + why);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data() + (start - lo) * cols), count * cols * sizeof(float));
    out.close();
    if (!out) throw std::runtime_error(std::string("Could not write ") + path);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6 || (argc - 2) % 4) {
        std::cerr << "usage: rad-decode-dump MODEL.rad (TENSOR START COUNT OUTPUT.f32)...\n";
        return 2;
    }
    try {
        rad::Registry registry;
        registry.set_no_device_code(true);
        // Stock v2.4.1 libquant (affine trunk formats), then keptn r3.2's exl3quant (EXL3-V3).
        if (registry.load_plugin(RAD_LIBQUANT, 0) != RAD_OK ||
            registry.load_plugin(RAD_EXL3QUANT, 1) != RAD_OK)
            throw std::runtime_error("Could not register the quantizer plugins " RAD_LIBQUANT
                                     " and " RAD_EXL3QUANT);
        rad::RadFile file;
        if (file.open(argv[1]) != RAD_OK) throw std::runtime_error("Could not open RAD file");
        for (int i = 2; i < argc; i += 4)
            dump(file, argv[i], number(argv[i + 1]), number(argv[i + 2]), argv[i + 3]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
