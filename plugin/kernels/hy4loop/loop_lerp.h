#pragma once

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdint>

struct LoopLerpCall {
    const uint16_t* input = nullptr;
    const uint16_t* block = nullptr;
    uint16_t* output = nullptr;
    int64_t rows = 0, cols = 0;
    int64_t input_stride = 0, block_stride = 0, output_stride = 0;
    float lambda = 1;
};

int loop_lerp_args(const RadArgs* args, LoopLerpCall& call);
int loop_lerp_device(const RadArgs* args, RadStream stream);
