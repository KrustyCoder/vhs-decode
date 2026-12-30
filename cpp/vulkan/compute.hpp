#pragma once

#include "device.hpp"
#include "resample_spv.hpp"

namespace vhs {
struct SamplePlan {
    uint32_t whole, phase;
    double gain;
};
static_assert(sizeof(SamplePlan) == 16 && offsetof(SamplePlan, gain) == 8,
              "SamplePlan must match the shader's std430 layout");

class Compute : public Dispatch {
    struct Params { uint32_t count, length; };
public:
    explicit Compute(const std::string& match) : Dispatch(match, vhs_sinc, sizeof(vhs_sinc)) {}

    SamplePlan* prepare(std::size_t n, std::size_t count, const float* input, const float* lut) {
        const auto& limits = properties.limits;
        if (count > uint64_t(limits.maxComputeWorkGroupCount[0]) * 64 ||
            count > limits.maxStorageBufferRange / sizeof(SamplePlan) ||
            n > limits.maxStorageBufferRange / sizeof(float))
            throw std::invalid_argument("Field exceeds Vulkan device limits");

        const std::array<vk::DeviceSize, 4> bytes{
            n * sizeof(float), 65537 * 16 * sizeof(float), count * sizeof(SamplePlan),
            count * sizeof(float)};
        reserve(bytes, 1u << 3);
        std::memcpy(buffers[0].data(), input, bytes[0]);
        if (lut) std::memcpy(buffers[1].data(), lut, bytes[1]);
        return static_cast<SamplePlan*>(buffers[2].data());
    }

    const float* run(uint32_t n, uint32_t count) {
        begin();
        dispatch(Params{count, n}, (count + 63) / 64);
        finish();
        return static_cast<const float*>(buffers[3].data());
    }
};
} // namespace vhs
