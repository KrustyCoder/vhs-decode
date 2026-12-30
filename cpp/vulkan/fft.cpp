#include "fft.hpp"

#define VKFFT_BACKEND 0
#include <vkFFT.h>
#include <stdexcept>
#include <string>

namespace vhs {
// VkFFT retains pointers to these handles for the full lifetime of the plan.
struct FFT::Plan {
    VkFFTApplication app{};
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    VkCommandPool pool;
    VkFence fence;
    VkBuffer buffer;
    uint64_t bytes;
};

static void check(VkFFTResult status) {
    if (status != VKFFT_SUCCESS)
        throw std::runtime_error(std::string("VkFFT: ") + getVkFFTErrorString(status));
}

FFT::FFT(VkPhysicalDevice physical, VkDevice device, VkQueue queue, VkCommandPool pool,
         VkFence fence, VkBuffer buffer, uint64_t bytes, unsigned length, unsigned batch)
    : plan(new Plan{{}, physical, device, queue, pool, fence, buffer, bytes}) {
    VkFFTConfiguration config{};
    config.physicalDevice = &plan->physical;
    config.device = &plan->device;
    config.queue = &plan->queue;
    config.commandPool = &plan->pool;
    config.fence = &plan->fence;
    config.buffer = &plan->buffer;
    config.bufferSize = &plan->bytes;
    config.FFTdim = 1;
    config.size[0] = length;
    config.numberBatches = batch;
    config.doublePrecision = 1;
    config.normalize = 1;
    config.specifyOffsetsAtLaunch = 1;
    check(initializeVkFFT(&plan->app, config));
}

FFT::~FFT() { deleteVkFFT(&plan->app); }

void FFT::append(VkCommandBuffer command, bool inverse, uint64_t offset) {
    VkFFTLaunchParams launch{};
    launch.commandBuffer = &command;
    launch.bufferOffset = offset;
    check(VkFFTAppend(&plan->app, inverse ? 1 : -1, &launch));
}
} // namespace vhs
