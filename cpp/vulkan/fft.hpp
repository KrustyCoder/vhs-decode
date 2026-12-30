#pragma once

#include <memory>
#include <vulkan/vulkan.h>

namespace vhs {
class FFT {
    struct Plan;
    std::unique_ptr<Plan> plan;

public:
    FFT(VkPhysicalDevice physical, VkDevice device, VkQueue queue, VkCommandPool pool,
        VkFence fence, VkBuffer buffer, uint64_t bytes, unsigned length, unsigned batch);
    ~FFT();
    void append(VkCommandBuffer command, bool inverse, uint64_t offset);
};
} // namespace vhs
