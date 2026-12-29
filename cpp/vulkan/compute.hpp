#pragma once

#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "resample_spv.hpp"

namespace vhs {
struct SamplePlan {
    uint32_t whole, phase;
    double gain;
};
static_assert(sizeof(SamplePlan) == 16 && offsetof(SamplePlan, gain) == 8,
              "SamplePlan must match the shader's std430 layout");

struct DeviceChoice {
    vk::PhysicalDevice device;
    uint32_t family;
};

inline std::string lowercase(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline DeviceChoice choose_device(vk::Instance instance, const std::string& match) {
    DeviceChoice choice{};
    int best = -1;
    std::string names;
    for (auto gpu : instance.enumeratePhysicalDevices()) {
        const auto info = gpu.getProperties();
        std::string name = info.deviceName.data();
        names += " [" + name + "]";
        if (lowercase(name).find(lowercase(match)) == std::string::npos ||
            info.apiVersion < VK_API_VERSION_1_1 || !gpu.getFeatures().shaderFloat64)
            continue;
        // Never select a software implementation unless explicitly requested.
        if (match.empty() && info.deviceType == vk::PhysicalDeviceType::eCpu) continue;
        int score = info.vendorID == 0x1002 ? 2 : 0;
        if (info.deviceType == vk::PhysicalDeviceType::eIntegratedGpu) ++score;
        auto families = gpu.getQueueFamilyProperties();
        for (uint32_t i = 0; i < families.size(); ++i) {
            if (!(families[i].queueFlags & vk::QueueFlagBits::eCompute)) continue;
            if (score > best) {
                best = score;
                choice = {gpu, i};
            }
            break;
        }
    }
    if (best < 0)
        throw std::runtime_error("No Vulkan 1.1 compute device with shaderFloat64 matching '" +
                                 match + "'. Devices:" + names);
    return choice;
}

// Host-coherent allocations are shared directly with the APU. Keep them mapped
// across fields and avoid discrete-GPU staging transfers and per-field allocation.
class Buffer {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer buffer;
    vk::DeviceSize capacity = 0;
    void* mapping = nullptr;

public:
    bool reserve(vk::Device device, const vk::PhysicalDeviceMemoryProperties& types,
                 vk::DeviceSize bytes, bool readback) {
        if (bytes <= capacity) return false;
        auto next = device.createBufferUnique({{}, bytes, vk::BufferUsageFlagBits::eStorageBuffer});
        const auto req = device.getBufferMemoryRequirements(*next);
        constexpr auto required = vk::MemoryPropertyFlagBits::eHostVisible |
                                  vk::MemoryPropertyFlagBits::eHostCoherent;
        uint32_t type = 0;
        int best = -1;
        for (uint32_t i = 0; i < types.memoryTypeCount; ++i) {
            auto flags = types.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits & (1u << i)) || (flags & required) != required) continue;
            int score = (flags & vk::MemoryPropertyFlagBits::eDeviceLocal) ? 1 : 0;
            if (readback && (flags & vk::MemoryPropertyFlagBits::eHostCached)) score += 2;
            if (score > best) {
                best = score;
                type = i;
            }
        }
        if (best < 0) throw std::runtime_error("No host-coherent Vulkan memory type");
        auto allocation = device.allocateMemoryUnique({req.size, type});
        device.bindBufferMemory(*next, *allocation, 0);
        auto ptr = device.mapMemory(*allocation, 0, bytes);
        buffer = std::move(next);
        memory = std::move(allocation);
        mapping = ptr;
        capacity = bytes;
        return true;
    }

    void* data() const { return mapping; }
    vk::DescriptorBufferInfo descriptor() const { return {*buffer, 0, capacity}; }
};

class Compute {
    struct Params { uint32_t count, length; };
    vk::UniqueInstance instance;
    vk::PhysicalDeviceProperties properties;
    vk::PhysicalDeviceMemoryProperties memory_types;
    vk::UniqueDevice device;
    vk::Queue queue;
    vk::UniqueDescriptorSetLayout bindings;
    vk::UniquePipelineLayout layout;
    vk::UniquePipeline pipeline;
    vk::UniqueDescriptorPool descriptors;
    vk::DescriptorSet set;
    vk::UniqueCommandPool pool;
    vk::CommandBuffer command;
    vk::UniqueFence finished;
    std::array<Buffer, 4> buffers;

public:
    explicit Compute(const std::string& match) {
        vk::ApplicationInfo app("vhs-decode", 1, nullptr, 0, VK_API_VERSION_1_1);
        instance = vk::createInstanceUnique({{}, &app});
        auto [physical, family] = choose_device(*instance, match);
        properties = physical.getProperties();
        memory_types = physical.getMemoryProperties();
        const float priority = 1.f;
        vk::DeviceQueueCreateInfo q({}, family, 1, &priority);
        vk::PhysicalDeviceFeatures features;
        features.shaderFloat64 = true;
        vk::DeviceCreateInfo info;
        info.setQueueCreateInfos(q).setPEnabledFeatures(&features);
        device = physical.createDeviceUnique(info);
        queue = device->getQueue(family, 0);

        constexpr auto storage = vk::DescriptorType::eStorageBuffer;
        constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
        std::array<vk::DescriptorSetLayoutBinding, 4> entries;
        for (uint32_t i = 0; i < entries.size(); ++i)
            entries[i] = vk::DescriptorSetLayoutBinding(i, storage, 1, compute);
        bindings = device->createDescriptorSetLayoutUnique({{}, entries});
        vk::PushConstantRange constants(compute, 0, sizeof(Params));
        layout = device->createPipelineLayoutUnique({{}, *bindings, constants});
        auto shader = device->createShaderModuleUnique({{}, sizeof(vhs_sinc), vhs_sinc});
        vk::PipelineShaderStageCreateInfo stage({}, compute, *shader, "main");
        pipeline = device->createComputePipelineUnique({}, {{}, stage, *layout}).value;
        vk::DescriptorPoolSize size(storage, entries.size());
        descriptors = device->createDescriptorPoolUnique({{}, 1, size});
        set = device->allocateDescriptorSets({*descriptors, *bindings})[0];
        pool = device->createCommandPoolUnique({vk::CommandPoolCreateFlagBits::eResetCommandBuffer, family});
        command = device->allocateCommandBuffers({*pool, vk::CommandBufferLevel::ePrimary, 1})[0];
        finished = device->createFenceUnique({});
    }

    std::string name() const { return properties.deviceName.data(); }

    SamplePlan* prepare(std::size_t n, std::size_t count, const float* input, const float* lut) {
        const auto& limits = properties.limits;
        if (count > uint64_t(limits.maxComputeWorkGroupCount[0]) * 64 ||
            count > limits.maxStorageBufferRange / sizeof(SamplePlan) ||
            n > limits.maxStorageBufferRange / sizeof(float))
            throw std::invalid_argument("Field exceeds Vulkan device limits");

        const std::array<vk::DeviceSize, 4> bytes{
            n * sizeof(float), 65537 * 16 * sizeof(float), count * sizeof(SamplePlan),
            count * sizeof(float)};
        for (uint32_t i = 0; i < buffers.size(); ++i) {
            if (buffers[i].reserve(*device, memory_types, bytes[i], i == 3)) {
                auto desc = buffers[i].descriptor();
                vk::WriteDescriptorSet write(set, i, 0, 1, vk::DescriptorType::eStorageBuffer,
                                             nullptr, &desc);
                device->updateDescriptorSets(write, {});
            }
        }
        std::memcpy(buffers[0].data(), input, bytes[0]);
        if (lut) std::memcpy(buffers[1].data(), lut, bytes[1]);
        return static_cast<SamplePlan*>(buffers[2].data());
    }

    const float* run(uint32_t n, uint32_t count) {
        command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        command.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set, {});
        const Params params{count, n};
        command.pushConstants(*layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params);
        command.dispatch((count + 63) / 64, 1, 1);
        vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
        command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eHost, {}, barrier, {}, {});
        command.end();
        vk::SubmitInfo submit;
        submit.setCommandBuffers(command);
        queue.submit(submit, *finished);
        if (device->waitForFences(*finished, true, UINT64_MAX) != vk::Result::eSuccess)
            throw std::runtime_error("Vulkan field dispatch did not complete");
        device->resetFences(*finished);
        return static_cast<const float*>(buffers[3].data());
    }
};
} // namespace vhs
