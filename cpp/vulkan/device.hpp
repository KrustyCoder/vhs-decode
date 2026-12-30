#pragma once

#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace vhs {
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
        auto next = device.createBufferUnique({{}, bytes, vk::BufferUsageFlagBits::eStorageBuffer |
            vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst});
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

// A pipeline owns a command pool, queue and persistent mapped storage.
class Dispatch {
protected:
    vk::PhysicalDevice physical_device;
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
    Dispatch(const std::string& match, const uint32_t* code, std::size_t bytes) {
        vk::ApplicationInfo app("vhs-decode", 1, nullptr, 0, VK_API_VERSION_1_1);
        instance = vk::createInstanceUnique({{}, &app});
        auto [physical, family] = choose_device(*instance, match);
        physical_device = physical;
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
        vk::PushConstantRange constants(compute, 0, 16);
        layout = device->createPipelineLayoutUnique({{}, *bindings, constants});
        auto shader = device->createShaderModuleUnique({{}, bytes, code});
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

    void reserve(const std::array<vk::DeviceSize, 4>& bytes, unsigned readback) {
        for (uint32_t i = 0; i < buffers.size(); ++i) {
            if (bytes[i] > properties.limits.maxStorageBufferRange)
                throw std::invalid_argument("Storage buffer exceeds Vulkan device limit");
            if (buffers[i].reserve(*device, memory_types, bytes[i], readback & (1u << i))) {
                auto desc = buffers[i].descriptor();
                vk::WriteDescriptorSet write(set, i, 0, 1, vk::DescriptorType::eStorageBuffer,
                                             nullptr, &desc);
                device->updateDescriptorSets(write, {});
            }
        }
    }

    void begin() {
        command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    }

    template<class P>
    void dispatch(const P& params, uint32_t groups) {
        static_assert(sizeof(P) <= 16);
        if (groups > properties.limits.maxComputeWorkGroupCount[0])
            throw std::invalid_argument("Dispatch exceeds Vulkan workgroup limit");
        command.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set, {});
        command.pushConstants(*layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(P), &params);
        command.dispatch(groups, 1, 1);
    }

    void barrier() {
        auto access = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
        vk::MemoryBarrier barrier(access, access);
        command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eComputeShader, {}, barrier, {}, {});
    }

    void finish() {
        vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
        command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eHost, {}, barrier, {}, {});
        command.end();
        vk::SubmitInfo submit;
        submit.setCommandBuffers(command);
        queue.submit(submit, *finished);
        if (device->waitForFences(*finished, true, UINT64_MAX) != vk::Result::eSuccess)
            throw std::runtime_error("Vulkan compute dispatch did not complete");
        device->resetFences(*finished);
    }
};
} // namespace vhs
