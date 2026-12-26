// Headless GPU regression test for the production history compute shader.
// One workgroup, one submitted triangle, 2,048 builds without resubmission.
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(call)                                                                                                    \
    do {                                                                                                               \
        VkResult result = (call);                                                                                      \
        if (result != VK_SUCCESS) {                                                                                    \
            fprintf(stderr, "%s failed (%d)\n", #call, result);                                                        \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

enum { FRAMES = 2048, TABLE = 128, BYTES = 256 * 1024 };
typedef struct {
    VkDeviceAddress mesh, index, history;
    uint32_t first, capacity;
    float eye[4], relativeVP[16];
} Params;

int main(int argc, char **argv) {
    assert(argc == 2 || argc == 3);
    bool gloss = argc == 3 && !strcmp(argv[2], "gloss");
    bool glow = argc == 3 && !strcmp(argv[2], "emission");
    bool finish = argc == 3 && !strcmp(argv[2], "finish");
    bool hidden = argc == 3 && !strcmp(argv[2], "hidden");
    bool cdf = argc == 3 && !strncmp(argv[2], "cdf", 3);
    int entries = cdf ? atoi(argv[2]+3) : 0;
    bool collision = argc == 3 && !gloss && !glow && !finish && !hidden && !cdf;
    bool history = !collision && !gloss && !cdf;
    bool saturated = collision && !strcmp(argv[2], "saturated");
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance instance;
    CHECK(vkCreateInstance(&ii, NULL, &instance));
    VkPhysicalDevice gpu = VK_NULL_HANDLE, devices[16];
    uint32_t n = 16, family = 0;
    CHECK(vkEnumeratePhysicalDevices(instance, &n, devices));
    for (uint32_t j = 0; j < n && !gpu; j++) {
        VkPhysicalDeviceBufferDeviceAddressFeatures addr = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceFeatures2 f = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &addr};
        vkGetPhysicalDeviceFeatures2(devices[j], &f);
        if (!addr.bufferDeviceAddress)
            continue;
        VkQueueFamilyProperties props[64];
        uint32_t count = 64;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[j], &count, props);
        for (uint32_t i = 0; i < count; i++)
            if (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                family = i;
                gpu = devices[j];
                break;
            }
    }
    assert(gpu);
    float priority = .1f;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                  .queueFamilyIndex = family,
                                  .queueCount = 1,
                                  .pQueuePriorities = &priority};
    VkPhysicalDeviceBufferDeviceAddressFeatures addr = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, .bufferDeviceAddress = VK_TRUE};
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                             .pNext = &addr,
                             .queueCreateInfoCount = 1,
                             .pQueueCreateInfos = &qi};
    VkDevice dev;
    CHECK(vkCreateDevice(gpu, &di, NULL, &dev));
    VkQueue q;
    vkGetDeviceQueue(dev, family, 0, &q);
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             .size = BYTES,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    VkBuffer buffer;
    CHECK(vkCreateBuffer(dev, &bi, NULL, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    uint32_t mt = 0, flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (; mt < mem.memoryTypeCount; mt++)
        if ((req.memoryTypeBits & (1u << mt)) && (mem.memoryTypes[mt].propertyFlags & flags) == flags)
            break;
    assert(mt < mem.memoryTypeCount);
    VkMemoryAllocateFlagsInfo af = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                    .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .pNext = &af,
                               .allocationSize = req.size,
                               .memoryTypeIndex = mt};
    VkDeviceMemory memory;
    CHECK(vkAllocateMemory(dev, &ai, NULL, &memory));
    CHECK(vkBindBufferMemory(dev, buffer, memory, 0));
    void *base;
    CHECK(vkMapMemory(dev, memory, 0, BYTES, 0, &base));
    memset(base, 0, BYTES);
    VkBufferDeviceAddressInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer};
    VkDeviceAddress start = vkGetBufferDeviceAddress(dev, &info);
    Params pc = {
        .mesh = start, .index = start + 128 * 1024, .history = start + 224 * 1024, .first = 1, .capacity = FRAMES};
    for (int i = 0; i < 4; i++)
        pc.relativeVP[i * 5] = 1;
    uint32_t *mesh = base, *index = mesh + 128 * 1024 / 4;
    // No cascade submissions, even the shadow camera culled this caster.
    float pos[12] = {2, 0, 0, 0, 3, 0, 0, 0, 2, .5f, 0, 0};
    memcpy(mesh + 16, pos, sizeof pos);
    mesh[19] = 0x90102030;
    mesh[23] = 0xabcdefab;
    mesh[27] = 12345;
    index[0] = 42;
    index[1] = 1;
    index[3] = 0xff778899;
    if (glow || finish) {
        mesh[19] = 0xff102030;
        mesh[23] = mesh[27] = UINT32_MAX;
        if (glow) { index[2] = 0x80abc000; pc.eye[3]=1.f; }
        if (finish) index[3] = 0x72778899;
    }
    if (cdf) {
        index[3]=entries;
        for (int i=0;i<4096;i++) {
            float weight=i%23+1;
            memcpy(index+4*(i+2)+2,&weight,sizeof weight);
        }
    }
    FILE *f = fopen(argv[1], "rb");
    assert(f);
    fseek(f, 0, SEEK_END);
    size_t size = ftell(f);
    rewind(f);
    uint32_t *code = malloc(size);
    assert(code);
    size_t got = fread(code, 1, size, f);
    assert(got == size);
    fclose(f);
    VkShaderModuleCreateInfo si = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
    VkShaderModule shader;
    CHECK(vkCreateShaderModule(dev, &si, NULL, &shader));
    free(code);
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                     .pushConstantRangeCount = 1,
                                     .pPushConstantRanges = &range};
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(dev, &li, NULL, &layout));
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .layout = layout,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                                                .module = shader,
                                                .pName = "main"}};
    VkPipeline pipe;
    CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe));
    VkCommandPoolCreateInfo poolinfo = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                        .queueFamilyIndex = family,
                                        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(dev, &poolinfo, NULL, &pool));
    VkCommandBufferAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1};
    VkCommandBuffer cmd;
    CHECK(vkAllocateCommandBuffers(dev, &alloc, &cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    VkMemoryBarrier barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                               .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                               .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT};
    for (int test = 0; test < (history ? 4 : 1); test++) {
        if (collision) {
            // A long camera sweep can leave deleted markers in every slot.
            // Make all inserting threads compete for the same reusable hole.
            if (saturated)
                for (int k = 0; k < TABLE; k++)
                    index[k * 4] = UINT32_MAX;
            // Evict the home slot. The displaced key must still be found.
            index[0] = UINT32_MAX;
            index[1] = 0;
            index[4] = 128;
            index[5] = 2;
        }
        if (test == 1) {
            pc.relativeVP[0] = .1f;
            pc.relativeVP[14] = 2; // inside XY, clipped by the near plane
        }
        if (test == 2)
            pc.relativeVP[14] = .3f; // back in view, possibly behind an occluder
        if (test == 3) {
            index[0] = 42;
            index[1] = 1;
            pc.eye[0] = 200;
        } // leave the area
        mesh[13] = 0;
        CHECK(vkBeginCommandBuffer(cmd, &begin));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        for (int step = 0; step <= ((test || !history) ? 0 : FRAMES); step++) {
            vkCmdDispatch(cmd, 1, 1, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                 &barrier, 0, NULL, 0, NULL);
        }
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
                             NULL, 0, NULL);
        barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        CHECK(vkEndCommandBuffer(cmd));
        CHECK(vkQueueSubmit(q, 1, &submit, VK_NULL_HANDLE));
        CHECK(vkQueueWaitIdle(q));
        if (cdf) {
            unsigned count=entries>4096 ? 4096 : (unsigned)entries;
            assert(index[5]==count);
            float sum=0.f,total;
            memcpy(&total,index+6,sizeof total);
            for (unsigned i=0;i<count;i++) {
                float actual;
                sum+=i%23+1;
                memcpy(&actual,index+4*(i+2)+3,sizeof actual);
                assert(actual==sum);
            }
            assert(total==sum);
        } else if (gloss) {
            // White furnace at alpha=1, F0=1 and N.V = 1 or 1/4.
            // Integral from 0 to 1 of x/(x + N.V). Last channel is a mirror.
            float result[256][4];
            memcpy(result, base, sizeof result);
            double irradiance=0;
            for (int i=128;i<256;i++) {
                irradiance+=result[i][0]/128.;
                assert(result[i][1]<1e-5f);
                assert(result[i][2]<1e-5f && result[i][3]<1e-5f);
            }
            assert(irradiance>.999 && irradiance<1.001);
            double reference[] = {0.30685281944, 0.59764052189, 1.0, .5};
            for (int j = 0; j < 4; j++) {
                double mean = 0;
                for (int i = 0; i < 128; i++) {
                    assert(result[i][j] >= 0 && result[i][j] <= (j==3 ? 2. : 1.00001));
                    mean += result[i][j] / 128.;
                }
                assert(mean > reference[j] - .001 && mean < reference[j] + .001);
            }
        } else if (collision) {
            assert(index[0] == 256 && index[1] == 8);
            assert(index[4] == 128 && index[5] == 7);
            for (int k = 2; k < TABLE; k++)
                assert(index[4 * k] != 128 && index[4 * k] != 256);
            assert(index[4 * TABLE] == 1);
            // 32 simultaneous insertions sharing a home slot, once each.
            for (unsigned j = 1; j <= 32; j++) {
                unsigned matches = 0;
                for (int k = 0; k < TABLE; k++)
                    if (index[4 * k] == j * 128 + 64 && index[4 * k + 1] == j)
                        matches++;
                assert(matches == 1);
            }
        } else if (!test) {
            assert(mesh[13] == FRAMES && index[TABLE * 4 + 1] == FRAMES);
            if (glow) {
                assert(index[TABLE * 4 + 3] == FRAMES + 1);
                assert(mesh[19] == 0xfe102030 && mesh[23] == 0x80abc0 && mesh[27] == 511u);
                float area, power;
                memcpy(&area,index+TABLE*4+9,sizeof area);
                memcpy(&power,index+TABLE*4+10,sizeof power);
                assert(index[TABLE*4+8]==0 && area==.25f && power>0.f);
                assert(index[2] == 0x80abc010);
            }
            if (finish) {
                assert(index[TABLE * 4 + 3] == 0);
                assert(mesh[19] == 0xfe102030 && mesh[23] == 0 && mesh[27] == 0x72);
                assert(index[2] == 16);
            }
            uint32_t material = (glow || finish) ? 0xfe778899u : 0x90778899u;
            for (int i = 1; i <= FRAMES; i++)
                for (int j = 0; j < 12; j++)
                    assert(mesh[16 + i * 12 + j] == (j == 3 ? material :
                        (glow && j == 11) ? (((i+1u)<<8)|255u) : mesh[16+j]));
        } else if (test == 1 || (test == 2 && hidden)) {
            assert(mesh[13] == 1 && index[0] == 42);
            if (test == 2) assert(index[TABLE * 4 + 4] == 1);
        } else
            assert(mesh[13] == 0 && index[0] == UINT32_MAX);
    }
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, layout, NULL);
    vkDestroyShaderModule(dev, shader, NULL);
    vkUnmapMemory(dev, memory);
    vkDestroyBuffer(dev, buffer, NULL);
    vkFreeMemory(dev, memory, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
    if (glow)
        puts("GPU emission, finish and albedo preserved through offscreen retention");
    else if (hidden)
        puts("GPU retained a previously visible triangle behind foreground depth");
    else if (finish)
        puts("GPU non-emissive material kept opaque through offscreen retention");
    else if (cdf)
        printf("GPU emitter distribution verified for %d sources\n", entries);
    else if (gloss)
        puts("GPU GGX white furnace, sphere irradiance, water Fresnel, light occlusion and emitter MIS verified");
    else if (collision)
        puts("GPU displaced key, slot reuse and concurrent collisions verified");
    else
        puts("GPU history verified through 2048 missed submissions, view return and distance eviction");
    return 0;
}
