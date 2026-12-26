// Optional hardware ray query smoke test. Run once before the game starts.
// Use the actual game's device, queue and shader compiler. No guest data.
#include "vk.h"
#include "ray_scene.h"
#include "ray_view.h"
#include <stdatomic.h>
#include "record.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    VkBuffer buffer;
    VmaAllocation allocation;
    VkDeviceAddress addr;
    void *mapped;
} RayBuffer;

typedef struct {
    RayBuffer storage, scratch;
    VkAccelerationStructureKHR handle;
} RayAccel;

#define RAY_COMMANDS(X) X(vkGetBufferDeviceAddress) X(vkCreateAccelerationStructureKHR) \
    X(vkDestroyAccelerationStructureKHR) X(vkGetAccelerationStructureDeviceAddressKHR) \
    X(vkGetAccelerationStructureBuildSizesKHR) X(vkCmdBuildAccelerationStructuresKHR)
#define DECLARE(fn) static PFN_##fn ray_##fn;
RAY_COMMANDS(DECLARE)
#undef DECLARE

static bool ray_buffer(RayBuffer *buf, VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
    VkBufferCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    VmaAllocationCreateInfo ai = {.usage = host ? VMA_MEMORY_USAGE_CPU_TO_GPU : VMA_MEMORY_USAGE_GPU_ONLY,
        .flags = host ? VMA_ALLOCATION_CREATE_MAPPED_BIT : 0};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(g_vk.vma, &ci, &ai, &buf->buffer, &buf->allocation, &info) != VK_SUCCESS) return false;
    buf->mapped = info.pMappedData;
    VkBufferDeviceAddressInfo addr = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buf->buffer};
    buf->addr = ray_vkGetBufferDeviceAddress(g_vk.dev, &addr);
    return buf->addr && (!host || buf->mapped);
}

static void ray_free(RayBuffer *b) {
    if (b->buffer) vmaDestroyBuffer(g_vk.vma, b->buffer, b->allocation);
}

static void ray_drop(RayAccel *a) {
    if (a->handle) ray_vkDestroyAccelerationStructureKHR(g_vk.dev, a->handle, NULL);
    ray_free(&a->storage);
    ray_free(&a->scratch);
}

static bool ray_build(VkCommandBuffer cmd, RayAccel *out, const VkAccelerationStructureGeometryKHR *geometry,
                      uint32_t count, VkDeviceSize alignment) {
    VkAccelerationStructureBuildGeometryInfoKHR build = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = geometry->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR ?
                VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, .geometryCount = 1, .pGeometries = geometry};
    VkAccelerationStructureBuildSizesInfoKHR size = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    ray_vkGetAccelerationStructureBuildSizesKHR(g_vk.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &build, &count, &size);
    if (!ray_buffer(&out->storage, size.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false) ||
        !ray_buffer(&out->scratch, size.buildScratchSize + alignment, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false)) return false;
    VkAccelerationStructureCreateInfoKHR ci = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = out->storage.buffer, .size = size.accelerationStructureSize, .type = build.type};
    if (ray_vkCreateAccelerationStructureKHR(g_vk.dev, &ci, NULL, &out->handle) != VK_SUCCESS) return false;
    build.dstAccelerationStructure = out->handle;
    build.scratchData.deviceAddress = (out->scratch.addr + alignment - 1) & ~(alignment - 1);
    VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = count};
    const VkAccelerationStructureBuildRangeInfoKHR *ranges[] = {&range};
    ray_vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, ranges);
    VkMemoryBarrier barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 1, &barrier, 0, NULL, 0, NULL);
    return true;
}

static bool ray_scene_build(VkCommandBuffer cmd, RayAccel *blas, RayAccel *tlas, RayBuffer *instances,
                            VkDeviceAddress vertices, uint32_t stride, uint32_t count, float offset) {
    VkPhysicalDeviceAccelerationStructurePropertiesKHR prop = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &prop};
    vkGetPhysicalDeviceProperties2(g_vk.phys, &props);
    VkDeviceSize alignment = prop.minAccelerationStructureScratchOffsetAlignment;
    VkAccelerationStructureGeometryKHR triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR, .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexData.deviceAddress = vertices,
            .vertexStride = stride, .maxVertex = count * 3 - 1, .indexType = VK_INDEX_TYPE_NONE_KHR}};
    if (!ray_build(cmd, blas, &triangles, count, alignment)) return false;
    VkAccelerationStructureDeviceAddressInfoKHR address = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = blas->handle};
    VkAccelerationStructureInstanceKHR instance = {
        .transform.matrix = {{1,0,0,0},{0,1,0,0},{0,0,1,offset}}, .mask = 255,
        .accelerationStructureReference = ray_vkGetAccelerationStructureDeviceAddressKHR(g_vk.dev, &address)};
    if (!instance.accelerationStructureReference) return false;
    memcpy(instances->mapped, &instance, sizeof instance);
    if (vmaFlushAllocation(g_vk.vma, instances->allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS) return false;
    VkAccelerationStructureGeometryKHR scene = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .data.deviceAddress = instances->addr}};
    return ray_build(cmd, tlas, &scene, 1, alignment);
}

static const char probe_shader[] =
    "#version 460\n"
    "#extension GL_EXT_ray_query : require\n"
    "layout(local_size_x=2) in;\n"
    "layout(set=0,binding=0) uniform accelerationStructureEXT scene;\n"
    "layout(set=0,binding=1,std430) buffer Results { float distanceT[2]; };\n"
    "void main(){\n"
    "  uint i=gl_LocalInvocationID.x;\n"
    "  rayQueryEXT q;\n"
    "  rayQueryInitializeEXT(q,scene,gl_RayFlagsOpaqueEXT,255,vec3(float(i)*2.0,0,0),.001,vec3(0,0,1),10.0);\n"
    "  while(rayQueryProceedEXT(q)){}\n"
    "  distanceT[i]=rayQueryGetIntersectionTypeEXT(q,true)==gl_RayQueryCommittedIntersectionTriangleEXT\n"
    "    ? rayQueryGetIntersectionTEXT(q,true) : -1.0;\n"
    "}\n";

bool vk_ray_probe(void) {
    VkDevice dev = g_vk.dev;
    bool ok = false;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    RayBuffer vertices = {0}, instances = {0}, result = {0};
    RayAccel blas = {0}, tlas = {0};
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
#define LOAD(fn) ray_##fn = (PFN_##fn)vkGetDeviceProcAddr(dev, #fn); if (!ray_##fn) goto done;
    RAY_COMMANDS(LOAD)
#undef LOAD
#define TRY(call) do { VkResult r = (call); if (r != VK_SUCCESS) { LOG("[ray] %s failed (%d)\n", #call, r); goto done; } } while (0)
    VkCommandBufferAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_vk.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    TRY(vkAllocateCommandBuffers(dev, &alloc, &cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    TRY(vkBeginCommandBuffer(cmd, &begin));
    const float tri[] = {-1,-1,0, 1,-1,0, 0,1,0};
    VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    if (!ray_buffer(&vertices, sizeof tri, input, true) ||
        !ray_buffer(&instances, sizeof(VkAccelerationStructureInstanceKHR), input, true) ||
        !ray_buffer(&result, 2 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) goto done;
    // Reject stale readback memory if no invocation wrote the expected pair.
    memset(result.mapped, 0, 2 * sizeof(float));
    TRY(vmaFlushAllocation(g_vk.vma, result.allocation, 0, VK_WHOLE_SIZE));
    memcpy(vertices.mapped, tri, sizeof tri);
    TRY(vmaFlushAllocation(g_vk.vma, vertices.allocation, 0, VK_WHOLE_SIZE));
    if (!ray_scene_build(cmd, &blas, &tlas, &instances, vertices.addr, 12, 1, 2.0f)) goto done;
    VkDescriptorType as = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, ssbo = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    VkDescriptorSetLayoutBinding bindings[] = {{0, as, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
                                                {1, ssbo, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2, .pBindings = bindings};
    TRY(vkCreateDescriptorSetLayout(dev, &li, NULL, &layout));
    VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &layout};
    TRY(vkCreatePipelineLayout(dev, &pi, NULL, &pl));
    shader = vk_compile_glsl(probe_shader, STAGE_COMPUTE, "ray probe");
    if (!shader) goto done;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = shader, .pName = "main"}};
    TRY(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipeline));
    VkDescriptorPoolSize sizes[] = {{as, 1}, {ssbo, 1}};
    VkDescriptorPoolCreateInfo poolinfo = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = sizes};
    TRY(vkCreateDescriptorPool(dev, &poolinfo, NULL, &pool));
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo di = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout};
    TRY(vkAllocateDescriptorSets(dev, &di, &ds));
    VkWriteDescriptorSetAccelerationStructureKHR acc = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1, .pAccelerationStructures = &tlas.handle};
    VkDescriptorBufferInfo bi = {result.buffer, 0, 2 * sizeof(float)};
    VkWriteDescriptorSet writes[] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .pNext = &acc, .descriptorType = as, .descriptorCount = 1},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 1, .descriptorType = ssbo,
         .descriptorCount = 1, .pBufferInfo = &bi}};
    vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdDispatch(cmd, 1, 1, 1);
    VkMemoryBarrier read = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                            .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &read, 0, NULL, 0, NULL);
    TRY(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    TRY(vkQueueSubmit(g_vk.queue, 1, &submit, VK_NULL_HANDLE));
    TRY(vkQueueWaitIdle(g_vk.queue));
    TRY(vmaInvalidateAllocation(g_vk.vma, result.allocation, 0, VK_WHOLE_SIZE));
    float *out = result.mapped;
    ok = out[0] > 1.999f && out[0] < 2.001f && out[1] == -1;
    LOG("[ray] probe hit=%.4f miss=%.4f %s\n", out[0], out[1], ok ? "PASS" : "FAIL");
done:
    if (cmd) vkFreeCommandBuffers(dev, g_vk.pool, 1, &cmd);
    if (pool) vkDestroyDescriptorPool(dev, pool, NULL);
    if (pipeline) vkDestroyPipeline(dev, pipeline, NULL);
    if (shader) vkDestroyShaderModule(dev, shader, NULL);
    if (pl) vkDestroyPipelineLayout(dev, pl, NULL);
    if (layout) vkDestroyDescriptorSetLayout(dev, layout, NULL);
    ray_drop(&tlas);
    ray_drop(&blas);
    ray_free(&result);
    ray_free(&instances);
    ray_free(&vertices);
    if (!ok) LOG("[ray] probe failed, keeping raster lighting\n");
    return ok;
#undef TRY
}

// Single diagnostic frame. Keep the descriptor valid for the lifetime of the
// renderer, including when a previously seen program is replayed.
uint64_t vk_ray_capture_frame;
static RayBuffer capture;
static uint64_t captured_seq;
static bool refresh;
bool vk_ray_sun, vk_ray_ao, vk_ray_world;
uint64_t vk_world_from, vk_world_pair = UINT64_MAX;
static bool initialized;
static bool world_init(void);
static uint64_t world_build(const float *camera,VkImageView depth);
static void world_present(uint64_t frame);
static void world_reset(void);
static _Atomic uint64_t target;
static RayView current, last_attempt;
static uint64_t retry_after;

bool vk_ray_capture_due(uint64_t frame) {
    if (vk_ray_world) return initialized;
    return frame && frame == atomic_load_explicit(&target, memory_order_relaxed);
}
enum { WORLD_MAX = 2500000, WATER_MAX = 65536, WORLD_HEADER = 64, CAPACITY = 524288, HEADER_BYTES = 16, TRI_BYTES = 48 };

void vk_ray_capture_init(void) {
    const char *opt = ENV("LARECOMP_RAY_CAPTURE_FRAME");
    const char *ao = ENV("LARECOMP_RAY_AO"), *follow = ENV("LARECOMP_RAY_REFRESH");
    vk_ray_ao = ao && atoi(ao);
    vk_ray_sun = ENV("LARECOMP_RAY_SUN") && atoi(ENV("LARECOMP_RAY_SUN"));
    if (ENV("LARECOMP_RAY_WORLD") && atoi(ENV("LARECOMP_RAY_WORLD")) && g_vk.gs) {
        if (world_init()) {
            if (ENV("LARECOMP_WORLD_PAIR")) vk_world_pair = strtoull(ENV("LARECOMP_WORLD_PAIR"),NULL,10);
            vk_world_from = ENV("LARECOMP_SUN_FROM") ? strtoull(ENV("LARECOMP_SUN_FROM"), NULL, 10) : 0;
            vk_ray_world = vk_ray_sun = true;
            vk_ray_ao = false;
            vk_ray_capture_frame = 1;
            return;
        }
        LOG("[world] initialization failed, using regular renderer\n");
    }
    refresh = vk_ray_sun || (vk_ray_ao && follow && atoi(follow));
    long long frame = opt && *opt ? strtoll(opt, NULL, 10) : 0;
    if (frame <= 0 && !refresh) return;
    if (frame <= 0) frame = 1;
    VkPhysicalDeviceFeatures f;
    vkGetPhysicalDeviceFeatures(g_vk.phys, &f);
    if (!f.vertexPipelineStoresAndAtomics) return;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    if (!ray_buffer(&capture, HEADER_BYTES + CAPACITY * TRI_BYTES, usage, true)) goto fail;
    uint32_t header[4] = {0, CAPACITY, 0, 0};
    memcpy(capture.mapped, header, sizeof header);
    if (vmaFlushAllocation(g_vk.vma, capture.allocation, 0, HEADER_BYTES) != VK_SUCCESS) goto fail;
    vk_ray_capture_frame = (uint64_t)frame;
    target = vk_ray_capture_frame;
    LOG("[ray] geometry capture scheduled at frame %lld\n", frame);
    return;
fail:
    ray_free(&capture);
    capture = (RayBuffer){0};
    LOG("[ray] could not allocate triangle capture\n");
}

VkDescriptorBufferInfo vk_ray_capture_info(void) {
    return (VkDescriptorBufferInfo){capture.buffer, 0, vk_ray_world ? WORLD_HEADER + (WORLD_MAX + WATER_MAX) * TRI_BYTES : HEADER_BYTES + CAPACITY * TRI_BYTES};
}

typedef struct {
    RayAccel blas, tlas;
    VkDeviceAddress address;
    RayView view;
} World;

typedef struct {
    World world;
    RayBuffer instance;
    VkCommandPool pool;
    uint64_t seq;
} WorldBuild;

static World active, retiring;
static WorldBuild building;
static uint64_t retire_seq;

uint64_t vk_ray_scene_address(const float *camera,VkImageView depth) {
    if (!vk_ray_capture_frame || !(vk_ray_ao || vk_ray_sun)) return 0;
    if (vk_ray_world) return world_build(camera,depth);
    if (!ray_view_update(&current, vk_frame_counter() + 1, camera)) return 0;
    if (active.view.frame && ray_distance2(&active.view, &current) > 24 * 24) return 0;
    return active.address;
}

static void drop_world(World *w) {
    ray_drop(&w->tlas);
    ray_drop(&w->blas);
    *w = (World){0};
}

static void release_build(void) {
    if (building.pool) vkDestroyCommandPool(g_vk.dev, building.pool, NULL);
    ray_free(&building.instance);
    drop_world(&building.world);
    building = (WorldBuild){0};
}

static bool clear_count(void) {
    memset(capture.mapped, 0, sizeof(uint32_t));
    return vmaFlushAllocation(g_vk.vma, capture.allocation, 0, HEADER_BYTES) == VK_SUCCESS;
}

// backend_reset already drained both the recorder and the GPU.
void vk_ray_scene_reset(void) {
    if (vk_ray_world) { world_reset(); return; }
    drop_world(&active);
    drop_world(&retiring);
    release_build();
    retire_seq = captured_seq = retry_after = 0;
    current = last_attempt = (RayView){0};
    target = capture.mapped && clear_count() ? vk_ray_capture_frame : 0;
}

// Record into a private secondary and hand it to the normal submit path.
// The recorder copies the command buffer handle. Keep the pool, instance
// and scratch buffers alive until this submission's timeline value passes.
static bool ray_build_world(uint32_t count) {
    VkDevice dev = g_vk.dev;
    World *w = &building.world;
    w->view = last_attempt;
    VkCommandPoolCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = g_vk.qfam, .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT};
    if (vkCreateCommandPool(dev, &ci, NULL, &building.pool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = building.pool, .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
    VkCommandBuffer cmd;
    if (vkAllocateCommandBuffers(dev, &ai, &cmd) != VK_SUCCESS) goto fail;
    VkCommandBufferInheritanceInfo inherit = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, .pInheritanceInfo = &inherit};
    if (vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) goto fail;
    VkMemoryBarrier barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &barrier, 0, NULL, 0, NULL);
    if (!ray_buffer(&building.instance, sizeof(VkAccelerationStructureInstanceKHR),
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true)) goto fail;
    if (!ray_scene_build(cmd, &w->blas, &w->tlas, &building.instance, capture.addr + HEADER_BYTES,
                         16, count, 0.0f)) goto fail;
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) goto fail;
    VkAccelerationStructureDeviceAddressInfoKHR address = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = w->tlas.handle};
    w->address = ray_vkGetAccelerationStructureDeviceAddressKHR(dev, &address);
    if (!w->address) goto fail;
    rec_CmdExecuteCommands(vk_cmd(), 1, &cmd);
    building.seq = vk_pending_seq();
    return true;
fail:
    release_build();
    return false;
}

static void publish_world(void) {
    retiring = active;
    // The old structure may still be read by lighting earlier in this frame.
    if (retiring.address) retire_seq = vk_pending_seq();
    active = building.world;
    building.world = (World){0};
    release_build();
    ray_free(&active.blas.scratch);
    ray_free(&active.tlas.scratch);
    active.blas.scratch = active.tlas.scratch = (RayBuffer){0};
    LOG("[ray] scene ready from frame %llu\n", (unsigned long long)active.view.frame);
}

void vk_ray_capture_present(uint64_t frame) {
    if (vk_ray_world) { world_present(frame); return; }
    uint64_t done = (retire_seq || building.seq || captured_seq) ? vk_completed_seq() : 0;
    if (retire_seq) {
        if (done < retire_seq) return;
        drop_world(&retiring);
        retire_seq = 0;
    }
    if (building.seq) {
        if (done >= building.seq) publish_world();
        return;
    }
    if (!captured_seq) {
        uint64_t due = target;
        if (!due) {
            if (refresh && frame >= retry_after && current.frame == frame + 1 &&
                ray_needs_refresh(&last_attempt, &current) && clear_count()) {
                target = frame + 2;
            }
            return;
        }
        if (frame + 1 < due) return;
        target = 0;
        last_attempt = current;
        retry_after = frame + 24;
        VkMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &b};
        rec_CmdPipelineBarrier2(vk_cmd(), &di);
        captured_seq = vk_pending_seq();
        return;
    }
    if (done < captured_seq) return;
    captured_seq = 0;
    // Automatic refresh only needs the counter. Reading megabytes of
    // write-combined vertex memory back on every turn can block the CPU.
    VkDeviceSize read_size = refresh ? HEADER_BYTES : VK_WHOLE_SIZE;
    if (vmaInvalidateAllocation(g_vk.vma, capture.allocation, 0, read_size) != VK_SUCCESS) return;
    uint32_t count = *(uint32_t *)capture.mapped;
    uint32_t kept = count < CAPACITY ? count : CAPACITY;
    if (!kept) {
        last_attempt = (RayView){0};
        LOG("[ray] no captured triangles\n");
        return;
    }
    if (refresh) {
        LOG("[ray] captured %u/%u triangles\n", kept, count);
    } else {
        float *pos = (float *)capture.mapped + 4;
        float low[3] = {1e5f,1e5f,1e5f}, high[3] = {-1e5f,-1e5f,-1e5f};
        for (uint32_t i = 0; i < kept * 3; i++)
            for (int j = 0; j < 3; j++) {
                float x = pos[i * 4 + j];
                if (x < low[j]) low[j] = x;
                if (x > high[j]) high[j] = x;
            }
        LOG("[ray] captured %u/%u triangles bounds (%.3f %.3f %.3f) to (%.3f %.3f %.3f)\n",
            kept, count, low[0], low[1], low[2], high[0], high[1], high[2]);
    }
    if ((vk_ray_ao || vk_ray_sun) && !ray_build_world(kept)) LOG("[ray] scene build failed\n");
}

// World mode uses a single ordered GPU queue. A reset fills unused entries
// with NaN (inactive primitives per Vulkan). No CPU readback on the build
// path and no additional frame of latency for animated vertices.
static struct {
    VkCommandPool pool;
    VkCommandBuffer clear, build, initialize;
    World scene;
    RayBuffer instance, stats, index, history;
    VkPipelineLayout layout;
    VkPipeline resolve,hidden,color,distribution;
    VkPipelineLayout color_layout;
    VkDescriptorSetLayout colors;
    bool retain;
    float eye[4],inverse[16];
    uint64_t seq, sampled;
    bool built;
} live;

static void world_reset(void) {
    initialized = live.built = false;
    live.seq = 0;
    memset(live.eye,0,sizeof live.eye);
}

static void world_sync(VkCommandBuffer cmd) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &b, 0, NULL, 0, NULL);
}

enum { HISTORY_SLOTS = 1u<<22, HISTORY_MAX = 3000000 };
static const char history_source[] =
    "#version 460\n"
    "#extension GL_EXT_buffer_reference2 : require\n"
    "#extension GL_EXT_buffer_reference_uvec2 : require\n"
    "layout(local_size_x=128) in;\n"
    "layout(buffer_reference,std430,buffer_reference_align=16) buffer Data {uvec4 v[];};\n"
    "layout(buffer_reference,std430,buffer_reference_align=16) buffer Mesh {\n"
    "    uint count,cap,stats[14];uvec4 v[];\n"
    "};\n"
    "layout(push_constant) uniform Params {\n"
    "    uvec2 mesh,indexTable,history;\n"
    "    uint first,capacity;\n"
    "    vec4 eye;mat4 relativeVP;\n"
    "} pc;\n"
    "#ifdef WORLD_OCCLUDED\n"
    "layout(binding=0) uniform sampler2D cameraDepth;\n"
    "bool hiddenPoint(vec4 h){\n"
    "    vec2 uv=h.xy/h.w*vec2(.5,-.5)+.5;\n"
    "    vec4 depth=textureGather(cameraDepth,uv);\n"
    "    float farthest=min(min(depth.x,depth.y),min(depth.z,depth.w));\n"
    "    // Reverse Z. Reject sky, silhouette gaps and nearly coincident LODs.\n"
    "    return farthest>0. && farthest*(h.w-.08)>h.z*1.004;\n"
    "}\n"
    "#endif\n"
    "void main(){\n"
    "    uint slot=gl_GlobalInvocationID.x;\n"
    "    Data table=Data(pc.indexTable);\n"
    "    uvec4 entry=table.v[slot];\n"
    "    if(entry.x==0u||entry.x==0xffffffffu)return;\n"
    "    Mesh mesh=Mesh(pc.mesh);\n"
    "    Data cache=Data(pc.history);\n"
    "    bool fresh=entry.y!=0u;\n"
    "    uint from=fresh?3u*(entry.y-1u):3u*slot;\n"
    "    vec3 anchor=uintBitsToFloat(fresh?mesh.v[from].xyz:cache.v[from].xyz);\n"
    "    // Retain offscreen scenery while the camera remains in the neighborhood.\n"
    "    if(distance(anchor,pc.eye.xyz)>72.){\n"
    "        table.v[slot]=uvec4(0xffffffffu,0,0,0);\n"
    "        return;\n"
    "    }\n"
    "    // Low byte: age. Upper 24 bits: depth-validated static emission.\n"
    "    uint age=entry.z&255u, glow=entry.z&0xffffff00u;\n"
    "    uint target=from;\n"
    "    if(fresh){\n"
    "        for(uint i=0;i<3;i++)cache.v[3u*slot+i]=mesh.v[from+i];\n"
    "        table.v[slot]=uvec4(entry.x,0,glow,entry.w);\n"
    "    }else{\n"
    "        table.v[slot].z=glow|min(age+1u,16u);\n"
    "        mat4 vp=pc.relativeVP;\n"
    "        bool inside=true;\n"
    "        for(uint i=0;i<3;i++){\n"
    "            vec4 h=vp*vec4(uintBitsToFloat(cache.v[from+i].xyz)-pc.eye.xyz,1.);\n"
    "            inside=inside&&h.z>=0.&&h.z<=h.w&&all(lessThan(abs(h.xy),vec2(.995*h.w)));\n"
    "        }\n"
    "#ifdef WORLD_OCCLUDED\n"
    "        if(inside){\n"
    "            vec4 center=vec4(0);\n"
    "            bool behind=true;\n"
    "            for(uint i=0;i<3;i++){\n"
    "                vec4 h=vp*vec4(uintBitsToFloat(cache.v[from+i].xyz)-pc.eye.xyz,1.);\n"
    "                center+=h;\n"
    "                behind=behind&&hiddenPoint(h);\n"
    "            }\n"
    "            if(behind&&hiddenPoint(center/3.)){\n"
    "                inside=false;\n"
    "                atomicAdd(table.v[gl_NumWorkGroups.x*128u+1u].x,1u);\n"
    "            }\n"
    "        }\n"
    "#endif\n"
    "        if(inside){\n"
    "            if(age>15u)table.v[slot]=uvec4(0xffffffffu,0,0,0);\n"
    "            return;\n"
    "        }\n"
    "        uint dst=atomicAdd(mesh.stats[11],1u);\n"
    "        if(dst>=pc.capacity)return;\n"
    "        if(entry.w!=0u){\n"
    "            cache.v[from].w=(cache.v[from].w&0xff000000u)|(entry.w&0xffffffu);\n"
    "            atomicAdd(table.v[gl_NumWorkGroups.x*128u].y,1u);\n"
    "        }\n"
    "        target=3u*(pc.first+dst);\n"
    "        for(uint i=0;i<3;i++)mesh.v[target+i]=cache.v[from+i];\n"
    "    }\n"
    "    // Only opaque triangles have a spare mask. The cache always keeps\n"
    "    // the original so emission can disappear when a lamp switches off.\n"
    "    uint finish=entry.w>>24;\n"
    "    if((glow!=0u || finish>1u) && (mesh.v[target].w>>24)==255u &&\n"
    "       mesh.v[target+1].w==~0u && mesh.v[target+2].w==~0u){\n"
    "        mesh.v[target].w=(mesh.v[target].w&0xffffffu)|0xfe000000u;\n"
    "        mesh.v[target+1].w=glow>>8;\n"
    "        mesh.v[target+2].w=finish;\n"
    "        if(glow!=0u){\n"
    "            uint base=gl_NumWorkGroups.x*128u;\n"
    "            uint id=atomicAdd(table.v[base].w,1u);\n"
    "            if(pc.eye.w>0.&&id<4096u){\n"
    "                vec3 a=uintBitsToFloat(mesh.v[target].xyz);\n"
    "                vec3 b=uintBitsToFloat(mesh.v[target+1].xyz)-a;\n"
    "                vec3 c=uintBitsToFloat(mesh.v[target+2].xyz)-a;\n"
    "                float area=.5*length(cross(b,c));\n"
    "                uint g=glow>>8;\n"
    "                vec3 rgb=vec3(g&63u,(g>>6)&63u,(g>>12)&63u)*(exp2(float(g>>18)-32.)/63.);\n"
    "                float power=area*dot(rgb,vec3(.2126,.7152,.0722));\n"
    "                table.v[base+2u+id]=uvec4(target,floatBitsToUint(area),floatBitsToUint(power),0u);\n"
    "                mesh.v[target+2].w=finish|((id+1u)<<8);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char color_source[] =
    "#version 460\n"
    "#extension GL_EXT_buffer_reference2 : require\n"
    "#extension GL_EXT_buffer_reference_uvec2 : require\n"
    "layout(local_size_x=128) in;\n"
    "layout(buffer_reference,std430,buffer_reference_align=16) buffer Data {uvec4 v[];};\n"
    "layout(push_constant) uniform Params {uvec2 indexTable,history; mat4 invVP; uint flags;} pc;\n"
    "layout(binding=0) uniform sampler2D dep;\n"
    "layout(binding=1) uniform sampler2D albedo;\n"
    "layout(binding=2) uniform sampler2D radiance;\n"
    "layout(binding=3) uniform sampler2D normals;\n"
    "uint packEmission(vec3 v){\n"
    "    float peak=max(v.x,max(v.y,v.z));\n"
    "    if(!(peak>1e-5 && peak<65504.))return 0u;\n"
    "    float e=ceil(log2(peak));\n"
    "    uvec3 rgb=uvec3(round(clamp(v*exp2(-e),0.,1.)*63.));\n"
    "    return (uint(e+32.)<<26)|(rgb.b<<20)|(rgb.g<<14)|(rgb.r<<8);\n"
    "}\n"
    "void main(){\n"
    "    uint slot=gl_GlobalInvocationID.x;\n"
    "    Data table=Data(pc.indexTable);\n"
    "    uvec4 entry=table.v[slot];\n"
    "    if(entry.x==0u||entry.x==0xffffffffu||(entry.z&255u)!=0u)return;\n"
    "    Data cache=Data(pc.history);\n"
    "    vec3 center=vec3(0);\n"
    "    for(uint i=0;i<3;i++)center+=uintBitsToFloat(cache.v[3u*slot+i].xyz)/3.;\n"
    "    vec4 clip=inverse(pc.invVP)*vec4(center,1.);\n"
    "    if(clip.w<=0.||any(greaterThanEqual(abs(clip.xy),vec2(clip.w))))return;\n"
    "    vec2 uv=clip.xy/clip.w*vec2(.5,-.5)+.5;\n"
    "    ivec2 pixel=clamp(ivec2(uv*vec2(textureSize(dep,0))),ivec2(0),textureSize(dep,0)-1);\n"
    "    float z=texelFetch(dep,pixel,0).r;\n"
    "    vec4 h=pc.invVP*vec4(clip.xy/clip.w,z,1.);\n"
    "    if(z<=0.||abs(h.w)<1e-6||distance(h.xyz/h.w,center)>.012+.001*clip.w)return;\n"
    "    vec4 base=texelFetch(albedo,pixel,0);\n"
    "    uint finish=1u; // 0 empty, 1 color only. Roughness 2..15, metal and specular 0..3.\n"
    "    if((pc.flags&2u)!=0u){\n"
    "        vec4 mat=texelFetch(radiance,pixel,0);\n"
    "        float metal=(pc.flags&4u)!=0u?mat.a:mat.g;\n"
    "        float spec=texelFetch(normals,pixel,0).a;\n"
    "        uvec3 code=uvec3(round(clamp(vec3(base.a,metal,spec),0.,1.)*vec3(13.,3.,3.)));\n"
    "        finish=(2u+code.x)|(code.y<<4)|(code.z<<6);\n"
    "    }\n"
    "    table.v[slot].w=packUnorm4x8(vec4(base.rgb,0.))|(finish<<24);\n"
    "    uint glow=0u;\n"
    "    if((pc.flags&1u)!=0u){\n"
    "        glow=packEmission(texelFetch(radiance,pixel,0).rgb);\n"
    "        if(glow!=0u){\n"
    "            // Do not turn an entire facade into a source from one bright pixel.\n"
    "            for(uint j=0u;j<3u;j++){\n"
    "                vec3 delta=uintBitsToFloat(cache.v[3u*slot+j].xyz)-center;\n"
    "                if(dot(delta,delta)>4.)glow=0u;\n"
    "            }\n"
    "        }\n"
    "        if(glow!=0u)atomicAdd(table.v[gl_NumWorkGroups.x*128u].z,1u);\n"
    "    }\n"
    "    table.v[slot].z=glow;\n"
    "    atomicAdd(table.v[gl_NumWorkGroups.x*128u].x,1u);\n"
    "}\n";

static bool color_init(VkDevice dev) {
    VkDescriptorSetLayoutBinding bindings[4];
    for (int i=0;i<4;i++) bindings[i]=(VkDescriptorSetLayoutBinding){
        i,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_COMPUTE_BIT,NULL};
    VkDescriptorSetLayoutCreateInfo di={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=4,.pBindings=bindings};
    if (vkCreateDescriptorSetLayout(dev,&di,NULL,&live.colors)!=VK_SUCCESS) return false;
    VkPushConstantRange range={VK_SHADER_STAGE_COMPUTE_BIT,0,88};
    VkPipelineLayoutCreateInfo li={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&live.colors,.pushConstantRangeCount=1,.pPushConstantRanges=&range};
    if (vkCreatePipelineLayout(dev,&li,NULL,&live.color_layout)!=VK_SUCCESS) return false;
    VkShaderModule shader=vk_compile_glsl(color_source,STAGE_COMPUTE,"world albedo");
    if (!shader) return false;
    VkComputePipelineCreateInfo ci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.layout=live.color_layout,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,
                .module=shader,.pName="main"}};
    VkResult r=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,NULL,&live.color);
    vkDestroyShaderModule(dev,shader,NULL);
    return r==VK_SUCCESS;
}

// Read only the G-buffer, before post processing. Store the validated
// intrinsic color for a future frame, never illuminated screen color.
void vk_ray_remember_color(VkImageView dep,VkImageView albedo,VkImageView surface,VkImageView normals,unsigned flags,const float *inverse) {
    if (!live.built || !live.retain || !dep || !albedo) return;
    VkCommandBuffer cmd=vk_cmd();
    vk_full_barrier(cmd);
    VkDescriptorSet ds=vk_alloc_set(live.colors);
    VkWriteDescriptorSet writes[4];
    VkDescriptorImageInfo views[4];
    VkImageView sources[]={dep,albedo,surface,normals};
    for (int i=0;i<4;i++) {
        views[i]=(VkDescriptorImageInfo){vk_default_sampler(false),sources[i],VK_IMAGE_LAYOUT_GENERAL};
        writes[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds,.dstBinding=i,
            .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,.pImageInfo=&views[i]};
    }
    rec_UpdateDescriptorSets(4,writes);
    struct { VkDeviceAddress index,history;float inv[16];uint32_t flags,pad; }
        pc={live.index.addr,live.history.addr,{0},flags,0};
    memcpy(pc.inv,inverse,sizeof pc.inv);
    rec_CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,live.color);
    rec_CmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,live.color_layout,0,1,&ds,0,NULL);
    rec_CmdPushConstants(cmd,live.color_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof pc,&pc);
    rec_CmdDispatch(cmd,HISTORY_SLOTS/128,1,1);
}

// One workgroup constructs a discrete distribution over the active
// emissive triangles. Keep its header adjacent to the history counters.
static const char distribution_source[] =
            "#version 460\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            "layout(local_size_x=128) in;\n"
            "layout(buffer_reference,std430,buffer_reference_align=16) buffer Data {uvec4 v[];};\n"
            "layout(push_constant) uniform Params {uvec2 mesh,indexTable;} pc;\n"
            "shared float laneSum[128];\n"
            "void main(){\n"
            "    Data lights=Data(pc.indexTable);\n"
            "    uint lane=gl_LocalInvocationID.x;\n"
            "    uint count=min(lights.v[0].w,4096u);\n"
            "    uint span=(count+127u)/128u;\n"
            "    uint first=lane*span,last=min(count,first+span);\n"
            "    float sum=0.;\n"
            "    for(uint i=first;i<last;i++)sum+=uintBitsToFloat(lights.v[i+2u].z);\n"
            "    laneSum[lane]=sum;\n"
            "    barrier();\n"
            "    for(uint stride=1u;stride<128u;stride*=2u){\n"
            "        float add=lane>=stride?laneSum[lane-stride]:0.;\n"
            "        barrier();\n"
            "        laneSum[lane]+=add;\n"
            "        barrier();\n"
            "    }\n"
            "    float prefix=lane==0u?0.:laneSum[lane-1u];\n"
            "    for(uint i=first;i<last;i++){\n"
            "        prefix+=uintBitsToFloat(lights.v[i+2u].z);\n"
            "        lights.v[i+2u].w=floatBitsToUint(min(prefix,laneSum[lane]));\n"
            "    }\n"
            "    if(lane==0u){\n"
            "        lights.v[1].y=count;\n"
            "        lights.v[1].z=floatBitsToUint(laneSum[127]);\n"
            "    }\n"
            "}\n";

static bool history_init(VkDevice dev) {
    if (!color_init(dev)) return false;
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 112};
    VkPipelineLayoutCreateInfo li = {.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&live.colors,.pushConstantRangeCount=1, .pPushConstantRanges=&range};
    if (vkCreatePipelineLayout(dev,&li,NULL,&live.layout)!=VK_SUCCESS) return false;
    VkShaderModule shader = vk_compile_glsl(history_source, STAGE_COMPUTE, "world history");
    if (!shader) return false;
    VkComputePipelineCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout=live.layout,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage=VK_SHADER_STAGE_COMPUTE_BIT,
                .module=shader, .pName="main"}};
    VkResult r = vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,NULL,&live.resolve);
    vkDestroyShaderModule(dev,shader,NULL);
    if (r!=VK_SUCCESS) return false;
    if (!ENV("LARECOMP_WORLD_OCCLUDED") || atoi(ENV("LARECOMP_WORLD_OCCLUDED"))) {
        char source[sizeof(history_source)+64];
        snprintf(source,sizeof source,"#version 460\n#define WORLD_OCCLUDED\n%s",strchr(history_source,'\n')+1);
        ci.stage.module=vk_compile_glsl(source,STAGE_COMPUTE,"world occluded history");
        if (!ci.stage.module) return false;
        r=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,NULL,&live.hidden);
        vkDestroyShaderModule(dev,ci.stage.module,NULL);
    }
    if (r!=VK_SUCCESS) return false;
    // Prefer measured surface emission to authored fill volumes in isolated mode.
    const char *mesh_option=ENV("LARECOMP_WORLD_MESH_LIGHTS");
    if (mesh_option ? atoi(mesh_option) : (ENV("LARECOMP_WORLD_RELIGHT") && atoi(ENV("LARECOMP_WORLD_RELIGHT")))) {
        ci.stage.module=vk_compile_glsl(distribution_source,STAGE_COMPUTE,"mesh lights");
        if (!ci.stage.module) return false;
        r=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,NULL,&live.distribution);
        vkDestroyShaderModule(dev,ci.stage.module,NULL);
    }
    return r==VK_SUCCESS &&
        ray_buffer(&live.index, HISTORY_SLOTS*16+32+4096*16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false) &&
        ray_buffer(&live.history, HISTORY_SLOTS*TRI_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
}

static void history_resolve(VkCommandBuffer cmd,VkImageView depth) {
    struct {
        VkDeviceAddress mesh,index,history;
        uint32_t first,capacity;
        float eye[4],relativeVP[16];
    } pc = {capture.addr,live.index.addr,live.history.addr,WORLD_MAX+WATER_MAX,HISTORY_MAX,{0},{0}};
    memcpy(pc.eye, live.eye, sizeof pc.eye);
    pc.eye[3]=live.distribution ? 1.f : 0.f;
    // A single well-conditioned projection for all stale casters. On a
    // singular view, keep nearby geometry rather than evicting it.
    float to_world[16]={1,0,0,0, 0,1,0,0, 0,0,1,0, pc.eye[0],pc.eye[1],pc.eye[2],1};
    if (!ray_clip_transform(pc.relativeVP,live.inverse,to_world))
        memset(pc.relativeVP,0,sizeof pc.relativeVP);
    vk_full_barrier(cmd);
    bool hidden=depth && live.hidden;
    rec_CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,hidden ? live.hidden : live.resolve);
    if (hidden) {
        VkDescriptorSet ds=vk_alloc_set(live.colors);
        VkDescriptorImageInfo image={vk_default_sampler(false),depth,VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds,.dstBinding=0,
            .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,.pImageInfo=&image};
        rec_UpdateDescriptorSets(1,&write);
        rec_CmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,live.layout,0,1,&ds,0,NULL);
    }
    rec_CmdPushConstants(cmd,live.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof pc,&pc);
    rec_CmdDispatch(cmd,HISTORY_SLOTS/128,1,1);
    if (live.distribution) {
        vk_full_barrier(cmd);
        pc.index=vk_ray_mesh_lights();
        rec_CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,live.distribution);
        rec_CmdPushConstants(cmd,live.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,16,&pc);
        rec_CmdDispatch(cmd,1,1,1);
    }
}

static bool world_init(void) {
    VkDevice dev = g_vk.dev;
    VkCommandPoolCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = g_vk.qfam};
    if (vkCreateCommandPool(dev, &ci, NULL, &live.pool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = live.pool, .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
    VkCommandBufferInheritanceInfo inherit = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, .pInheritanceInfo = &inherit};
    VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    live.retain = !ENV("LARECOMP_WORLD_HISTORY") || atoi(ENV("LARECOMP_WORLD_HISTORY"));
    if (live.retain && !history_init(dev)) goto fail;
    uint32_t slots = live.retain ? WORLD_MAX + WATER_MAX + HISTORY_MAX : WORLD_MAX;
    if (!ray_buffer(&capture, WORLD_HEADER + (slots + WATER_MAX) * TRI_BYTES, input | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false) ||
        !ray_buffer(&live.stats, WORLD_HEADER+32, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true) ||
        !ray_buffer(&live.instance, sizeof(VkAccelerationStructureInstanceKHR), input, true)) goto fail;
    // A water surface is submitted after lighting. Keep its vertices for the
    // next build only. A map/reset starts with an inactive tail, and fewer
    // submissions next frame cannot leave any old triangles in the scene.
    VkDeviceSize water_bytes = WATER_MAX * TRI_BYTES;
    VkDeviceSize late = WORLD_HEADER + WORLD_MAX * TRI_BYTES;
    if (vkAllocateCommandBuffers(dev, &ai, &live.initialize) != VK_SUCCESS ||
        vkBeginCommandBuffer(live.initialize, &begin) != VK_SUCCESS) goto fail;
    world_sync(live.initialize);
    if (live.retain) vkCmdFillBuffer(live.initialize,live.index.buffer,0,VK_WHOLE_SIZE,0);
    vkCmdFillBuffer(live.initialize, capture.buffer, late, water_bytes, 0x7fc00000);
    if (vkEndCommandBuffer(live.initialize) != VK_SUCCESS) goto fail;
    if (vkAllocateCommandBuffers(dev, &ai, &live.clear) != VK_SUCCESS ||
        vkBeginCommandBuffer(live.clear, &begin) != VK_SUCCESS) goto fail;
    world_sync(live.clear);
    uint32_t header[WORLD_HEADER/4] = {0, WORLD_MAX-WATER_MAX, [12] = WATER_MAX, [14] = live.retain ? HISTORY_SLOTS-1 : 0};
    if (live.retain) vkCmdFillBuffer(live.clear,live.index.buffer,HISTORY_SLOTS*16,32,0);
    memcpy(header+10,&live.index.addr,sizeof live.index.addr);
    if (live.retain) vkCmdFillBuffer(live.clear,capture.buffer,late+water_bytes,HISTORY_MAX*TRI_BYTES,0x7fc00000);
    vkCmdUpdateBuffer(live.clear, capture.buffer, 0, sizeof header, header);
    vkCmdFillBuffer(live.clear, capture.buffer, WORLD_HEADER, (WORLD_MAX-WATER_MAX)*TRI_BYTES, 0x7fc00000);
    VkBufferCopy tail = {late, late-water_bytes, water_bytes};
    vkCmdCopyBuffer(live.clear, capture.buffer, capture.buffer, 1, &tail);
    world_sync(live.clear);
    vkCmdFillBuffer(live.clear, capture.buffer, late, water_bytes, 0x7fc00000);
    world_sync(live.clear);
    if (vkEndCommandBuffer(live.clear) != VK_SUCCESS ||
        vkAllocateCommandBuffers(dev, &ai, &live.build) != VK_SUCCESS ||
        vkBeginCommandBuffer(live.build, &begin) != VK_SUCCESS) goto fail;
    world_sync(live.build);
    if (!ray_scene_build(live.build, &live.scene.blas, &live.scene.tlas, &live.instance,
                         capture.addr + WORLD_HEADER, 16, slots, 0) || vkEndCommandBuffer(live.build) != VK_SUCCESS) goto fail;
    VkAccelerationStructureDeviceAddressInfoKHR address = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = live.scene.tlas.handle};
    live.scene.address = ray_vkGetAccelerationStructureDeviceAddressKHR(dev, &address);
    if (!live.scene.address) goto fail;
    LOG("[world] live BVH ready, %u primitive slots\n", slots);
    return true;
fail:
    vkDestroyCommandPool(dev, live.pool, NULL);
    drop_world(&live.scene);
    ray_free(&live.instance);
    ray_free(&live.stats);
    ray_free(&live.index);
    ray_free(&live.history);
    vkDestroyPipeline(dev,live.color,NULL);
    vkDestroyPipelineLayout(dev,live.color_layout,NULL);
    vkDestroyDescriptorSetLayout(dev,live.colors,NULL);
    vkDestroyPipeline(dev,live.resolve,NULL);
    vkDestroyPipeline(dev,live.hidden,NULL);
    vkDestroyPipeline(dev,live.distribution,NULL);
    vkDestroyPipelineLayout(dev,live.layout,NULL);
    ray_free(&capture);
    capture = (RayBuffer){0};
    memset(&live, 0, sizeof live);
    return false;
}

uint32_t vk_ray_history_first(void) { return WORLD_MAX + WATER_MAX; }
uint64_t vk_ray_mesh_lights(void) { return live.distribution ? live.index.addr+HISTORY_SLOTS*16 : 0; }
uint64_t vk_ray_vertices(void) { return capture.addr + WORLD_HEADER; }

static uint64_t world_build(const float *camera,VkImageView depth) {
    if (!initialized) return 0;
    // A local light can request the acceleration structure before the
    // directional pass supplies the camera. Use the last valid eye then.
    if (camera) {
        memcpy(live.eye, camera+16, 3*sizeof(float));
        memcpy(live.inverse,camera,16*sizeof(float));
    }
    if (!live.built) {
        if (live.retain) history_resolve(vk_cmd(),depth);
        rec_CmdExecuteCommands(vk_cmd(), 1, &live.build);
        live.built = true;
    }
    return live.scene.address;
}

static void world_present(uint64_t frame) {
    if (live.seq && vk_completed_seq() >= live.seq) {
        if (vmaInvalidateAllocation(g_vk.vma, live.stats.allocation, 0, WORLD_HEADER+32) == VK_SUCCESS) {
            uint32_t *p = live.stats.mapped;
            if (live.distribution) {
                float power;
                memcpy(&power,p+22,sizeof power);
                LOG("[world] mesh lights %u/%u weight %.6g\n",p[21],p[19],power);
            }
            if (live.retain && live.hidden) LOG("[world] occluded casters %u\n",p[20]);
            if (live.retain && (p[18] || p[19])) LOG("[world] emission refreshed %u published %u\n",p[18],p[19]);
            if (live.retain) LOG("[world] albedo refreshed %u retained %u\n",p[16],p[17]);
            if (live.retain) LOG("[world] retained %u/%u index-misses %u%s\n",p[13],HISTORY_MAX,p[9],p[13]>HISTORY_MAX ? " OVERFLOW":"");
            LOG("[world] frame %llu triangles %u/%u terrain %u foliage %u other %u cascade %u grass %u actors %u water-next %u/%u%s\n",
                (unsigned long long)live.sampled, p[0], p[1], p[2], p[3], p[4], p[5], p[7], p[8], p[6], p[12], p[0]>p[1] || p[6]>p[12] ? " OVERFLOW" : "");
        }
        live.seq = 0;
    }
    if (!live.seq && live.built && frame % 30 == 0) {
        // Water writes after the build barrier. Make those counters visible
        // to the transfer before asynchronously sampling the header.
        vk_full_barrier(vk_cmd());
        VkBufferCopy region = {0, 0, WORLD_HEADER};
        rec_CmdCopyBuffer(vk_cmd(), capture.buffer, live.stats.buffer, 1, &region);
        if (live.retain) {
            VkBufferCopy counters={HISTORY_SLOTS*16,WORLD_HEADER,32};
            rec_CmdCopyBuffer(vk_cmd(), live.index.buffer, live.stats.buffer, 1, &counters);
        }
        live.seq = vk_pending_seq();
        live.sampled = frame;
    }
    if (!initialized || !live.built) rec_CmdExecuteCommands(vk_cmd(), 1, &live.initialize);
    rec_CmdExecuteCommands(vk_cmd(), 1, &live.clear);
    live.built = false;
    initialized = true;
}
