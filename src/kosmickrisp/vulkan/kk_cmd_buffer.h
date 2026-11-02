/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_CMD_BUFFER_H
#define KK_CMD_BUFFER_H 1

#include "kk_private.h"

#include "kk_descriptor_set.h"
#include "kk_image.h"
#include "kk_nir_lower_vbo.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kosmickrisp/libkk/kk_query.h"

#include "util/u_dynarray.h"

#include "vk_command_buffer.h"

#include <stdio.h>

struct kk_query_pool;

struct kk_root_descriptor_table {
   uint64_t addr;

   union {
      struct {
         /* Vertex input state */
         uint32_t buffer_strides[KK_MAX_VBUFS];
         uint64_t attrib_base[KK_MAX_ATTRIBS];
         uint32_t attrib_clamps[KK_MAX_ATTRIBS];

         float blend_constant[4];
         float clip_z_coeff;

         float viewport_z_range[KK_MAX_VIEWPORTS * 2];
         bool emulate_depth_clamp;
         bool emulate_viewport_z;

         /* Transform feedback: per-buffer write base for THIS draw,
          * pre-adjusted so the vertex shader stores at
          * xfb_base[b] + vertex_id * stride + output_offset
          * (bound base + current append offset - firstVertex * stride).
          * xfb_active_mask has bit b set when capture to buffer b is on.
          */
         uint64_t xfb_base[4];
         uint32_t xfb_active_mask;
         /* For instanced capture: slot = (instance_id - first_instance) *
          * verts_per_instance + vertex_id. */
         uint32_t xfb_verts_per_instance;
         uint32_t xfb_first_instance;
         /* Capture stores only slots below this: the whole primitives that
          * fit in every active buffer. */
         uint32_t xfb_slot_limit;
         /* Primitive-vertex remap (kk_nir_lower_xfb.c). While transform
          * feedback is on, a draw is issued as a non-indexed list of
          * primitive vertices from vertex 0, and the vertex shader finds its
          * source vertex from these: the original topology, index size and
          * provoking convention (KK_XFB_REMAP_*), the original vertex or
          * index count, firstVertex (non-indexed) or vertexOffset (indexed),
          * and the address of the draw's first index. 0 = no remap. */
         uint32_t xfb_remap;
         uint32_t xfb_remap_count;
         int32_t xfb_remap_base;
         uint64_t xfb_remap_index_addr;
      } draw;
      struct {
         uint32_t base_group[3];
      } cs;
   };

   /* Client push constants */
   uint8_t push[KK_MAX_PUSH_SIZE];

   /* Descriptor set base addresses */
   uint64_t sets[KK_MAX_SETS];

   /* Dynamic buffer bindings */
   struct kk_buffer_address dynamic_buffers[KK_MAX_DYNAMIC_BUFFERS];

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[KK_MAX_SETS];
};

struct kk_descriptor_state {
   bool root_dirty;
   struct kk_root_descriptor_table root;

   uint32_t set_sizes[KK_MAX_SETS];
   struct kk_descriptor_set *sets[KK_MAX_SETS];

   uint32_t push_dirty;
   struct kk_push_descriptor_set *push[KK_MAX_SETS];
};

struct kk_per_draw_data {
   uint32_t draw_id;
   uint32_t index_size;
   /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
   uint64_t vertex_outputs;

   /* Address of vertex param buffer if geom/tess is used, else 0 */
   uint64_t vertex_params;

   /* Address of tessellation param buffer if tessellation used, else 0 */
   uint64_t tess_params;

   uint64_t base_vertex_addr;
   uint64_t base_instance_addr;

   /* Address of geometry param buffer if a GS is used, else 0 */
   uint64_t geometry_params;

   /* Writable scratch for the GS counters nothing reads: the statistics,
    * primitives-generated and overflow counters of inactive queries and
    * transform feedback */
   uint64_t gs_sink;

   /* Whether the last vertex of a primitive is its provoking vertex */
   uint32_t provoking_last;
};

struct kk_attachment {
   VkRenderingAttachmentFlagsKHR flags;
   VkFormat vk_format;
   struct kk_image_view *iview;

   VkResolveModeFlagBits resolve_mode;
   struct kk_image_view *resolve_iview;

   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkClearValue clear_value;
};

struct kk_rendering_state {
   VkRenderingFlagBits flags;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   uint32_t samples;

   uint32_t color_att_count;
   struct kk_attachment color_att[KK_MAX_RTS];
   uint8_t color_map[KK_MAX_RTS];
   struct kk_attachment depth_att;
   struct kk_attachment stencil_att;
   struct kk_attachment fsr_att;

   bool ms_bresenham_lines;
   /* Barrier tracking to understand if we need to split render passes. */
   bool write_available;
   bool ds_write_available;
   bool storage_write_available;
   bool sample_locations_enable;
   uint32_t sample_locations_count;
   VkSampleLocationEXT sample_locations[KK_MAX_SAMPLES];
   bool force_attachment_store;
   bool rendering_to_whole_framebuffer;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum kk_dirty {
   KK_DIRTY_VB = BITFIELD_BIT(0),
   KK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
};

struct kk_graphics_state {
   struct kk_rendering_state render;
   struct kk_descriptor_state descriptors;
   struct kk_per_draw_data per_draw_data;

   mtl_depth_stencil_state *depth_stencil_state;
   mtl_render_pass_descriptor *render_pass_descriptor;
   bool is_depth_stencil_dynamic;
   bool is_cull_front_and_back;
   bool need_to_start_render_pass;

   enum kk_dirty dirty;
   uint32_t pipeline_sample_count;

   struct {
      enum mtl_visibility_result_mode mode;

      /* If enabled, index of the current occlusion query in the occlusion heap.
       * There can only be one active at a time (hardware constraint).
       */
      uint16_t index;
   } occlusion;

   /* Index buffer */
   struct {
      struct kk_addr_range gpu;
      uint8_t bytes_per_index;
      uint64_t null_addr;
   } index;

   /* Vertex buffers */
   struct {
      struct kk_addr_range addr_range[KK_MAX_VBUFS];
   } vb;

   /* limina: per-attribute format block size, cached when VI dirties so the
    * per-VB-bind clamp recompute (per draw on zink streams) skips the
    * util_format_description chain. */
   uint8_t attrib_elsize_B[KK_MAX_ATTRIBS];

   /* limina: per-encoder binding cache for the hot per-draw buffer binds
    * (root table at index 0, per-draw data at index 2). The bound buffers
    * live in the upload pool, so consecutive draws rebind the SAME MTLBuffer
    * at a new offset — Metal's setBufferOffset skips the residency/binding-
    * table work of setBuffer, and a fully unchanged bind is skipped outright.
    * Zeroed when a new render encoder is created (fresh binding tables). */
   /* limina: last-uploaded per-draw data + its pool location; non-tess draws
    * usually repeat the same content (draw_id varies only across multidraw),
    * so the per-draw pool upload can be skipped (pool data is immutable).
    * .gpu == 0 = invalid (cmd->state is zeroed at Begin). */
   struct kk_per_draw_data last_per_draw_data;
   struct kk_ptr per_draw_gpu;

   /* Tessellation state */
   struct {
      /* Grid buffer for when the draw is indirect */
      struct kk_ptr indirect_ptr;
      uint64_t out_draws_addr;
      struct kk_tess_info info;
      enum mesa_prim prim;
   } tess;

   /* Rasterization draw of the GS output */
   struct {
      struct kk_addr_range index;
      uint32_t index_count;
      uint32_t instance_count;

      /* Primitives the draw generated and wrote (uint32_t[2]) while a query
       * is active, else 0 */
      uint64_t counts;
   } gs;

   /* Transform feedback state (CPU-tracked; command replay is sequential).
    * Capture is lowered to vertex-shader global stores, and every direct
    * draw is reissued as a list of primitive vertices while it is on
    * (kk_xfb_draw); indirect draws do not capture.
    */
   struct {
      bool enabled;
      struct {
         uint64_t gpu_base; /* bound buffer GPU address (0 = unbound) */
         uint64_t size;
         mtl_buffer *counter_handle; /* counter buffer from Begin, for End */
         uint64_t counter_offset;
         uint64_t offset_B; /* current append offset within the buffer */
      } buf[4];

      /* Query accumulation while queries are active (CPU-side; counts are
       * known at replay time for direct draws). */
      struct kk_query_pool *pg_pool; /* PRIMITIVES_GENERATED / pipeline stats */
      uint32_t pg_query;
      uint64_t pg_count;
      struct kk_query_pool *tf_pool; /* TRANSFORM_FEEDBACK_STREAM */
      uint32_t tf_query;
      uint64_t tf_written, tf_needed;
      bool warned_indirect;

      /* A GS draw counts primitives and appends captured vertices on the GPU
       * (poly's pre-GS program). Once a session or query has seen one, its
       * values continue in these GPU words; the CPU fields above hold only
       * what other draws added. 0 = not on the GPU. */
      uint64_t gpu_offsets; /* uint32_t[4] append offsets, by buffer */
      uint64_t pg_gpu;      /* uint32_t primitives generated */
      uint64_t tf_gpu;      /* uint32_t[2] primitives written, needed */
      bool warned_gpu_offsets;

      /* The remap the draw in flight was issued with (kk_xfb_draw); mode 0
       * outside it. Mirrors the root table's xfb_remap* fields. */
      struct {
         uint32_t mode;
         uint32_t count;
         int32_t base;
         uint64_t index_addr;
      } remap;
   } xfb;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
};

struct kk_compute_state {
   struct kk_descriptor_state descriptors;
};

struct kk_conditional_rendering_state {
   uint64_t address;
   bool inverted;
   bool enabled;
};

struct kk_encoder;

struct kk_uploader {
   /** List of kk_cmd_bo */
   struct list_head bos;

   /* Current addresses */
   struct kk_bo *bo;
   uint32_t offset;
};

/* A pending resolve of one timestamp counter-heap entry into a query pool BO.
 * Recorded by vkCmdWriteTimestamp2 and flushed on the GPU timeline at cs_end. */
struct kk_ts_resolve {
   mtl_counter_heap *heap;
   uint32_t index;
   uint64_t dst_addr;
};

struct kk_ts_stage_entry {
   mtl_counter_heap *heap;
   enum mtl_render_stages stage;
   uint32_t index;
};

struct kk_cmd_buffer {
   struct vk_command_buffer vk;

   /* limina: the pool charge taken when the Metal command buffer began. It outlives the borrow:
    * it moves to the commit's discharge payload at submit, and is discharged at reset or destroy
    * for a command buffer that is never submitted, or it would strand its allocator draining. */
   struct kk_pooled_alloc *charged;

   struct {
      /* limina: BORROWED from the device allocator pool between vkBeginCommandBuffer and
       * vkEndCommandBuffer, not owned. `allocator` is just pa->handle. */
      struct kk_pooled_alloc *pa;
      mtl_command_allocator *allocator;
      mtl_command_buffer *cmd_buf;
      mtl_render_encoder *render;
      mtl_compute_encoder *compute;
      /* limina: one line describing the open render encoder, recorded into the work ring as it
       * closes so a device loss can name the work. Written at encoder open. */
      char render_what[112];
      /* limina: the incarnation of `compute`'s ADDRESS that we were handed. Encoder addresses
       * are recycled fast, so `compute` alone cannot tell a live pointer from a stale one
       * pointing at a new tenant -- which is the standing reading of the AGX use-before-begin
       * fault. Checked before every handout and before the close; 0 when the bridge's liveness
       * table is not tracking this encoder. */
      uint64_t compute_gen;
   } metal;
   /* limina: work-ring sequence range this command buffer's encoders recorded, so a failing
    * commit marks exactly its own work rather than "the last N recorded", which another
    * thread's encoding can interleave with. Zero until the first encoder closes. */
   uint64_t work_seq_lo, work_seq_hi;

   /* limina: what the open render pass has encoded so far, so a device-loss report can say
    * whether the failing work drew at all and whether its geometry was unrolled. Cleared at
    * pass start. */
   uint32_t limina_draws, limina_unrolls;
   /* Pending timestamp resolves (struct kk_ts_resolve), flushed at cs_end. */
   struct util_dynarray ts_resolves;
   /* Timestamps already sampled by the current render encoder. (struct
    * kk_ts_stage_entry). */
   struct util_dynarray ts_stage_map;
   /* Deferred writes due to being mid render encoder */
   struct util_dynarray post_render_writes;

   void *drawable;
   mtl_argument_table *argument_table;

   struct {
      struct kk_graphics_state gfx;
      struct kk_compute_state cs;
      struct kk_conditional_rendering_state cond_render;
      struct kk_shader *shaders[MESA_SHADER_STAGES];
      /* Address of the binding 0 for when compute dispatches modify it.
       * We are trying to be nice to ourselves. */
      uint64_t root_addr;
      /* Only tracks graphics shaders since compute is always bound for now. */
      uint32_t dirty_shaders;
   } state;

   struct kk_uploader uploader;

   /* Owned large BOs */
   struct util_dynarray large_bos;

   /* Does the command buffer use the geometry heap? */
   bool uses_heap;
   /* Set at vkBeginCommandBuffer. One-time-submit buffers skip command
    * enqueueing in the trampolines since they can never be replayed. */
   bool one_time_submit;
   /* Metal command buffers are single-shot: a resubmission must re-record
    * by replaying the enqueued commands (see rerecord_cmd_buffer). */
   bool submitted;

   struct {
      struct {
         enum mtl_stages before;
         enum mtl_stages after;
      } pending;
      enum mtl_stages needs_consumer_barrier[10];
      enum mtl_stages chained_stages[10];
   } barrier;
};

VK_DEFINE_HANDLE_CASTS(kk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops kk_cmd_buffer_ops;

static inline struct kk_device *
kk_cmd_buffer_device(struct kk_cmd_buffer *cmd)
{
   return (struct kk_device *)cmd->vk.base.device;
}

static inline struct kk_cmd_pool *
kk_cmd_buffer_pool(struct kk_cmd_buffer *cmd)
{
   return (struct kk_cmd_pool *)cmd->vk.pool;
}

static inline struct kk_descriptor_state *
kk_get_descriptors_state(struct kk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmd->state.cs.descriptors;
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void cs_start_render(struct kk_cmd_buffer *cmd);
mtl_render_encoder *cs_get_render(struct kk_cmd_buffer *cmd);
mtl_compute_encoder *cs_get_compute(struct kk_cmd_buffer *cmd);
void cs_end(struct kk_cmd_buffer *cmd);
void kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd,
                                        uint64_t addr);

/**
 * Emits a simple pipeline barrier with Metal stage flags
 * It takes care of Metal barrier types and works both with or without an active
 * compute encoder. It must not be called with an active render encoder (inside
 * a render pass). It also does not follow the rules for Vulkan execution
 * dependency chains.
 */
void kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
                    enum mtl_stages before_stages);

/**
 * Turns a single MTLStage into an index.
 */
static inline uint
mtl_stage_to_index(enum mtl_stages stage)
{
   assert(__builtin_popcount(stage) == 1u);
   uint index = ffs(stage) - 1u;
   /* The MTLStage bit mask has a large gap. MTL_STAGE_RESOURCE_STATE is bit 27
    * and there are no entries for bits 5-26. So subtract those 21 bits. */
   if (index >= 26u)
      index -= 21;
   return index;
}

/**
 * There has been work for the given Metal stage.
 * Clear the mask of stages we'd otherwise have to wait for in the next barrier.
 */
static inline void
kk_cmd_barrier_chain_clear_stage(struct kk_cmd_buffer *cmd,
                                 enum mtl_stages stage)
{
   /* We have seen work for the given stage.
    * Clear the mask of stages which we'd have to wait for otherwise. */
   uint index = mtl_stage_to_index(stage);
   cmd->barrier.chained_stages[index] = 0u;
}

/**
 * Add `after_stages` to the mask of stages a future barrier, that waits for
 * `before_stages` will also need to wait for.
 * Also returns the mask of additional stages the current barrier
 * (`after_stages` -> `before_stages`) also needs to wait for.
 */
enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages);

static void
kk_cmd_buffer_dirty_all_gfx(struct kk_cmd_buffer *cmd)
{
   /* Ensure we flush all graphics state */
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
   cmd->state.dirty_shaders = ~0u;
   cmd->state.gfx.dirty = ~0u;
   cmd->state.gfx.descriptors.root_dirty = true;

   /* We just flushed out the heap use. If we want to use it again, we'll need
    * to queue a free for it again.
    */
   cmd->uses_heap = false;
}

void kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd);

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil);

void kk_meta_resolve_rendering(struct kk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

struct kk_ptr kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size,
                            uint32_t alignment);

struct kk_ptr kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data,
                             uint32_t size, uint32_t alignment);

uint64_t kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);

void kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                          struct kk_descriptor_state *desc);

void kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool force_store);

bool kk_attachment_do_renderpass_resolve(const struct kk_attachment *attachment,
                                         bool rendering_to_whole_framebuffer,
                                         VkImageAspectFlags aspect);

enum kk_grid_mode {
   KK_GRID_DIRECT = 0u,
   /* Threadgroup counts at addr (MTLDispatchThreadgroupsIndirectArguments) */
   KK_GRID_INDIRECT,
   /* Thread counts at addr, followed by the threadgroup counts that cover them
    * (MTLDispatchThreadgroupsIndirectArguments), both written on the GPU. The
    * poly kernels size grids in threads, as AGX dispatches do; the dispatch
    * reads the threadgroup counts, and a kernel whose thread count is not a
    * multiple of its threadgroup bounds-checks its own invocations.
    *
    * Not MTLDispatchThreadsIndirectArguments: under
    * dispatchThreadsWithIndirectBuffer, a kernel whose private array spills to
    * stack memory loses stores on the threads past the first two of each
    * threadgroup. */
   KK_GRID_INDIRECT_THREADS,
};
struct kk_grid {
   enum kk_grid_mode mode;
   union {
      struct mtl_size size;
      uint64_t addr;
   };
};

/* An indirect thread grid takes six words: three of threads, three of
 * threadgroups. */
#define KK_GRID_INDIRECT_THREADS_SIZE_B (6u * sizeof(uint32_t))

/* Threadgroup size of the software vertex shader that feeds tessellation. */
#define KK_SW_VS_LOCAL_SIZE 64u

static struct kk_grid
kk_grid_3d(uint32_t x, uint32_t y, uint32_t z)
{
   return (struct kk_grid){
      .mode = KK_GRID_DIRECT,
      .size = {x, y, z},
   };
}

static struct kk_grid
kk_grid_2d(uint32_t x, uint32_t y)
{
   return kk_grid_3d(x, y, 1u);
}

static struct kk_grid
kk_grid_1d(uint32_t x)
{
   return kk_grid_3d(x, 1u, 1u);
}

static struct kk_grid
kk_grid_indirect(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT,
      .addr = addr,
   };
}

static struct kk_grid
kk_grid_indirect_threads(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT_THREADS,
      .addr = addr,
   };
}

void kk_dispatch_grid(mtl_compute_encoder *encoder, struct kk_grid grid,
                      struct mtl_size local_size);

static bool
kk_grid_is_indirect(struct kk_grid grid)
{
   return grid.mode != KK_GRID_DIRECT;
}

void kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                         bool pre_gfx, enum libkk_program idx, void *data,
                         size_t data_size);

#define MESA_DISPATCH_PRECOMP kk_dispatch_precomp

void kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write);

void kk_cmd_buffer_set_label(struct kk_cmd_buffer *cb, const char *label);

#endif
