/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_buffer.h"

#include "util/log.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "kk_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_descriptor_set_layout.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_image.h"
#include "kk_image_view.h"
#include "kk_limina_work.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_command_buffer.h"
#include "kosmickrisp/bridge/mtl_device.h"
#include "kosmickrisp/bridge/mtl_encoder.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"

static void
kk_descriptor_state_fini(struct kk_cmd_buffer *cmd,
                         struct kk_descriptor_state *desc)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   for (unsigned i = 0; i < KK_MAX_SETS; i++) {
      vk_free(&pool->vk.alloc, desc->push[i]);
      desc->push[i] = NULL;
   }
}

static void
kk_cmd_release_resources(struct kk_device *dev, struct kk_cmd_buffer *cmd)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   kk_cmd_release_dynamic_ds_state(cmd);
   kk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   kk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);

   kk_cmd_pool_free_bo_list(pool, &cmd->uploader.bos);

   /* Release all BOs used as descriptor buffers for submissions */
   util_dynarray_foreach(&cmd->large_bos, struct kk_bo *, bo) {
      kk_destroy_bo(dev, *bo);
   }
   util_dynarray_clear(&cmd->large_bos);
   util_dynarray_clear(&cmd->post_render_writes);
   cmd->work_seq_lo = cmd->work_seq_hi = 0u;
   util_dynarray_clear(&cmd->ts_resolves);
   util_dynarray_clear(&cmd->ts_stage_map);
}

/* Ends Metal command buffer recording and returns allocator to pool for reuse */
static void
end_recording(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (cmd->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING)
      return;

   /* Add a barrier for all dependency chain stages for which we haven't seen
    * actual work because we can only track within the command buffer. */
   enum mtl_stages chained_stages_after = 0u;
   for (uint i = 0u; i < ARRAY_SIZE(cmd->barrier.chained_stages); i++) {
      if (!cmd->barrier.chained_stages[i])
         continue;

      chained_stages_after |= cmd->barrier.chained_stages[i];
   }

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   /* limina: only into a Metal command buffer that was begun (see below): the barrier may need a
    * new encoder. */
   if ((chained_stages_after & enabled_stages) != 0u && cmd->metal.pa) {
      if (cmd->metal.compute != NULL) {
         mtl_barrier_after_stages(cmd->metal.compute, chained_stages_after,
                                  enabled_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      } else if (cmd->metal.render != NULL) {
         mtl_barrier_after_stages(cmd->metal.render, chained_stages_after,
                                  enabled_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      } else {
         /* Start a new compute encoder which will flush the pending barrier. */
         cmd->barrier.pending.after = chained_stages_after;
         cmd->barrier.pending.before = enabled_stages;
         cs_get_compute(cmd);
      }
   }

   cs_end(cmd);
   /* limina: a Metal command buffer is begun exactly when it holds an allocator. A Begin that
    * found no allocator leaves this command buffer RECORDING with none begun, and ending a Metal 4
    * command buffer that was never begun asserts in IOGPUMetal4CommandBuffer. */
   if (cmd->metal.pa)
      mtl_end_command_buffer(cmd->metal.cmd_buf);
   /* limina: reuse is legal the moment the command buffer ends (Apple: "You can safely reuse
    * command allocators after ending the command buffer"); only releasing one needs GPU completion,
    * which the pool gates on the charge taken at begin. So the borrow goes back now. */
   kk_alloc_pool_release(kk_cmd_buffer_device(cmd), cmd->metal.pa);
   cmd->metal.pa = NULL;
   cmd->metal.allocator = NULL;
}

static void
kk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   if (cmd->drawable)
      mtl_release(cmd->drawable);

   /* Ensure closed command buffer for safe returns to pool */
   end_recording(cmd);
   kk_alloc_pool_discharge(kk_cmd_buffer_device(cmd), cmd->charged);
   cmd->charged = NULL;
   if (cmd->metal.cmd_buf)
      kk_cmd_pool_return_cmd_buf(pool, cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;

   mtl_release(cmd->argument_table);

   vk_command_buffer_finish(&cmd->vk);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   kk_cmd_release_resources(dev, cmd);
   util_dynarray_fini(&cmd->large_bos);
   util_dynarray_fini(&cmd->post_render_writes);
   util_dynarray_fini(&cmd->ts_resolves);
   util_dynarray_fini(&cmd->ts_stage_map);

   vk_free(&pool->vk.alloc, cmd);
}

static VkResult
kk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct kk_cmd_pool *pool = container_of(vk_pool, struct kk_cmd_pool, vk);
   struct kk_device *dev = kk_cmd_pool_device(pool);
   struct kk_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->vk.alloc, sizeof(*cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_command_buffer_init_with_params(
      &cmd->vk, &(struct vk_command_buffer_init_params){
                   .pool = &pool->vk,
                   .ops = &kk_cmd_buffer_ops,
                   .level = level,
                   .needs_cmd_queue = true,
                });
   if (result != VK_SUCCESS)
      goto alloc_fail;

   cmd->ts_resolves = UTIL_DYNARRAY_INIT;
   cmd->ts_stage_map = UTIL_DYNARRAY_INIT;
   cmd->post_render_writes = UTIL_DYNARRAY_INIT;

   {
      mtl_argument_table_descriptor *desc = mtl_new_argument_table_descriptor();
      /* Root at 0, samplers at 1 and per draw data at 2 */
      mtl_set_max_buffer_binding_count(desc, 3u);
      cmd->argument_table = mtl_new_argument_table(dev->mtl_handle, desc);
      mtl_set_address(cmd->argument_table, dev->samplers.table.bo->gpu, 1u);
      mtl_release(desc);
   }

   cmd->large_bos = UTIL_DYNARRAY_INIT;

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   list_inithead(&cmd->uploader.bos);

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;

alloc_fail:
   vk_free(&pool->vk.alloc, cmd);
   return result;
}

static void
kk_reset_cmd_buffer_internal(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Ensure closed command buffer so we can start it again */
   end_recording(cmd);
   kk_cmd_release_resources(dev, cmd);

   /* limina: a charge still held here belongs to a recording that was never submitted. */
   kk_alloc_pool_discharge(dev, cmd->charged);
   cmd->charged = NULL;

   cmd->uploader.bo = NULL;
   cmd->uploader.offset = 0;

   memset(&cmd->state, 0, sizeof(cmd->state));
   cmd->uses_heap = false;

   cmd->barrier.pending.after = 0u;
   cmd->barrier.pending.before = 0u;
   memset(cmd->barrier.chained_stages, 0, sizeof(cmd->barrier.chained_stages));
   memset(cmd->barrier.needs_consumer_barrier, 0,
          sizeof(cmd->barrier.needs_consumer_barrier));
}

static void
kk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    UNUSED VkCommandBufferResetFlags flags)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);

   kk_reset_cmd_buffer_internal(cmd);
   vk_command_buffer_reset(&cmd->vk);
   cmd->submitted = false;
   cmd->one_time_submit = false;
}

const struct vk_command_buffer_ops kk_cmd_buffer_ops = {
   .create = kk_create_cmd_buffer,
   .reset = kk_reset_cmd_buffer,
   .destroy = kk_destroy_cmd_buffer,
};

VKAPI_ATTR VkResult VKAPI_CALL
kk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* If this is the first time starting the command buffer allocate Metal
    * resources */
   if (cmd->metal.cmd_buf == NULL) {
      cmd->metal.cmd_buf = kk_cmd_pool_get_cmd_buf(pool);

      if (cmd->metal.cmd_buf == NULL)
         goto fail_cmd;

      if (cmd->vk.base.object_name)
         mtl_command_buffer_set_label(cmd->metal.cmd_buf,
                                      cmd->vk.base.object_name);
   }

   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   cmd->one_time_submit =
      pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

   /* vk_command_buffer_begin will reset the command buffer meaning the
    * allocator may be returned to the pool. Request a new one. */
   /* limina: a recording that began and was never submitted still holds its charge. */
   kk_alloc_pool_discharge(dev, cmd->charged);
   cmd->charged = NULL;
   if (cmd->metal.pa == NULL) {
      cmd->metal.pa = kk_alloc_pool_acquire(dev);
      if (cmd->metal.pa == NULL)
         goto fail_allocator;
      cmd->metal.allocator = cmd->metal.pa->handle;
   }
   mtl_begin_command_buffer(cmd->metal.cmd_buf, cmd->metal.allocator);
   /* limina: charge at BEGIN, not commit: the borrow goes back at vkEndCommandBuffer while this
    * command buffer still sits uncommitted, and releasing the allocator in that window would free
    * heaps the GPU has not been handed yet. */
   kk_alloc_pool_charge(dev, cmd->metal.pa);
   cmd->charged = cmd->metal.pa;

   return VK_SUCCESS;

fail_allocator:
   kk_cmd_pool_return_cmd_buf(kk_cmd_buffer_pool(cmd), cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;
fail_cmd:
   /* limina: the queue's rerecord path hands in an allocator before Begin; return it. */
   kk_alloc_pool_release(dev, cmd->metal.pa);
   cmd->metal.pa = NULL;
   cmd->metal.allocator = NULL;
   /* limina: after a loss the allocator pool refuses on purpose, and calling that out of memory
    * is what makes zink retry: its VRAM_ALLOC_LOOP sleeps ~1.5 s per call on OUT_OF_DEVICE_MEMORY,
    * once per batch, which stalled the virtio-gpu worker for 20 s at a time behind a dead device. */
   return vk_device_is_lost_no_report(&dev->vk) ? VK_ERROR_DEVICE_LOST
                                                : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   end_recording(cmd);

   return vk_command_buffer_end(&cmd->vk);
}

static void
kk_encoder_update_debug(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   /* Since there are many Metal command buffers and encoders for each Vulkan
    * command buffer, we need to copy debug state from Vulkan to Metal when
    * new Metal objects are created. */
   if (cmd->vk.base.object_name)
      mtl_encoder_set_label(encoder, cmd->vk.base.object_name);

   util_dynarray_foreach(&cmd->vk.labels, VkDebugUtilsLabelEXT, label)
      mtl_encoder_push_debug_group(encoder, label->pLabelName);
}

static void
kk_cmd_flush_pending_barriers(struct kk_cmd_buffer *cmd,
                              mtl_command_encoder *encoder)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);

   cmd->barrier.pending.after &= enabled_stages;
   cmd->barrier.pending.before &= enabled_stages;

   if (cmd->barrier.pending.before != 0u && cmd->barrier.pending.after != 0u) {
      mtl_barrier_after_queue_stages(encoder, cmd->barrier.pending.after,
                                     cmd->barrier.pending.before,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      u_foreach_bit(i, (uint32_t)cmd->barrier.pending.before) {
         /* We won't need consumer barriers for these stages in the future. */
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         uint index = mtl_stage_to_index(stage);
         cmd->barrier.needs_consumer_barrier[index] &=
            ~cmd->barrier.pending.after;
      }
   }

   cmd->barrier.pending.before = 0u;
   cmd->barrier.pending.after = 0u;
}

/* limina: the GPU address a view's first plane actually renders into. The kernel's gpuEvent
 * report names a faulting VA, so a pass has to carry the address of what it wrote for the two
 * to be matched. */
static uint64_t
kk_limina_view_addr(const struct kk_image_view *view)
{
   if (view == NULL || view->vk.image == NULL)
      return 0ull;

   const struct kk_image *image =
      container_of(view->vk.image, const struct kk_image, vk);
   uint8_t plane = view->planes[0].image_plane;
   if (plane >= image->plane_count)
      return 0ull;

   return image->planes[plane].addr;
}

void
cs_start_render(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *state = &cmd->state.gfx;
   uint32_t view_mask = state->render.view_mask;
   assert(state->render_pass_descriptor);

   /* Ensure no other active encoder, aka compute */
   cs_end(cmd);

   cmd->metal.render = mtl_new_render_command_encoder_with_descriptor(
      cmd->metal.cmd_buf, state->render_pass_descriptor);

   kk_cmd_flush_pending_barriers(cmd, cmd->metal.render);
   kk_encoder_update_debug(cmd, cmd->metal.render);
   cmd->limina_draws = 0u;
   cmd->limina_unrolls = 0u;

   /* limina: the pass's shape is what tells a device-loss report apart -- a 4-sample colour
    * target resolving into a single-sample one is a WebGL MSAA resolve, and the compositor's own
    * passes look nothing like it. */
   const struct kk_image_view *civ =
      state->render.color_att_count ? state->render.color_att[0].iview : NULL;
   const struct kk_image_view *div = state->render.depth_att.iview;
   snprintf(cmd->metal.render_what, sizeof(cmd->metal.render_what),
            "render %ux%u s%u rts%u fmt%u c=%p a=0x%llx d=%u%s%s",
            state->render.area.extent.width, state->render.area.extent.height,
            state->render.samples, state->render.color_att_count,
            state->render.color_att_count ? (unsigned)state->render.color_att[0].vk_format : 0u,
            civ ? (void *)civ->planes[0].mtl_handle_render : NULL,
            (unsigned long long)kk_limina_view_addr(civ),
            div ? (unsigned)state->render.depth_att.vk_format : 0u,
            div && civ && kk_limina_view_addr(div) == kk_limina_view_addr(civ) ? "!same" : "",
            state->render.color_att_count && state->render.color_att[0].resolve_iview
               ? " +resolve"
               : "");

   /* Starting a new render pass means we already flushed and no barrier is
    * needed. */
   state->render.write_available = false;
   state->render.ds_write_available = false;
   state->render.storage_write_available = false;

   uint32_t layer_ids[KK_MAX_MULTIVIEW_VIEW_COUNT] = {};
   uint32_t count = 0u;
   u_foreach_bit(id, view_mask)
      layer_ids[count++] = id;
   if (view_mask == 0u) {
      layer_ids[count++] = 0;
   }
   mtl_set_vertex_amplification_count(cmd->metal.render, layer_ids, count);

   /* Argument table won't ever change */
   mtl_render_set_argument_table(
      cmd->metal.render, cmd->argument_table,
      MTL_RENDER_STAGE_VERTEX | MTL_RENDER_STAGE_FRAGMENT);

   kk_cmd_buffer_dirty_all_gfx(cmd);
}

mtl_render_encoder *
cs_get_render(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   if (gfx->need_to_start_render_pass) {
      /* limina: Metal requires defaultRasterSampleCount >= 1; an attachment-less
       * render pass has no attachment to derive it from and a draw can reach
       * here before a pipeline set it, leaving 0 -> the render command encoder
       * comes back nil and the pass start crashes (observed pre-MTL4 as a
       * worker-killing assert; on the live-record path the nil propagates to
       * mtl_set_vertex_amplification_count). Clamp. */
      gfx->render.samples =
         gfx->pipeline_sample_count ? gfx->pipeline_sample_count : 1u;
      mtl_render_pass_descriptor_set_default_raster_sample_count(
         cmd->state.gfx.render_pass_descriptor, gfx->render.samples);
      gfx->need_to_start_render_pass = false;
      cs_start_render(cmd);
   }

   assert(cmd->barrier.pending.after == 0u);
   assert(cmd->barrier.pending.before == 0u);

   return cmd->metal.render;
}

/* limina: how often each generation check refused. The messages they gate are rate-limited, so
 * the log alone cannot be read as a total; kk_limina_guard_report_maybe prints these
 * unconditionally. */
static uint64_t kk_limina_enc_refused_handout;
static uint64_t kk_limina_enc_refused_close;

/* limina: the encoder guard's positive control. Its messages are rate-limited and only appear
 * when something is wrong, so an uneventful log cannot be told apart from a guard that is not
 * running -- the same trap as a crash class whose only evidence is that it stopped happening.
 * Paced by compute-encoder closes, which move with what the guard measures, and limited to one
 * line every 30 s. Deliberately not tagged [LIMINA-ENC], which is the grep for a refusal.
 *
 * `untracked` is the guard's own blind spot made visible: an address the table has evicted passes
 * every check by default, and `table` says how close we are to causing that. */
static void
kk_limina_guard_report_maybe(void)
{
   if (!kk_limina_diag())
      return;

   static uint64_t next_ns;
   const uint64_t now = os_time_get_nano();
   const uint64_t due = p_atomic_read(&next_ns);
   if (now < due ||
       p_atomic_cmpxchg(&next_ns, due, now + 30ull * 1000000000ull) != due)
      return;

   struct mtl_encoder_guard_stats g;
   mtl_encoder_guard_stats(&g);
   fprintf(stderr,
           "[LIMINA-KK-GUARD] periodic encoder guard: checks=%llu untracked=%llu | bad: "
           "null=%llu ended=%llu released=%llu | refused: handout=%llu close=%llu | "
           "encoders=%llu table=%u/%u | context: %s born-broken=%llu died=%llu swapped=%llu "
           "alloc-mismatch=%llu skipped=%llu\n",
           (unsigned long long)g.checks, (unsigned long long)g.untracked,
           (unsigned long long)g.bad_null, (unsigned long long)g.bad_ended,
           (unsigned long long)g.bad_released,
           (unsigned long long)p_atomic_read(&kk_limina_enc_refused_handout),
           (unsigned long long)p_atomic_read(&kk_limina_enc_refused_close),
           (unsigned long long)g.encoders_seen, g.slots_used, g.slots_total, g.ctx_mode,
           (unsigned long long)g.ctx_born_broken, (unsigned long long)g.ctx_died,
           (unsigned long long)g.ctx_swapped, (unsigned long long)g.ctx_alloc_mismatch,
           (unsigned long long)g.ctx_skipped);
   fflush(stderr);
}

/* limina: same knob the bridge's use-site check honours, so whichever site catches the stale
 * pointer first can take a core with our own frame on top of it. */
static bool
kk_enc_guard_aborts(void)
{
   static int v = -1;
   if (v < 0) {
      const char *e = getenv("LIMINA_KK_ENC_GUARD");
      v = (e && !strcmp(e, "abort")) ? 1 : 0;
   }
   return v == 1;
}

mtl_compute_encoder *
cs_get_compute(struct kk_cmd_buffer *cmd)
{
   /* If we are inside render, we need to force a restart later */
   if (cmd->metal.render) {
      kk_apply_attachment_store_ops(cmd, true);
      mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_FRAGMENT,
                               MTL_STAGE_FRAGMENT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      cs_end(cmd);
      kk_cmd_buffer_dirty_all_gfx(cmd);
      cmd->state.gfx.need_to_start_render_pass = true;
   }

   if (cmd->metal.compute == NULL) {
      cmd->metal.compute = mtl_new_compute_command_encoder(cmd->metal.cmd_buf);
      cmd->metal.compute_gen = mtl_encoder_generation(cmd->metal.compute);
      /* limina: no reset or op counts to give -- upstream's per-command-pool allocators keep
       * none -- so the guard's report names the allocator alone. */
      mtl_encoder_note_allocator(cmd->metal.compute, cmd->metal.allocator, 0u, 0u);
      mtl_compute_set_argument_table(cmd->metal.compute, cmd->argument_table);
      kk_encoder_update_debug(cmd, cmd->metal.compute);

      for (uint i = 0u; i < ARRAY_SIZE(cmd->barrier.needs_consumer_barrier);
           i++) {
         cmd->barrier.needs_consumer_barrier[i] = MTL_STAGE_ALL;
      }

      kk_cmd_flush_pending_barriers(cmd, cmd->metal.compute);
   }

   assert(cmd->barrier.pending.after == 0u);
   assert(cmd->barrier.pending.before == 0u);

   /* limina: the stale-pointer check. If this encoder's address has been re-tenanted since we
    * were handed it, recording into it is exactly the AGX use-before-begin fault -- name it
    * here, in our own code, instead of segfaulting inside the driver several ops later.
    *
    * gen_now == 0 means the table is no longer tracking this address (its slot was evicted), not
    * that anything is wrong; treating that as stale would drop real work. */
   const uint64_t gen_now = mtl_encoder_generation(cmd->metal.compute);
   if (unlikely(cmd->metal.compute_gen != 0 && gen_now != 0 &&
                gen_now != cmd->metal.compute_gen)) {
      /* A stale encoder stays stale until cs_end, and this is the record path -- the dogfood
       * workload calls it millions of times per session, so an unrate-limited line here is a
       * flood. */
      const uint64_t n = p_atomic_fetch_add(&kk_limina_enc_refused_handout, 1);
      if (n < 8 || (n & 4095u) == 0)
         mesa_loge("kk: the compute encoder %p is stale — handed out at generation %" PRIu64
                   ", the address now holds generation %" PRIu64 "; dropping the op rather than "
                   "recording it into someone else's encoder (caller %p, %llu so far)",
                   cmd->metal.compute, cmd->metal.compute_gen, gen_now,
                   __builtin_return_address(0), (unsigned long long)n + 1);
      if (n < 8)
         mtl_encoder_report_incarnation(cmd->metal.compute, "stale handout");
      if (kk_enc_guard_aborts())
         abort();
      return NULL;
   }

   return cmd->metal.compute;
}

static void
end_encoder(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Resolving the counter heap is part of MTL_STAGE_BLIT. */
   if (util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve) > 0u)
      mtl_barrier_after_stages(encoder, kk_enabled_stages(dev), MTL_STAGE_BLIT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   mtl_end_encoding(encoder);
   /* limina: before the retain goes, so the encoder-liveness table cannot lose the race against
    * a new encoder landing on this very address. Render encoders are not in the table, so this
    * is a no-op for them. */
   mtl_encoder_note_released(encoder);
   mtl_release(encoder);

   /* Fold the pending timestamp counter-heap resolves into `cmd_buf` */
   util_dynarray_foreach(&cmd->ts_resolves, struct kk_ts_resolve, r) {
      mtl_command_resolve_counter_heap(cmd->metal.cmd_buf, r->heap, r->index,
                                       1u, r->dst_addr);
   }

   util_dynarray_clear(&cmd->ts_resolves);
}

void
kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
               enum mtl_stages before_stages)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   if (after_stages == 0u || before_stages == 0u)
      return;

   if (cmd->metal.compute) {
      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);

      /* If we emit a producer barrier, we handle the stages of previous
       * encoders there. That way we can hopefully omit the consumer barrier
       * here more often. */
      enum mtl_stages consumer_before_stages =
         (used_stages & after_stages)
            ? (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER)
            : before_stages;
      enum mtl_stages producer_after_stages = (used_stages & after_stages)
                                                 ? after_stages
                                                 : (after_stages & used_stages);

      enum mtl_stages consumer_after_stages = 0u;
      u_foreach_bit(i, (uint32_t)consumer_before_stages) {
         /* Look for stage->stage combinations for which we haven't emitted a
          * consumer barrier in this encoder. */
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         uint index = mtl_stage_to_index(stage);
         consumer_after_stages |=
            after_stages & cmd->barrier.needs_consumer_barrier[index];
         cmd->barrier.needs_consumer_barrier[index] &= ~after_stages;
      }
      if (consumer_after_stages) {
         /* Make work from previous encoders available for commands in this
          * and subsequent encoders. */
         mtl_barrier_after_queue_stages(
            cmd->metal.compute, consumer_after_stages, consumer_before_stages,
            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      if (producer_after_stages) {
         /* Make work from this and previous encoders available for subsequent
          * encoders. */
         mtl_barrier_after_stages(cmd->metal.compute, producer_after_stages,
                                  before_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

         if (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER) {
            /* Make work from this encoder available for future commands in this
             * encoder. */
            mtl_barrier_after_encoder_stages(
               cmd->metal.compute, after_stages & used_stages,
               before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
               MTL_VISIBILITY_OPTION_DEVICE);
         }
      }
   } else {
      /* Don't start a compute encoder for the barrier, let the next encoder
       * flush it using a consumer barrier. */
      cmd->barrier.pending.before |= before_stages;
      cmd->barrier.pending.after |= after_stages;
   }
}

enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages)
{
   /*
    * Vulkan execution dependency chains:
    * There's two pipeline barriers: STAGE A -> STAGE B + STAGE B -> STAGE C
    * STAGE C is guaranteed to wait for STAGE A even if there was never any work
    * that fits STAGE B.
    * Metal doesn't guarantee this and will just drop the barrier if there's no
    * work for a stage. So we need to work around that.
    */

   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   /* Collect all chained stages for the stages we need to wait for */
   enum mtl_stages chained_stages = 0u;
   u_foreach_bit(i, (uint32_t)after_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      uint index = mtl_stage_to_index(stage);
      chained_stages |= cmd->barrier.chained_stages[index];
   }

   /* Add all chained stages to each of the stage we delay */
   u_foreach_bit(i, (uint32_t)before_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      uint index = mtl_stage_to_index(stage);
      cmd->barrier.chained_stages[index] |=
         (after_stages | chained_stages) & ~stage;
   }
   return chained_stages;
}

static void
flush_post_render_writes(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   if (!util_dynarray_num_elements(&cmd->post_render_writes,
                                   struct libkk_imm_write))
      return;

   cmd->barrier.pending.after |=
      MTL_STAGES_ALL_RENDER_ENCODER & kk_enabled_stages(dev);
   cmd->barrier.pending.before |= MTL_STAGE_DISPATCH;

   util_dynarray_foreach(&cmd->post_render_writes, struct libkk_imm_write, w) {
      libkk_write_u32(cmd, kk_grid_1d(1), true, (uint64_t)w->address, w->value);
   }

   util_dynarray_clear(&cmd->post_render_writes);
}

/* limina: one work-ring line per closed encoder; see kk_limina_work.h. Draw and unroll counts
 * belong to the render encoder alone: compute encoders close around it and would otherwise claim
 * its pass's draws. */
static void
kk_limina_note_encoder_closed(struct kk_cmd_buffer *cmd, const char *what, bool render)
{
   uint64_t seq =
      render ? kk_limina_work_record("%s draws=%u unroll=%u", what[0] ? what : "(unnamed)",
                                     cmd->limina_draws, cmd->limina_unrolls)
             : kk_limina_work_record("%s", what);
   if (cmd->work_seq_hi == 0u)
      cmd->work_seq_lo = seq;
   cmd->work_seq_hi = seq + 1u;
}

void
cs_end(struct kk_cmd_buffer *cmd)
{
   assert(cmd);

   /* Render first as it may open a compute encoder for post render writes. */
   if (cmd->metal.render) {
      end_encoder(cmd, cmd->metal.render);
      cmd->metal.render = NULL;
      kk_limina_note_encoder_closed(cmd, cmd->metal.render_what, true);
      /* A render encoder opened by a path that does not set a label would otherwise inherit
       * this one's and lie about what it held. */
      cmd->metal.render_what[0] = '\0';

      /* The stage map is only valid for the current render encoder */
      util_dynarray_clear(&cmd->ts_stage_map);
      flush_post_render_writes(cmd);
   }

   if (cmd->metal.compute) {
      /* limina: check the address is still ours BEFORE ending it. Closing a re-tenanted address
       * is worse than recording into one: mtl_end_encoding ends somebody else's live encoder and
       * mtl_release drops a retain they still hold, so their object dies under them and their
       * next dispatch lands on a freed or freshly re-inited context -- which is the very state
       * the AGX fault shows. Skip both and let the new owner keep its encoder. */
      const uint64_t stop_gen = mtl_encoder_generation(cmd->metal.compute);
      if (unlikely(cmd->metal.compute_gen != 0 && stop_gen != 0 &&
                   stop_gen != cmd->metal.compute_gen)) {
         const uint64_t n = p_atomic_fetch_add(&kk_limina_enc_refused_close, 1);
         if (n < 8 || (n & 4095u) == 0)
            mesa_loge("kk: refusing to close compute encoder %p — it was ours at generation "
                      "%" PRIu64 " and the address now holds generation %" PRIu64 "; ending "
                      "it would take down its new owner (%llu so far)",
                      cmd->metal.compute, cmd->metal.compute_gen, stop_gen,
                      (unsigned long long)n + 1);
         if (n < 8)
            mtl_encoder_report_incarnation(cmd->metal.compute, "refused close");
         if (kk_enc_guard_aborts())
            abort();
      } else {
         end_encoder(cmd, cmd->metal.compute);
      }
      cmd->metal.compute = NULL;
      cmd->metal.compute_gen = 0;
      kk_limina_note_encoder_closed(cmd, "compute", false);
      kk_limina_guard_report_maybe();
   }
}

void
kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd, uint64_t addr)
{
   mtl_set_address(cmd->argument_table, addr, 0u);
   cmd->state.root_addr = addr;
}

/* Returns true if a render pass split is required. The main cases are:
 * - Texture write -> barrier -> attachment read
 * - Attachment write -> barrier -> texture read
 * - Depth/stencil write -> barrier -> depth/stencil read (Metal limitation)
 *
 * For color attachment write -> barrier -> color attachment read there is no
 * need to split the render pass.
 *
 * TODO_KOSMICKRISP Potential improvement would be to track where the
 * attachments lie in memory and check against the buffers/images provided in
 * the barrier to avoid splitting a render pass that will never overlap the
 * attachment memory. Meaning there was no write to the attachment and therefore
 * no split is needed.
 */
static bool
kk_barrier_requires_encoder_split(struct kk_cmd_buffer *cmd,
                                  const VkDependencyInfo *dep)
{
   const VkAccessFlags2 texture_read_access =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 any_write_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 ds_write_access =
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 storage_write_access =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   const bool has_ds =
      render->depth_att.iview != NULL || render->stencil_att.iview != NULL;

   VkAccessFlags2 src = 0, dst = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      src |= dep->pMemoryBarriers[i].srcAccessMask;
      dst |= dep->pMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      src |= dep->pBufferMemoryBarriers[i].srcAccessMask;
      dst |= dep->pBufferMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      src |= dep->pImageMemoryBarriers[i].srcAccessMask;
      dst |= dep->pImageMemoryBarriers[i].dstAccessMask;
   }

   if (src & any_write_access)
      render->write_available = true;
   if (has_ds && (src & ds_write_access))
      render->ds_write_available = true;
   if (src & storage_write_access)
      render->storage_write_available = true;

   if (render->write_available && (dst & texture_read_access))
      return true;

   return (render->ds_write_available || render->storage_write_available) &&
          (dst & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   enum mtl_stages after_stages = 0u;
   enum mtl_stages before_stages = 0u;
   vk_dependency_info_to_mtl(pDependencyInfo, &after_stages, &before_stages,
                             dev->vk.enabled_features.conditionalRendering);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   after_stages |=
      kk_cmd_add_chained_barrier_stages(cmd, after_stages, before_stages);

   /* TODO_KOSMICKRISP Lighten barriers according to the actual requested
    * barrier. To take advantage of this we need to remove the chaining of
    * encoders. */
   if (cmd->metal.render) {
      after_stages &= MTL_STAGES_ALL_RENDER_ENCODER;
      before_stages &= MTL_STAGES_ALL_RENDER_ENCODER;

      /* Multisample attachments require render pass split always. Then based on
       * the barrier and if we are using depth/stencil or not, we may have to
       * break the render pass. See comment in kk_barrier_requires_encoder_split
       */
      if (cmd->state.gfx.render.samples > 1 ||
          kk_barrier_requires_encoder_split(cmd, pDependencyInfo)) {
         kk_apply_attachment_store_ops(cmd, true);
         mtl_barrier_after_stages(cmd->metal.render,
                                  after_stages | MTL_STAGE_FRAGMENT,
                                  before_stages | MTL_STAGE_FRAGMENT,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         cs_end(cmd);
         cs_start_render(cmd);
      } else {
         /* Metal doesn't require a barrier for framebuffer fetch.
          * So if the barrier was just for that, we can drop it.
          * Metal allows only the pre-raster stages for `afterStages` in
          * an intra-render-encoder barrier. */
         after_stages &= MTL_STAGE_VERTEX | MTL_STAGE_OBJECTS | MTL_STAGE_MESH;
         if (after_stages != 0u) {
            /* Barriers in Vulkan render passes only support stages related to
             * render passes. So we can just use the intra-encoder barrier here.
             */
            mtl_barrier_after_encoder_stages(
               cmd->metal.render, after_stages, before_stages,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
      }
   } else {
      kk_cmd_barrier(cmd, after_stages, before_stages);
   }
}

static void
kk_bind_descriptor_sets(struct kk_descriptor_state *desc,
                        const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   /* From the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   /* Sets past KK_MAX_SETS, dynamic buffers past KK_MAX_DYNAMIC_BUFFERS and
    * offsets past dynamicOffsetCount are invalid usage. Under venus a guest
    * sends them unchecked, so they are dropped here rather than indexed. */
   if (info->firstSet >= KK_MAX_SETS) {
      mesa_loge("kk: binding descriptor set %u, past the %u sets KK holds",
                info->firstSet, KK_MAX_SETS);
      return;
   }
   const uint32_t set_count =
      MIN2(info->descriptorSetCount, KK_MAX_SETS - info->firstSet);

   uint32_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[info->firstSet];

   uint32_t next_dyn_offset = 0;
   for (uint32_t i = 0; i < set_count; ++i) {
      unsigned s = i + info->firstSet;
      VK_FROM_HANDLE(kk_descriptor_set, set, info->pDescriptorSets[i]);

      if (desc->sets[s] != set) {
         if (set != NULL) {
            desc->root.sets[s] = set->addr;
            desc->set_sizes[s] = set->size;
         } else {
            desc->root.sets[s] = 0;
            desc->set_sizes[s] = 0;
         }
         desc->sets[s] = set;

         /* Binding descriptors invalidates push descriptors */
         desc->push_dirty &= ~BITFIELD_BIT(s);
      }

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct kk_descriptor_set_layout *set_layout =
            vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[s]);

         if (set != NULL && set_layout->vk.dynamic_descriptor_count > 0) {
            const uint32_t count = set_layout->vk.dynamic_descriptor_count;
            if (set->layout->vk.dynamic_descriptor_count != count ||
                (uint64_t)dyn_buffer_start + count > KK_MAX_DYNAMIC_BUFFERS ||
                (uint64_t)next_dyn_offset + count > info->dynamicOffsetCount) {
               mesa_loge("kk: set %u's %u dynamic buffers at %u do not fit "
                         "the %u KK holds or the %u offsets given",
                         s, count, dyn_buffer_start, KK_MAX_DYNAMIC_BUFFERS,
                         info->dynamicOffsetCount);
               return;
            }
            for (uint32_t j = 0; j < count; j++) {
               struct kk_buffer_address addr = set->dynamic_buffers[j];
               addr.base_addr += info->pDynamicOffsets[next_dyn_offset + j];
               desc->root.dynamic_buffers[dyn_buffer_start + j] = addr;
            }
            next_dyn_offset += count;
         }

         dyn_buffer_start += set_layout->vk.dynamic_descriptor_count;
      } else {
         assert(set == NULL);
      }
   }

   desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      kk_bind_descriptor_sets(&cmd->state.gfx.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_bind_descriptor_sets(&cmd->state.cs.descriptors,
                              pBindDescriptorSetsInfo);
   }
}

static struct kk_push_descriptor_set *
kk_cmd_push_descriptors(struct kk_cmd_buffer *cmd,
                        struct kk_descriptor_state *desc,
                        struct kk_descriptor_set_layout *set_layout,
                        uint32_t set)
{
   assert(set < KK_MAX_SETS);
   if (unlikely(desc->push[set] == NULL)) {
      size_t size = sizeof(*desc->push[set]);
      desc->push[set] = vk_zalloc(&cmd->vk.pool->alloc, size, 8,
                                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (unlikely(desc->push[set] == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
   }

   /* Pushing descriptors replaces whatever sets are bound */
   desc->push[set]->layout = set_layout;
   desc->push[set]->limina_used_size =
      MAX2(desc->push[set]->limina_used_size,
           set_layout->non_variable_descriptor_buffer_size);
   desc->sets[set] = NULL;
   desc->push_dirty |= BITFIELD_BIT(set);

   return desc->push[set];
}

static void
kk_push_descriptor_set(struct kk_cmd_buffer *cmd,
                       struct kk_descriptor_state *desc,
                       const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   /* info->set indexes pipeline_layout->set_layouts[] and desc->push[], both of
    * KK_MAX_SETS; a set past the layout or that array overruns one or the
    * other. Under venus a guest sends the push unchecked. */
   if (info->set >= KK_MAX_SETS || info->set >= pipeline_layout->set_count ||
       pipeline_layout->set_layouts[info->set] == NULL) {
      mesa_loge("kk: refusing a push to descriptor set %u, past the %u the "
                "pipeline layout holds (max %u)",
                info->set, pipeline_layout->set_count, KK_MAX_SETS);
      return;
   }

   struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   struct kk_push_descriptor_set *push_set =
      kk_cmd_push_descriptors(cmd, desc, set_layout, info->set);
   if (unlikely(push_set == NULL))
      return;

   kk_push_descriptor_set_update(push_set, info->descriptorWriteCount,
                                 info->pDescriptorWrites);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      kk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                             pPushDescriptorSetInfo);
   }
}

static void
kk_push_constants(UNUSED struct kk_cmd_buffer *cmd,
                  struct kk_descriptor_state *desc,
                  const VkPushConstantsInfoKHR *info)
{
   memcpy(desc->root.push + info->offset, info->pValues, info->size);
   desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)
      kk_push_constants(cmd, &cmd->state.gfx.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      kk_push_constants(cmd, &cmd->state.cs.descriptors, pPushConstantsInfo);
}

void
kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.gfx.is_depth_stencil_dynamic &&
       cmd->state.gfx.depth_stencil_state)
      mtl_release(cmd->state.gfx.depth_stencil_state);
   cmd->state.gfx.depth_stencil_state = NULL;
}

static VkResult
kk_cmd_buffer_alloc_bo(struct kk_cmd_buffer *cmd, struct kk_cmd_bo **bo_out)
{
   VkResult result = kk_cmd_pool_alloc_bo(kk_cmd_buffer_pool(cmd), bo_out);
   if (result != VK_SUCCESS)
      return result;

   list_addtail(&(*bo_out)->link, &cmd->uploader.bos);
   return VK_SUCCESS;
}

struct kk_ptr
kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size_B, uint32_t alignment_B)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_uploader *uploader = &cmd->uploader;

   /* Specially handle large allocations owned by the command buffer, e.g. used
    * for statically allocated vertex output buffers with geometry shaders.
    */
   if (size_B > KK_CMD_BO_SIZE) {
      struct kk_bo *buffer = NULL;
      const VkResult result =
         kk_alloc_bo(dev, &cmd->vk.base, size_B, alignment_B, &buffer);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return (struct kk_ptr){0};
      }
      util_dynarray_append(&cmd->large_bos, buffer);

      return (struct kk_ptr){
         .gpu = buffer->gpu,
         .cpu = buffer->cpu,

         .buffer = buffer->map,
         .offset = 0u,
      };
   }

   assert(size_B <= KK_CMD_BO_SIZE);
   assert(alignment_B > 0);

   const uint32_t offset = align(uploader->offset, alignment_B);

   assert(offset <= KK_CMD_BO_SIZE);
   if (uploader->bo != NULL && size_B <= KK_CMD_BO_SIZE - offset) {
      uploader->offset = offset + size_B;

      return (struct kk_ptr){
         .gpu = uploader->bo->gpu + offset,
         .cpu = uploader->bo->cpu + offset,

         .buffer = uploader->bo->map,
         .offset = offset,
      };
   }

   struct kk_cmd_bo *bo;
   const VkResult result = kk_cmd_buffer_alloc_bo(cmd, &bo);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct kk_ptr){0};
   }

   /* Pick whichever of the current upload BO and the new BO will have more
    * room left to be the BO for the next upload.  If our upload size is
    * bigger than the old offset, we're better off burning the whole new
    * upload BO on this one allocation and continuing on the current upload
    * BO.
    */
   if (uploader->bo == NULL || size_B < uploader->offset) {
      uploader->bo = bo->bo;
      uploader->offset = size_B;
   }

   return (struct kk_ptr){
      .gpu = bo->bo->gpu,
      .cpu = bo->bo->cpu,

      .buffer = bo->bo->map,
      .offset = 0u,
   };
}

struct kk_ptr
kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   struct kk_ptr T = kk_pool_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return (struct kk_ptr){0};

   memcpy(T.cpu, data, size);
   return T;
}

uint64_t
kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);
   struct kk_root_descriptor_table *root = &desc->root;
   struct kk_ptr root_ptr = kk_pool_alloc(cmd, sizeof(*root), 8u);
   if (unlikely(!root_ptr.gpu))
      return 0u;

   root->addr = root_ptr.gpu;

   memcpy(root_ptr.cpu, root, sizeof(*root));
   desc->root_dirty = false;

   return root_ptr.gpu;
}

void
kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                     struct kk_descriptor_state *desc)
{
   u_foreach_bit(set_idx, desc->push_dirty) {
      struct kk_push_descriptor_set *push_set = desc->push[set_idx];

      /* limina: upload only the bytes the set actually uses instead of the full
       * KK_PUSH_DESCRIPTOR_SET_SIZE (2 KiB). Zink pushes descriptors per draw,
       * so this directly scales the upload-pool burn rate (and BO/residency
       * churn). Matches regular descriptor sets, which already size by the
       * layout. Was LIMINA_KK_SLIMPUSH, default-ON since round 19 and
       * unconditional since 2026-08-14.
       *
       * Size by the per-set high-water mark, NOT the latest push's layout:
       * retained bindings from earlier (larger-layout) pushes must stay in the
       * upload. Latest-layout sizing truncated them — visible as
       * flickering/transparent frames in glmark2 texture/shading/effect2d
       * (round 19 regression, caught by eyeball). */
      const uint32_t latest_layout_size =
         push_set->layout->non_variable_descriptor_buffer_size;
      static int limina_stats = -1;
      if (limina_stats < 0)
         limina_stats = getenv("LIMINA_KK_STATS") != NULL;
      if (limina_stats && push_set->limina_used_size > latest_layout_size) {
         static int truncs = 0;
         if (truncs++ % 1000 == 0)
            fprintf(stderr,
                    "[LIMINA-KK-SLIMPUSH] retained-binding carry: used=%u > "
                    "latest-layout=%u (x%d) — latest-layout sizing would "
                    "truncate\n",
                    push_set->limina_used_size, latest_layout_size, truncs);
      }
      uint32_t size = align(push_set->limina_used_size, KK_MIN_UBO_ALIGNMENT);
      size = CLAMP(size, KK_MIN_UBO_ALIGNMENT, sizeof(push_set->data));
      struct kk_ptr push_gpu =
         kk_pool_upload(cmd, push_set->data, size, KK_MIN_UBO_ALIGNMENT);
      if (unlikely(!push_gpu.gpu))
         return;

      desc->root.sets[set_idx] = push_gpu.gpu;
      desc->set_sizes[set_idx] = size;
   }

   desc->root_dirty = true;
   desc->push_dirty = 0;
}

void
kk_dispatch_grid(mtl_compute_encoder *encoder, struct kk_grid grid,
                 struct mtl_size local_size)
{
   switch (grid.mode) {
   case KK_GRID_DIRECT:
      mtl_dispatch_threads(encoder, grid.size, local_size);
      break;
   case KK_GRID_INDIRECT:
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, grid.addr,
                                                     local_size);
      break;
   case KK_GRID_INDIRECT_THREADS:
      mtl_dispatch_threadgroups_with_indirect_buffer(
         encoder, grid.addr + 3u * sizeof(uint32_t), local_size);
      break;
   }
}

void
kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                    bool pre_gfx, enum libkk_program idx, void *data,
                    size_t data_size)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_precompiled_shader *prog = &dev->precompiled_cache.shaders[idx];

   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   struct kk_ptr data_gpu = kk_pool_upload(cmd, data, data_size, 8u);
   if (unlikely(!data_gpu.gpu))
      return;

   mtl_set_address(cmd->argument_table, data_gpu.gpu, 0u);
   mtl_compute_set_pipeline_state(encoder, prog->pipeline);

   struct mtl_size local_size = {
      .x = prog->info.workgroup_size[0],
      .y = prog->info.workgroup_size[1],
      .z = prog->info.workgroup_size[2],
   };

   kk_dispatch_grid(encoder, grid, local_size);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);

   /* Rebind the existing root. */
   mtl_set_address(cmd->argument_table, cmd->state.root_addr, 0u);
}

void
kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write)
{
   /* If we are mid render, queue the write for when we are done */
   if (cmd->metal.render)
      util_dynarray_append(&cmd->post_render_writes, write);
   else
      libkk_write_u32(cmd, kk_grid_1d(1), true, write.address, write.value);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR
                                     *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);

   struct kk_descriptor_state *desc =
      kk_get_descriptors_state(cmd, template->bind_point);

   /* The set index indexes pipeline_layout->set_layouts[] and desc->push[],
    * both of KK_MAX_SETS; bound it as the plain push does. */
   const uint32_t set = pPushDescriptorSetWithTemplateInfo->set;
   if (set >= KK_MAX_SETS || set >= pipeline_layout->set_count ||
       pipeline_layout->set_layouts[set] == NULL) {
      mesa_loge(
         "kk: refusing a template push to descriptor set %u, past the %u "
         "the pipeline layout holds (max %u)",
         set, pipeline_layout->set_count, KK_MAX_SETS);
      return;
   }

   struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[set]);
   struct kk_push_descriptor_set *push_set =
      kk_cmd_push_descriptors(cmd, desc, set_layout, set);
   if (unlikely(push_set == NULL))
      return;

   kk_push_descriptor_set_update_template(
      push_set, set_layout, template,
      pPushDescriptorSetWithTemplateInfo->pData);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginConditionalRendering2EXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.address =
      pConditionalRenderingBegin->addressRange.address;
   cmd->state.cond_render.inverted = pConditionalRenderingBegin->flags &
                                     VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
   cmd->state.cond_render.enabled = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.enabled = false;
}

static enum mtl_store_action
kk_get_attachment_store_op(const struct kk_attachment *attachment,
                           bool force_store,
                           bool rendering_to_whole_framebuffer,
                           VkImageAspectFlags aspect)
{
   bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
      attachment, rendering_to_whole_framebuffer, aspect);
   force_store |=
      attachment->resolve_mode != VK_RESOLVE_MODE_NONE && !renderpass_resolve;

   force_store |= (attachment->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                   attachment->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                  attachment->store_op == VK_ATTACHMENT_STORE_OP_NONE;

   enum mtl_store_action store_action =
      force_store
         ? MTL_STORE_ACTION_STORE
         : vk_attachment_store_op_to_mtl_store_action(attachment->store_op);

   if (renderpass_resolve) {
      if (store_action == MTL_STORE_ACTION_STORE)
         store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
      else if (store_action == MTL_STORE_ACTION_DONT_CARE)
         store_action = MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   }

   return store_action;
}

void
kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool force_store)
{
   if (!cmd->metal.render)
      return;

   struct kk_rendering_state *render = &cmd->state.gfx.render;
   mtl_render_encoder *encoder = cs_get_render(cmd);

   force_store |= render->force_attachment_store;

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      uint32_t logical_index = cmd->state.gfx.render.color_map[i];

      if (render->color_att[i].iview &&
          logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         enum mtl_store_action store_action = kk_get_attachment_store_op(
            &render->color_att[i], force_store,
            render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_COLOR_BIT);

         mtl_render_set_color_store_action(encoder, store_action,
                                           logical_index);
      }
   }
   enum mtl_store_action depth_store_action = MTL_STORE_ACTION_UNKNOWN;
   enum mtl_store_action stencil_store_action = MTL_STORE_ACTION_UNKNOWN;
   if (render->depth_att.iview) {
      depth_store_action = kk_get_attachment_store_op(
         &render->depth_att, force_store,
         render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_DEPTH_BIT);
   }
   if (render->stencil_att.iview) {
      stencil_store_action = kk_get_attachment_store_op(
         &render->stencil_att, force_store,
         render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_STENCIL_BIT);
   }
   bool ds_resolve_dont_care =
      depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE ||
      stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   bool ds_store = depth_store_action == MTL_STORE_ACTION_STORE ||
                   stencil_store_action == MTL_STORE_ACTION_STORE;
   /* Metal does not allow combining MTL_STORE_ACTION_MULTISAMPLE_RESOLVE
    * (so resolve but don't care about the MS data) for depth/stencil with
    * MTL_STORE_ACTION_STORE for the other one of depth/stencil regardless of
    * whether it's the same texture or different ones. */
   bool ds_force_ms_store = ds_resolve_dont_care && ds_store;

   if (render->depth_att.iview) {
      if (depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
          ds_force_ms_store)
         depth_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

      mtl_render_set_depth_store_action(encoder, depth_store_action);
   }
   if (render->stencil_att.iview) {
      if (stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
          ds_force_ms_store)
         stencil_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

      mtl_render_set_stencil_store_action(encoder, stencil_store_action);
   }
}

bool
kk_attachment_do_renderpass_resolve(const struct kk_attachment *attachment,
                                    bool rendering_to_whole_framebuffer,
                                    VkImageAspectFlags aspect)
{
   if (!rendering_to_whole_framebuffer)
      return false;

   if (attachment->resolve_mode == VK_RESOLVE_MODE_NONE ||
       !attachment->resolve_iview || !attachment->iview)
      return false;

   /* There appears to be a synchronization bug in Metal.
    * Producer barriers do not synchronize depth render pass resolves
    * properly, even when it's STAGE_ALL -> STAGE_ALL.
    * Force meta resolves for depth and stencil for now. */
   if (!(attachment->resolve_iview->vk.aspects & VK_IMAGE_ASPECT_COLOR_BIT))
      return false;

   /* Dynamic rendering doesn't allow different formats but the Mesa Vulkan
    * runtime does it anyway when emulating legacy render passes.
    * Just fall back to meta resolves instead of creating views on the fly. */
   if (attachment->vk_format != attachment->resolve_iview->vk.view_format)
      return false;

   if (attachment->flags &
       VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR)
      return false;

   enum pipe_format p_format = vk_format_to_pipe_format(attachment->vk_format);
   const struct kk_va_format *format_features = kk_get_va_format(p_format);

   if (!format_features->resolve)
      return false;

   /* From the spec:
    * The aspectMask of any image view specified for pDepthAttachment or
    * pStencilAttachment is ignored. Instead, depth attachments are
    * automatically treated as if VK_IMAGE_ASPECT_DEPTH_BIT was specified
    * for their aspect masks, and stencil attachments are automatically
    * treated as if VK_IMAGE_ASPECT_STENCIL_BIT was specified for their
    * aspect masks.
    *
    * That's why we have an extra parameter for what we use the attachment for.
    */

   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MIN_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MAX_BIT;

   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   } else {
      return attachment->resolve_mode == VK_RESOLVE_MODE_AVERAGE_BIT;
   }
}

/* VK_AMD_buffer_marker */
VKAPI_ATTR void VKAPI_CALL
kk_CmdWriteMarkerToMemoryAMD(VkCommandBuffer commandBuffer,
                             const VkMemoryMarkerInfoAMD *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct libkk_imm_write write;

   /* We accept breaking render passes here because this is a debugging tool.
    * Batching writes to execute them at the end of the render pass would defeat
    * the purpose. */
   struct mtl_compute_encoder *enc = cs_get_compute(cmd);

   enum mtl_stages marker_stages = vk_pipeline_stages_to_mtl_stages(
      pInfo->stage, true, dev->vk.enabled_features.conditionalRendering);
   marker_stages |= MTL_STAGE_DISPATCH; // The order between marker writes needs
                                        // to be preserved

   enum mtl_stages used_stages = mtl_compute_used_stages(enc);
   if (used_stages & marker_stages)
      mtl_barrier_after_encoder_stages(
         enc, marker_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
         MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   mtl_barrier_after_queue_stages(enc, marker_stages, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   write.value = pInfo->marker;
   write.address = pInfo->dstRange.address;
   kk_cmd_write(cmd, write);
}

void
kk_cmd_buffer_set_label(struct kk_cmd_buffer *cmd, const char *label)
{
   if (cmd->metal.cmd_buf)
      mtl_command_buffer_set_label(cmd->metal.cmd_buf, label);

   if (cmd->metal.compute)
      mtl_encoder_set_label(cmd->metal.compute, label);

   if (cmd->metal.render)
      mtl_encoder_set_label(cmd->metal.render, label);
}

/* VK_EXT_debug_utils */
VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                              const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);

   vk_common_CmdBeginDebugUtilsLabelEXT(_commandBuffer, pLabelInfo);

   if (cmd->metal.render)
      mtl_encoder_push_debug_group(cmd->metal.render, pLabelInfo->pLabelName);
   else if (cmd->metal.compute)
      mtl_encoder_push_debug_group(cmd->metal.compute, pLabelInfo->pLabelName);
   else
      mtl_command_buffer_push_debug_group(cmd->metal.cmd_buf,
                                          pLabelInfo->pLabelName);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   vk_common_CmdEndDebugUtilsLabelEXT(_commandBuffer);

   if (cmd->metal.render)
      mtl_encoder_pop_debug_group(cmd->metal.render);
   else if (cmd->metal.compute)
      mtl_encoder_pop_debug_group(cmd->metal.compute);
   else
      mtl_command_buffer_pop_debug_group(cmd->metal.cmd_buf);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                               const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (pdev->settings.gpu_capture_enabled &&
       !pdev->settings.gpu_capture_immediately) {
      if (!dev->gpu_capture_active &&
          strcmp(pLabelInfo->pLabelName, "capture-marker,begin_capture") == 0) {
         dev->gpu_capture_active = true;
         mtl_start_gpu_capture(dev->mtl_handle, pdev->settings.gpu_capture_dir);
         return;
      }

      if (dev->gpu_capture_active &&
          strcmp(pLabelInfo->pLabelName, "capture-marker,end_capture") == 0) {
         mtl_stop_gpu_capture();
         dev->gpu_capture_active = false;
         return;
      }
   }

   /* We purposely don't call the common implementation here. It makes
    * debug regions that last until the next vkCmdInsertDebugUtilsLabelEXT()
    * or vkCmdBeginDebugUtilsLabelEXT() call.
    * The Metal debug signpost does not need this, and it interferes
    * with propagating the begin/end debug regions to all of the
    * Metal command buffers and encoders. */
   if (cmd->metal.render)
      mtl_encoder_insert_debug_signpost(cmd->metal.render,
                                        pLabelInfo->pLabelName);

   if (cmd->metal.compute)
      mtl_encoder_insert_debug_signpost(cmd->metal.compute,
                                        pLabelInfo->pLabelName);
}
