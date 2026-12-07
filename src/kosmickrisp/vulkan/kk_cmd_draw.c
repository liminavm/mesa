/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_entrypoints.h"

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_format.h"
#include "kk_image_view.h"
#include "kk_instance.h"
#include "kk_physical_device.h"
#include "kk_query_pool.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "kosmickrisp/libkk/kk_tessellator.h"

#include "poly/geometry.h"
#include "poly/tessellator.h"

#include "vulkan/runtime/vk_render_pass.h"
#include "vulkan/util/vk_format.h"

/* limina: NEVER getenv on a draw path — it takes the environ lock and
 * serializes the thread (leaf samples undercount it badly). Presence-tested
 * opt-in debug knob, cached once. */
static inline bool
kk_limina_rtlog(void)
{
   static int v = -1;
   if (v < 0)
      v = getenv("LIMINA_KK_RTLOG") != NULL;
   return v;
}

static void
kk_cmd_buffer_dirty_render_pass(struct kk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* These depend on color attachment count */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_WRITE_MASKS);

   /* These depend on the depth/stencil format */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE);

   /* This may depend on render targets for ESO */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
}

static void
kk_attachment_init(struct kk_attachment *att,
                   const VkRenderingAttachmentInfo *info)
{
   if (info == NULL || info->imageView == VK_NULL_HANDLE) {
      *att = (struct kk_attachment){
         .iview = NULL,
      };
      return;
   }

   VK_FROM_HANDLE(kk_image_view, iview, info->imageView);
   *att = (struct kk_attachment){
      .flags = vk_get_rendering_attachment_flags(info),
      .vk_format = iview->vk.format,
      .iview = iview,
   };

   if (info->resolveMode != VK_RESOLVE_MODE_NONE) {
      VK_FROM_HANDLE(kk_image_view, res_iview, info->resolveImageView);
      att->resolve_mode = info->resolveMode;
      att->resolve_iview = res_iview;
   }

   att->store_op = info->storeOp;
   att->load_op = info->loadOp;
   att->clear_value = info->clearValue;
}

VKAPI_ATTR void VKAPI_CALL
kk_GetRenderingAreaGranularityKHR(
   VkDevice device, const VkRenderingAreaInfoKHR *pRenderingAreaInfo,
   VkExtent2D *pGranularity)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   *pGranularity = (VkExtent2D){
      .width = pdev->info.rendering_tile_width,
      .height = pdev->info.rendering_tile_height,
   };
}

static void
kk_merge_render_iview(VkExtent2D *extent, struct kk_image_view *iview)
{
   if (iview) {
      /* TODO: is this right for ycbcr? */
      unsigned level = iview->vk.base_mip_level;
      unsigned width = u_minify(iview->vk.image->extent.width, level);
      unsigned height = u_minify(iview->vk.image->extent.height, level);

      extent->width = MAX2(extent->width, width);
      extent->height = MAX2(extent->height, height);
   }
}

static void
kk_clear_common_attachment_description(
   mtl_render_pass_attachment_descriptor *descriptor)
{
   mtl_render_pass_attachment_descriptor_set_texture(descriptor, NULL);
   mtl_render_pass_attachment_descriptor_set_load_action(
      descriptor, MTL_LOAD_ACTION_DONT_CARE);
   mtl_render_pass_attachment_descriptor_set_store_action(
      descriptor, MTL_STORE_ACTION_UNKNOWN);
   mtl_render_pass_attachment_descriptor_set_resolve_texture(descriptor, NULL);
}

static void
kk_fill_common_attachment_description(
   mtl_render_pass_attachment_descriptor *descriptor,
   const struct kk_attachment *info, bool force_attachment_load,
   bool attach_resolve_texture)
{
   const struct kk_image_view *iview = info->iview;
   assert(iview->plane_count ==
          1); /* TODO_KOSMICKRISP Handle multiplanar images? */
   mtl_render_pass_attachment_descriptor_set_texture(
      descriptor, iview->planes[0].mtl_handle_render);
   /* If a view is being used e.g. for format change, it already points to the
    * required slice and level */
   if (!iview->planes[0].render_is_view) {
      mtl_render_pass_attachment_descriptor_set_level(descriptor,
                                                      iview->vk.base_mip_level);
      mtl_render_pass_attachment_descriptor_set_slice(
         descriptor, iview->vk.base_array_layer);
   }

   /* STORE_OP_NONE behaves like DONT_CARE if there are writes
    * (CLEAR or DONT_CARE are writes).
    * If there are no writes, we need to preserve the contents. */
   force_attachment_load |= (info->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                             info->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                            info->store_op == VK_ATTACHMENT_STORE_OP_NONE;

   enum mtl_load_action load_action =
      force_attachment_load
         ? MTL_LOAD_ACTION_LOAD
         : vk_attachment_load_op_to_mtl_load_action(info->load_op);

   mtl_render_pass_attachment_descriptor_set_load_action(descriptor,
                                                         load_action);
   mtl_render_pass_attachment_descriptor_set_store_action(
      descriptor, MTL_STORE_ACTION_UNKNOWN);

   if (attach_resolve_texture) {
      mtl_render_pass_attachment_descriptor_set_resolve_texture(
         descriptor, info->resolve_iview->planes[0].mtl_handle_render);

      if (!info->resolve_iview->planes[0].render_is_view) {
         mtl_render_pass_attachment_descriptor_set_resolve_level(
            descriptor, info->resolve_iview->vk.base_mip_level);
         mtl_render_pass_attachment_descriptor_set_resolve_slice(
            descriptor, info->resolve_iview->vk.base_array_layer);
      }
   }
}

static struct mtl_clear_color
vk_clear_color_value_to_mtl_clear_color(union VkClearColorValue color,
                                        enum pipe_format format)
{
   struct mtl_clear_color value;
   if (util_format_is_pure_sint(format)) {
      value.red = color.int32[0];
      value.green = color.int32[1];
      value.blue = color.int32[2];
      value.alpha = color.int32[3];
   } else if (util_format_is_pure_uint(format)) {
      value.red = color.uint32[0];
      value.green = color.uint32[1];
      value.blue = color.uint32[2];
      value.alpha = color.uint32[3];
   } else {
      value.red = color.float32[0];
      value.green = color.float32[1];
      value.blue = color.float32[2];
      value.alpha = color.float32[3];
   }

   /* Apply swizzle to color since Metal does not allow swizzle for renderable
    * textures, but we need to support that for formats like
    * VK_FORMAT_B4G4R4A4_UNORM_PACK16 */
   const struct kk_va_format *supported_format = kk_get_va_format(format);
   struct mtl_clear_color swizzled_color;
   for (uint32_t i = 0u; i < 4; ++i)
      swizzled_color.channel[supported_format->unswizzle.channels[i]] =
         value.channel[i];

   return swizzled_color;
}

static void
kk_set_color_attachments(mtl_render_pass_descriptor *pass_descriptor,
                         struct kk_rendering_state *render,
                         const struct vk_dynamic_graphics_state *dyn,
                         bool force_attachment_load,
                         bool rendering_to_whole_framebuffer)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(render->color_att); i++) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor, i);
      kk_clear_common_attachment_description(attachment_descriptor);
   }
   for (uint32_t i = 0; i < ARRAY_SIZE(render->color_att); i++) {
      struct kk_attachment *color_att = &render->color_att[i];
      const struct kk_image_view *iview = color_att->iview;
      uint8_t logical_index = dyn->cal.color_map[i];
      render->color_map[i] = logical_index;

      if (!iview || logical_index == MESA_VK_ATTACHMENT_UNUSED) {
         continue;
      }
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor,
                                                         logical_index);

      assert(iview->plane_count ==
             1); /* TODO_KOSMICKRISP Handle multiplanar images? */
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = MAX2(render->samples, image->vk.samples);

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         &render->color_att[i], rendering_to_whole_framebuffer,
         VK_IMAGE_ASPECT_COLOR_BIT);

      kk_fill_common_attachment_description(attachment_descriptor, color_att,
                                            force_attachment_load,
                                            renderpass_resolve);

      struct mtl_clear_color clear_color =
         vk_clear_color_value_to_mtl_clear_color(color_att->clear_value.color,
                                                 iview->planes[0].format);
      mtl_render_pass_attachment_descriptor_set_clear_color(
         attachment_descriptor, clear_color);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   struct kk_rendering_state *render = &cmd->state.gfx.render;

   /* limina: renderArea and layerCount come straight from the guest. KK
    * advertises maxFramebufferWidth/Height = 16384 and maxFramebufferLayers =
    * 2048 (kk_physical_device.c); a pass built from values beyond those, or a
    * renderArea whose offset+extent overflows u32, would hand Metal absurd
    * render-target dimensions. Refuse out-of-advertised-range input rather than
    * forward it, matching the bounds KK already enforces at image creation.
    * (No host failure has been observed from this today — Metal bounds the
    * target by the real attachment — so this is defence in depth.) */
   {
      const VkRect2D a = pRenderingInfo->renderArea;
      if (a.extent.width > 16384u || a.extent.height > 16384u ||
          (uint64_t)(uint32_t)a.offset.x + a.extent.width > 16384u ||
          (uint64_t)(uint32_t)a.offset.y + a.extent.height > 16384u ||
          pRenderingInfo->layerCount > 2048u) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_INITIALIZATION_FAILED);
         return;
      }
   }

   memset(render, 0, sizeof(*render));

   render->flags = pRenderingInfo->flags;
   render->area = pRenderingInfo->renderArea;
   render->view_mask = pRenderingInfo->viewMask;
   render->layer_count = pRenderingInfo->layerCount;
   render->samples = 0;
   render->color_att_count = pRenderingInfo->colorAttachmentCount;

   const uint32_t layer_count = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;

   VkExtent2D framebuffer_extent = {.width = 0u, .height = 0u};
   bool does_any_attachment_clear = false;
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      kk_attachment_init(&render->color_att[i],
                         &pRenderingInfo->pColorAttachments[i]);
      kk_merge_render_iview(&framebuffer_extent, render->color_att[i].iview);
      does_any_attachment_clear |=
         (pRenderingInfo->pColorAttachments[i].loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR);
   }
   if (pRenderingInfo->pDepthAttachment)
      does_any_attachment_clear |= (pRenderingInfo->pDepthAttachment->loadOp ==
                                    VK_ATTACHMENT_LOAD_OP_CLEAR);
   if (pRenderingInfo->pStencilAttachment)
      does_any_attachment_clear |=
         (pRenderingInfo->pStencilAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR);

   kk_attachment_init(&render->depth_att, pRenderingInfo->pDepthAttachment);
   kk_attachment_init(&render->stencil_att, pRenderingInfo->pStencilAttachment);
   kk_merge_render_iview(&framebuffer_extent,
                         render->depth_att.iview ?: render->stencil_att.iview);

   const VkRenderingFragmentShadingRateAttachmentInfoKHR *fsr_att_info =
      vk_find_struct_const(pRenderingInfo->pNext,
                           RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR);
   if (fsr_att_info != NULL && fsr_att_info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_image_view, iview, fsr_att_info->imageView);
      render->fsr_att = (struct kk_attachment){
         .vk_format = iview->vk.format,
         .iview = iview,
         .store_op = VK_ATTACHMENT_STORE_OP_NONE,
      };
   }

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);

   kk_cmd_buffer_dirty_render_pass(cmd);
   mtl_render_pass_descriptor *pass_descriptor =
      mtl_new_render_pass_descriptor();

   /* Framebufferless rendering, need to set pass_descriptors
    * renderTargetWidth/Height to non-0 values and defaultRasterSampleCount.
    * However, since the sample count will only be known at first pipeline bind,
    * we need to delay the start of the pass until then since Metal will ignore
    * bound pipeline's sample count. */
   bool no_framebuffer =
      framebuffer_extent.width == 0u && framebuffer_extent.height == 0u;
   if (no_framebuffer) {
      /* limina: Metal requires renderTargetWidth/Height >= 1. An attachment-less
       * pass has no attachment to derive the size from, and the guest can hand us
       * a 0x0 renderArea (seen from gst-plugin-scan's zink GL probes); 0 makes
       * the render command encoder come back nil and the deferred pass start
       * crash. Clamp to >= 1 (a 0-area pass renders nothing anyway). */
      framebuffer_extent.width =
         render->area.extent.width ? render->area.extent.width : 1u;
      framebuffer_extent.height =
         render->area.extent.height ? render->area.extent.height : 1u;
      mtl_render_pass_descriptor_set_render_target_width(
         pass_descriptor, framebuffer_extent.width);
      mtl_render_pass_descriptor_set_render_target_height(
         pass_descriptor, framebuffer_extent.height);
      /* Applications may set maximal extents for attachment-less rendering, for
       * example DXVK. This can cause device loss from exceeding memory limits.
       * We can get around this by ignoring the layer count, without any known
       * impact on the resulting fragment invocations and side effects. */
      mtl_render_pass_descriptor_set_render_target_array_length(pass_descriptor,
                                                                0u);

      mtl_render_pass_descriptor_set_default_raster_sample_count(
         pass_descriptor, 1u);
   } else {
      /* limina: same >= 1 floor as the no_framebuffer branch. A 0-area render pass over real
       * attachments would otherwise ask Metal for a 0-wide render target and get a nil
       * encoder back. */
      mtl_render_pass_descriptor_set_render_target_width(
         pass_descriptor,
         MAX2(render->area.extent.width + render->area.offset.x, 1u));
      mtl_render_pass_descriptor_set_render_target_height(
         pass_descriptor,
         MAX2(render->area.extent.height + render->area.offset.y, 1u));

      /* Render targets are always arrays */
      mtl_render_pass_descriptor_set_render_target_array_length(
         pass_descriptor, layer_count ? layer_count : 1u);
   }

   /* Check if we are rendering to the whole framebuffer. Required to understand
    * if we need to load to avoid clearing all attachment when loading.
    */
   bool is_whole_framebuffer =
      framebuffer_extent.width == render->area.extent.width &&
      framebuffer_extent.height == render->area.extent.height &&
      render->area.offset.x == 0u && render->area.offset.y == 0u &&
      (render->view_mask == 0u ||
       render->view_mask == BITFIELD64_MASK(render->layer_count));

   render->rendering_to_whole_framebuffer = is_whole_framebuffer;

   if (!is_whole_framebuffer) {
      /* Vulkan allows overlapping render passes with the same images as long
       * as their render areas don't overlap.
       * Metal does not.
       * The render pass can also overlap with other work if that's outside
       * the render area so we need a barrier for all stages unfortunately. */
      cmd->barrier.pending.after |= MTL_STAGE_ALL;
      cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
   }

   /* renderTargetWidth/Height doesn't seem to guarantee
    * that the attachments won't get touched outside the area
    * so just checking for offset = 0 doesn't cut it. */
   bool force_attachment_load =
      !is_whole_framebuffer || (render->flags & VK_RENDERING_RESUMING_BIT);

   render->force_attachment_store =
      !is_whole_framebuffer || (render->flags & VK_RENDERING_SUSPENDING_BIT);

   kk_set_color_attachments(pass_descriptor, render, dyn, force_attachment_load,
                            is_whole_framebuffer);

   if (render->depth_att.iview) {
      const struct kk_image_view *iview = render->depth_att.iview;
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = image->vk.samples;

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         &render->depth_att, is_whole_framebuffer, VK_IMAGE_ASPECT_DEPTH_BIT);

      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_depth_attachment(pass_descriptor);
      kk_fill_common_attachment_description(
         attachment_descriptor, &render->depth_att, force_attachment_load,
         renderpass_resolve);

      /* clearValue.depthStencil.depth could have invalid values such as NaN
       * which will trigger a Metal validation error. Ensure we only use this
       * value if the attachment is actually cleared. */
      if (pRenderingInfo->pDepthAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR)
         mtl_render_pass_attachment_descriptor_set_clear_depth(
            attachment_descriptor,
            pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth);

      if (renderpass_resolve)
         mtl_render_pass_attachment_descriptor_set_depth_resolve_filter(
            attachment_descriptor, vk_resolve_mode_to_mtl_depth_resolve_filter(
                                      render->depth_att.resolve_mode));
   }
   if (render->stencil_att.iview) {
      const struct kk_image_view *iview = render->stencil_att.iview;
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = image->vk.samples;

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         &render->stencil_att, is_whole_framebuffer,
         VK_IMAGE_ASPECT_STENCIL_BIT);

      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_stencil_attachment(pass_descriptor);
      kk_fill_common_attachment_description(
         attachment_descriptor, &render->stencil_att, force_attachment_load,
         renderpass_resolve);
      mtl_render_pass_attachment_descriptor_set_clear_stencil(
         attachment_descriptor,
         pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil);

      if (renderpass_resolve)
         mtl_render_pass_attachment_descriptor_set_stencil_resolve_filter(
            attachment_descriptor,
            vk_resolve_mode_to_mtl_stencil_resolve_filter(
               render->stencil_att.resolve_mode));
   }

   /* Set global visibility buffer */
   mtl_render_pass_descriptor_set_visibility_buffer(
      pass_descriptor, dev->occlusion_queries.bo->map);

   // TODO_KOSMICKRISP Fragment shading rate support goes here if Metal supports
   // it

   /* Rendering with no attachments requires pushing the start of the render
    * pass to first pipeline binding to know sample count. */

   /* limina: "attachment-less" has to be judged on what actually landed on the
    * Metal descriptor, not on whether the Vulkan iviews had an extent. A colour
    * attachment with a valid iview contributes to framebuffer_extent but is
    * SKIPPED by kk_set_color_attachments when the dynamic location map marks it
    * MESA_VK_ATTACHMENT_UNUSED -- so the descriptor can come out with zero
    * attachments while no_framebuffer is false. Starting such a pass leaves
    * defaultRasterSampleCount at 0, and AGX then aborts the entire process from
    * inside the Metal compiler (AGCLLVMBackgroundObjectFragmentShader ->
    * "bitcode_url is NULL ... extension 'ds'"), which no client can catch. Metal
    * API validation names it outright: "no sampleCount for color and raster
    * available, either set defaultColorSampleCount or set
    * defaultRasterSampleCount or set appropriate attachments".
    *
    * render->samples is raised only by attachments that were really used, so
    * samples == 0 here is exactly that condition. Defer to first pipeline bind
    * like the no_framebuffer path does, which yields the true sample count
    * rather than a guessed 1.
    *
    * Standalone Metal reproducer: spikes/agx-compiler-abort/mtlrp-min.m. */
   const bool no_attachments = render->samples == 0u;

   cmd->state.gfx.render_pass_descriptor = pass_descriptor;
   if (!no_framebuffer && !no_attachments)
      cs_start_render(cmd);

   /* Store descriptor in case we need to restart the pass at pipeline barrier,
    * but force loads.
    *
    * Address the descriptor by the MAPPED slot, as kk_set_color_attachments and
    * kk_apply_attachment_store_ops both do. dyn->cal.color_map may permute or retire attachments
    * (VK_KHR_dynamic_rendering_local_read), and indexing by the raw attachment index instead
    * wrote LOAD to a slot the pass does not use while the real target kept the CLEAR or
    * DONT_CARE it was created with -- so a restarted pass discarded everything drawn before the
    * restart and kept everything after. An attachment the map retires has no slot to force. */
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      const struct kk_image_view *iview = render->color_att[i].iview;
      uint8_t logical_index = render->color_map[i];
      if (!iview || logical_index == MESA_VK_ATTACHMENT_UNUSED)
         continue;
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor,
                                                         logical_index);
      mtl_render_pass_attachment_descriptor_set_load_action(
         attachment_descriptor, MTL_LOAD_ACTION_LOAD);
   }
   if (render->depth_att.iview) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_depth_attachment(pass_descriptor);
      mtl_render_pass_attachment_descriptor_set_load_action(
         attachment_descriptor, MTL_LOAD_ACTION_LOAD);
   }
   if (render->stencil_att.iview) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_stencil_attachment(pass_descriptor);
      mtl_render_pass_attachment_descriptor_set_load_action(
         attachment_descriptor, MTL_LOAD_ACTION_LOAD);
   }
   cmd->state.gfx.need_to_start_render_pass = no_framebuffer || no_attachments;

   kk_cmd_buffer_dirty_all_gfx(cmd);

   if (render->flags & VK_RENDERING_RESUMING_BIT)
      return;

   /* Clear attachments if we forced a load and there's a clear */
   if (!force_attachment_load || !does_any_attachment_clear)
      return;

   uint32_t clear_count = 0;
   VkClearAttachment clear_att[KK_MAX_RTS + 1];
   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *att_info =
         &pRenderingInfo->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE ||
          att_info->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;

      clear_att[clear_count++] = (VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = i,
         .clearValue = att_info->clearValue,
      };
   }

   clear_att[clear_count] = (VkClearAttachment){
      .aspectMask = 0,
   };
   if (pRenderingInfo->pDepthAttachment != NULL &&
       pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE &&
       pRenderingInfo->pDepthAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT;
      clear_att[clear_count].clearValue.depthStencil.depth =
         pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth;
   }
   if (pRenderingInfo->pStencilAttachment != NULL &&
       pRenderingInfo->pStencilAttachment->imageView != VK_NULL_HANDLE &&
       pRenderingInfo->pStencilAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
      clear_att[clear_count].clearValue.depthStencil.stencil =
         pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil;
   }
   if (clear_att[clear_count].aspectMask != 0)
      clear_count++;

   if (clear_count > 0) {
      const VkClearRect clear_rect = {
         .rect = render->area,
         .baseArrayLayer = 0,
         .layerCount = render->view_mask ? 1 : render->layer_count,
      };

      kk_CmdClearAttachments(kk_cmd_buffer_to_handle(cmd), clear_count,
                             clear_att, 1, &clear_rect);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndRendering2KHR(VkCommandBuffer commandBuffer,
                       UNUSED const VkRenderingEndInfoKHR *pRenderingEndInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   bool need_meta_resolve = false;

   /* Translate render state back to VK for meta */
   VkRenderingAttachmentInfo vk_color_att[KK_MAX_RTS];
   VkRenderingAttachmentFlagsInfoKHR vk_color_att_flags[KK_MAX_RTS];
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      bool attachment_meta_resolve =
         render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE &&
         !kk_attachment_do_renderpass_resolve(
            &render->color_att[i], render->rendering_to_whole_framebuffer,
            VK_IMAGE_ASPECT_COLOR_BIT);
      need_meta_resolve |= attachment_meta_resolve;

      vk_color_att_flags[i] = (VkRenderingAttachmentFlagsInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = render->color_att[i].flags,
      };
      vk_color_att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = &vk_color_att_flags[i],
         .imageView = kk_image_view_to_handle(render->color_att[i].iview),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .resolveMode = attachment_meta_resolve
                           ? render->color_att[i].resolve_mode
                           : VK_RESOLVE_MODE_NONE,
         .resolveImageView =
            attachment_meta_resolve
               ? kk_image_view_to_handle(render->color_att[i].resolve_iview)
               : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
   }

   bool depth_meta_resolve =
      render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
      !kk_attachment_do_renderpass_resolve(
         &render->depth_att, render->rendering_to_whole_framebuffer,
         VK_IMAGE_ASPECT_DEPTH_BIT);
   need_meta_resolve |= depth_meta_resolve;

   const VkRenderingAttachmentFlagsInfoKHR vk_depth_att_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->depth_att.flags,
   };
   const VkRenderingAttachmentInfo vk_depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_depth_att_flags,
      .imageView = kk_image_view_to_handle(render->depth_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = depth_meta_resolve ? render->depth_att.resolve_mode
                                        : VK_RESOLVE_MODE_NONE,
      .resolveImageView =
         depth_meta_resolve
            ? kk_image_view_to_handle(render->depth_att.resolve_iview)
            : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };

   bool stencil_meta_resolve =
      render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
      !kk_attachment_do_renderpass_resolve(
         &render->stencil_att, render->rendering_to_whole_framebuffer,
         VK_IMAGE_ASPECT_STENCIL_BIT);
   need_meta_resolve |= stencil_meta_resolve;

   const VkRenderingAttachmentFlagsInfoKHR vk_stencil_att_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->stencil_att.flags,
   };
   const VkRenderingAttachmentInfo vk_stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_stencil_att_flags,
      .imageView = kk_image_view_to_handle(render->stencil_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = stencil_meta_resolve ? render->stencil_att.resolve_mode
                                          : VK_RESOLVE_MODE_NONE,
      .resolveImageView =
         stencil_meta_resolve
            ? kk_image_view_to_handle(render->stencil_att.resolve_iview)
            : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };

   const VkRenderingInfo vk_render = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = vk_color_att,
      .pDepthAttachment = &vk_depth_att,
      .pStencilAttachment = &vk_stencil_att,
   };

   kk_apply_attachment_store_ops(cmd, false);

   if (render->flags & VK_RENDERING_SUSPENDING_BIT) {
      /* We assume suspending render passes are at the end of the command buffer
       * so avoid adding pending stages which would force us to create a compute
       * encoder. Hopefully we'll be able to properly support suspend+resume at
       * some point which will make this barrier obsolete. */
      mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_FRAGMENT,
                               MTL_STAGE_FRAGMENT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   /* Clean up previous encoder */
   cs_end(cmd);
   mtl_release(cmd->state.gfx.render_pass_descriptor);
   cmd->state.gfx.render_pass_descriptor = NULL;
   /* limina: an attachment-less pass defers its encoder start (need_to_start_render_pass);
    * if it ended before any draw the flag would otherwise survive here with the descriptor
    * freed, and the next draw would start a pass from NULL. Clear it with the descriptor. */
   cmd->state.gfx.need_to_start_render_pass = false;

   if (render->flags &
       (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT))
      need_meta_resolve = false;

   if (need_meta_resolve ||
       (render->flags & VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT)) {
      cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
      cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
   }

   bool rendering_to_whole_framebuffer = render->rendering_to_whole_framebuffer;
   memset(render, 0, sizeof(*render));

   if (need_meta_resolve) {
      kk_meta_resolve_rendering(cmd, &vk_render);
   }

   if (!rendering_to_whole_framebuffer) {
      /* The render pass could overlap with other work as long as the render
       * area doesn't overlap with read/writes from that work.
       * We need a barrier in Metal. */
      cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
      cmd->barrier.pending.before |= MTL_STAGE_ALL;
   }

   struct kk_instance *instance = kk_physical_device_instance(
      (struct kk_physical_device *)dev->vk.physical);
   if (instance->drirc.misc.sync_render_passes) {
      cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
      cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginCustomResolveEXT(
   VkCommandBuffer commandBuffer,
   UNUSED const VkBeginCustomResolveInfoEXT *pBeginCustomResolveInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_rendering_state *render = &cmd->state.gfx.render;

   VkRenderingAttachmentInfo color_atts[KK_MAX_RTS];
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      color_atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      };

      if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_CUSTOM_BIT_EXT)
         continue;

      struct kk_image_view *iview = render->color_att[i].resolve_iview;

      color_atts[i].imageView = kk_image_view_to_handle(iview);
      color_atts[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingAttachmentInfo depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
   };
   if (render->depth_att.resolve_mode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT) {
      struct kk_image_view *iview = render->depth_att.resolve_iview;

      depth_att.imageView = kk_image_view_to_handle(iview);
      depth_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingAttachmentInfo stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
   };
   if (render->stencil_att.resolve_mode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT) {
      struct kk_image_view *iview = render->stencil_att.resolve_iview;

      stencil_att.imageView = kk_image_view_to_handle(iview);
      stencil_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingInfo rendering_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = VK_RENDERING_LOCAL_READ_CONCURRENT_ACCESS_CONTROL_BIT_KHR,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = color_atts,
      .pDepthAttachment = &depth_att,
      .pStencilAttachment = &stencil_att,
   };

   const VkRenderingEndInfoKHR end_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };

   kk_CmdEndRendering2KHR(commandBuffer, &end_info);
   kk_CmdBeginRendering(commandBuffer, &rendering_info);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindIndexBuffer3KHR(VkCommandBuffer commandBuffer,
                          const VkBindIndexBuffer3InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.gfx.index.gpu.addr = pInfo->addressRange.address;
   cmd->state.gfx.index.gpu.range = pInfo->addressRange.size;
   cmd->state.gfx.index.bytes_per_index =
      vk_index_type_to_bytes(pInfo->indexType);
   vk_cmd_set_index_buffer_type(&cmd->vk, pInfo->indexType);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindVertexBuffers3KHR(VkCommandBuffer commandBuffer,
                            uint32_t firstBinding, uint32_t bindingCount,
                            const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   vk_cmd_set_vertex_binding_strides2(&cmd->vk, firstBinding, bindingCount,
                                      pBindingInfos);

   for (uint32_t i = 0; i < bindingCount; i++) {
      const VkStridedDeviceAddressRangeKHR range =
         pBindingInfos[i].addressRange;
      struct kk_addr_range *vb_range =
         &cmd->state.gfx.vb.addr_range[firstBinding + i];
      vb_range->addr = range.address;
      vb_range->range = range.size;
      cmd->state.gfx.dirty |= KK_DIRTY_VB;
   }
}

static void
kk_flush_vp_state(struct kk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* We always need at least 1 viewport for the hardware. With rasterizer
    * discard the app may not supply any, but we can just program garbage.
    */
   unsigned count = MAX2(dyn->vp.scissor_count, 1);

   /* Need to clamp scissor rectangles to render area, otherwise Metal doesn't
    * like it */
   struct mtl_scissor_rect rects[KK_MAX_VIEWPORTS] = {0};
   VkOffset2D origin = cmd->state.gfx.render.area.offset;
   VkOffset2D end = {.x = origin.x + cmd->state.gfx.render.area.extent.width,
                     .y = origin.y + cmd->state.gfx.render.area.extent.height};
   for (uint32_t i = 0; i < dyn->vp.scissor_count; i++) {
      const VkRect2D *rect = &dyn->vp.scissors[i];

      size_t x0 = CLAMP(rect->offset.x, origin.x, end.x);
      size_t x1 = CLAMP(rect->offset.x + rect->extent.width, origin.x, end.x);
      size_t y0 = CLAMP(rect->offset.y, origin.y, end.y);
      size_t y1 = CLAMP(rect->offset.y + rect->extent.height, origin.y, end.y);
      size_t minx = MIN2(x0, x1);
      size_t miny = MIN2(y0, y1);
      size_t maxx = MAX2(x0, x1);
      size_t maxy = MAX2(y0, y1);
      rects[i].x = minx;
      rects[i].y = miny;
      rects[i].width = maxx - minx;
      rects[i].height = maxy - miny;
   }

   mtl_render_encoder *encoder = cs_get_render(cmd);
   mtl_set_scissor_rects(encoder, rects, count);

   count = MAX2(dyn->vp.viewport_count, 1);

   struct mtl_viewport viewports[KK_MAX_VIEWPORTS] = {0};

   /* NDC in Metal is pointing downwards. Vulkan is pointing upwards. Account
    * for that here */
   for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      viewports[i].originX = vp->x;
      viewports[i].originY = vp->y + vp->height;
      viewports[i].width = vp->width;
      viewports[i].height = -vp->height;

      if (dyn->rs.depth_clamp_enable ||
          vk_rasterization_state_depth_clip_enable(&dyn->rs)) {
         viewports[i].znear = vp->minDepth;
         viewports[i].zfar = vp->maxDepth;
      } else {
         /* When clamp and clip are disabled, we set the viewport Z range to
          * [0, 1] to disable hardware clamping. The viewport transform will be
          * applied in shader */
         viewports[i].znear = 0.f;
         viewports[i].zfar = 1.f;
      }
   }

   mtl_set_viewports(encoder, viewports, count);
}

static inline uint32_t
kk_calculate_vbo_clamp(uint64_t vbuf, uint64_t sink, uint32_t elsize_B,
                       uint32_t size_B, uint32_t stride_B, uint32_t offset_B,
                       uint64_t *vbuf_out)
{
   unsigned subtracted_B = offset_B + elsize_B;

   /* If at least one index is valid, determine the max. Otherwise, direct reads
    * to zero.
    */
   if (size_B >= subtracted_B) {
      *vbuf_out = vbuf + offset_B;

      /* If stride is zero, do not clamp, everything is valid. */
      if (stride_B)
         return ((size_B - subtracted_B) / stride_B);
      else
         return UINT32_MAX;
   } else {
      *vbuf_out = sink;
      return 0;
   }
}

/* The GS output primitive if one is bound, otherwise the input topology */
static enum mesa_prim
kk_rast_prim(struct kk_cmd_buffer *cmd)
{
   struct kk_shader *gs = cmd->state.shaders[MESA_SHADER_GEOMETRY];
   if (gs)
      return gs->info.gs.mode;

   return vk_topology_to_mesa(
      cmd->vk.dynamic_graphics_state.ia.primitive_topology);
}

static void
set_empty_scissor(mtl_render_encoder *enc)
{
   struct mtl_scissor_rect rect = {.x = 0u, .y = 0u, .width = 0u, .height = 0u};
   mtl_set_scissor_rects(enc, &rect, 1);
}

#define IS_DIRTY(bit) BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_##bit)
#define IS_SHADER_DIRTY(bit)                                                   \
   (cmd->state.dirty_shaders & BITFIELD_BIT(MESA_SHADER_##bit))

static bool
kk_flush_sample_locations(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_rendering_state *render = &gfx->render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   bool needs_update = false;

   /* Determine if the user-provided custom sample locations have changed */
   if (IS_DIRTY(MS_SAMPLE_LOCATIONS_ENABLE) || IS_DIRTY(MS_SAMPLE_LOCATIONS)) {
      needs_update |=
         render->sample_locations_enable != dyn->ms.sample_locations_enable;
      render->sample_locations_enable = dyn->ms.sample_locations_enable;

      if (render->sample_locations_enable) {
         struct vk_sample_locations_state *sample_locations =
            dyn->ms.sample_locations;

         uint32_t count = sample_locations->per_pixel *
                          sample_locations->grid_size.width *
                          sample_locations->grid_size.height;
         needs_update |= render->sample_locations_count != count;
         needs_update |= memcmp(render->sample_locations,
                                dyn->ms.sample_locations->locations,
                                count * sizeof(VkSampleLocationEXT)) != 0;

         render->sample_locations_count = count;
         typed_memcpy(render->sample_locations,
                      dyn->ms.sample_locations->locations, count);
      }
   }

   /* Determine if we have switched to or from multisampled bresenham lines */
   if (IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) || IS_DIRTY(RS_LINE_MODE)) {
      bool was_ms_bresenham_lines = render->ms_bresenham_lines;
      render->ms_bresenham_lines =
         u_reduced_prim(vk_topology_to_mesa(dyn->ia.primitive_topology)) ==
            MESA_PRIM_LINES &&
         dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM &&
         render->samples > 1;

      needs_update |= was_ms_bresenham_lines != render->ms_bresenham_lines;
   }

   if (needs_update) {
      if (render->sample_locations_enable) {
         /* Prioritize user-provided sample locations */
         struct mtl_sample_position sample_positions[KK_MAX_SAMPLES];
         for (uint32_t i = 0; i < KK_MAX_SAMPLES; i++) {
            VkSampleLocationEXT sl = render->sample_locations[i];
            sample_positions[i] = (struct mtl_sample_position){
               /* Metal asserts if values are out of range. Vulkan spec says
                * values are clamped, and dynamic state CTS tests hit this */
               .x = CLAMP(sl.x, KK_MIN_SAMPLE_LOCATION, KK_MAX_SAMPLE_LOCATION),
               .y = CLAMP(sl.y, KK_MIN_SAMPLE_LOCATION, KK_MAX_SAMPLE_LOCATION),
            };
         }

         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, sample_positions,
            render->sample_locations_count);
      } else if (render->ms_bresenham_lines) {
         /* For default sample locations with bresenham lines, set all to center
          * to provide correct rasterization */
         static const struct mtl_sample_position center = {0.5f, 0.5f};
         static const struct mtl_sample_position center_all[KK_MAX_SAMPLES] = {
            center, center, center, center, center, center, center, center};
         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, center_all, gfx->render.samples);
      } else {
         /* If custom sample locations are not needed, reset them */
         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, NULL, 0);
      }
   }

   return needs_update;
}

static void
kk_flush_render_pass(struct kk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   bool needs_restart = kk_flush_sample_locations(cmd);
   bool color_attachment_map_changed = false;

   if (IS_DIRTY(COLOR_ATTACHMENT_MAP)) {
      if (memcmp(render->color_map, dyn->cal.color_map,
                 render->color_att_count * sizeof(render->color_map[0])) != 0) {
         assert(cmd->state.gfx.render_pass_descriptor);

         /* Apply the store ops before the new color map is stored. */
         kk_apply_attachment_store_ops(cmd, true);

         kk_set_color_attachments(
            cmd->state.gfx.render_pass_descriptor, render, dyn, true,
            cmd->state.gfx.render.rendering_to_whole_framebuffer);
         needs_restart = true;
         color_attachment_map_changed = true;
      }
   }
   /* If render pass state changes and the pass is currently active, end the
    * current encoder and prepare to restart it */
   bool active_render = cmd->metal.render != NULL;
   if (needs_restart && active_render) {
      if (!color_attachment_map_changed) {
         /* Sample locations changed and color attachment map didn't. */
         kk_apply_attachment_store_ops(cmd, true);
      }

      mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_FRAGMENT,
                               MTL_STAGE_FRAGMENT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      cs_end(cmd);
      kk_cmd_buffer_dirty_all_gfx(cmd);
      cmd->state.gfx.need_to_start_render_pass = true;
   }
}

static void
kk_flush_pipeline(struct kk_cmd_buffer *cmd)
{
   struct kk_device *device = kk_cmd_buffer_device(cmd);
   mtl_render_encoder *enc = cs_get_render(cmd);
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* Depth/stencil state may be dynamic, handle it as part of the pipeline. */
   if (cmd->state.gfx.is_depth_stencil_dynamic &&
       (IS_DIRTY(DS_DEPTH_TEST_ENABLE) | IS_DIRTY(DS_DEPTH_WRITE_ENABLE) |
        IS_DIRTY(DS_DEPTH_COMPARE_OP) | IS_DIRTY(DS_STENCIL_TEST_ENABLE) |
        IS_DIRTY(DS_STENCIL_OP) | IS_DIRTY(DS_STENCIL_COMPARE_MASK) |
        IS_DIRTY(DS_STENCIL_WRITE_MASK))) {
      kk_cmd_release_dynamic_ds_state(cmd);

      bool has_depth = dyn->rp.attachments & MESA_VK_RP_ATTACHMENT_DEPTH_BIT;
      bool has_stencil =
         dyn->rp.attachments & MESA_VK_RP_ATTACHMENT_STENCIL_BIT;
      gfx->depth_stencil_state = kk_compile_depth_stencil_state(
         device, &dyn->ds, has_depth, has_stencil);
      mtl_set_depth_stencil_state(enc, gfx->depth_stencil_state);
   }

   if (IS_SHADER_DIRTY(VERTEX)) {
      struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
      mtl_render_set_pipeline_state(enc, vs->pipeline.gfx.render);
      if (gfx->depth_stencil_state)
         mtl_set_depth_stencil_state(enc, gfx->depth_stencil_state);
   }

   /* Merge tess info before GS construction since that depends on
    * gfx->tess.prim
    */
   if ((IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL)) &&
       cmd->state.shaders[MESA_SHADER_TESS_CTRL]) {
      struct kk_shader *tesc = cmd->state.shaders[MESA_SHADER_TESS_CTRL];
      struct kk_shader *tese = cmd->state.shaders[MESA_SHADER_TESS_EVAL];

      gfx->tess.info =
         kk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (gfx->tess.info.points) {
         gfx->tess.prim = MESA_PRIM_POINTS;
      } else if (gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES) {
         gfx->tess.prim = MESA_PRIM_LINES;
      } else {
         gfx->tess.prim = MESA_PRIM_TRIANGLES;
      }
   }
}

/* Largest fan the static index buffer serves. uint16 indices, and the largest index it holds is
 * KK_FAN_MAX_VERTICES - 1, which stays clear of 0xFFFF: Metal always restarts on that index. */
#define KK_FAN_MAX_VERTICES 65535u

static void
kk_init_fan_indices(const void *data)
{
   struct kk_device *dev = (struct kk_device *)data;
   const uint32_t tris = KK_FAN_MAX_VERTICES - 2u;

   if (kk_alloc_bo(dev, &dev->vk.base, 2u * tris * 3u * sizeof(uint16_t), 0,
                   &dev->fan_indices) != VK_SUCCESS) {
      dev->fan_indices = NULL;
      return;
   }

   /* Two lists, in the orders kk_unroll_geometry produces, so both paths rasterise a fan
    * identically. Metal provokes from a triangle's first vertex. The first half is Vulkan's
    * (i + 1, i + 2, 0) for the first-vertex convention. The second is GL's (0, i + 1, i + 2)
    * for the last-vertex convention, rotated to (i + 2, 0, i + 1) so the provoking vertex
    * leads and the winding is kept. */
   uint16_t *idx = dev->fan_indices->cpu;
   uint16_t *last = idx + 3u * tris;
   for (uint32_t i = 0; i < tris; i++) {
      idx[3u * i + 0u] = i + 1u;
      idx[3u * i + 1u] = i + 2u;
      idx[3u * i + 2u] = 0u;
      last[3u * i + 0u] = i + 2u;
      last[3u * i + 1u] = 0u;
      last[3u * i + 2u] = i + 1u;
   }
}

static void
kk_init_heap(const void *data)
{
   struct kk_cmd_buffer *cmd = (struct kk_cmd_buffer *)data;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   size_t size = 128 * 1024 * 1024;
   kk_alloc_bo(dev, &dev->vk.base, size, 0, &dev->heap);

   struct poly_heap *map = (struct poly_heap *)dev->heap->cpu;

   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   *map = (struct poly_heap){
      .base = dev->heap->gpu + sizeof(struct poly_heap),
      .size = size - sizeof(struct poly_heap),
   };
}

static uint64_t
kk_heap(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   util_call_once_data(&dev->heap_init_once, kk_init_heap, cmd);

   /* We need to free all allocations after each command buffer execution */
   if (!cmd->uses_heap) {
      /* Wait for the stages that use the heap in other command buffers. */
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);
      mtl_barrier_after_queue_stages(enc, MTL_STAGE_DISPATCH | MTL_STAGE_VERTEX,
                                     MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
      if (used_stages & MTL_STAGE_DISPATCH)
         mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      uint64_t addr = dev->heap->gpu;

      /* Zeroing the allocated index frees everything. Force compute encoder
       * since this path is only taken by tessellation, GS and unroll, which
       * already force a compute encoder break */
      libkk_write_u32(cmd, kk_grid_1d(1), true,
                      addr + offsetof(struct poly_heap, bottom), 0u);

      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      /* Ensure heap is set to 0 before we allocate anything. */
      mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                               MTL_STAGE_DISPATCH | MTL_STAGE_VERTEX,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      cmd->uses_heap = true;
   }

   return dev->heap->gpu;
}

/* GPU-generated indices are allocated from the heap, past its header */
static struct kk_addr_range
kk_heap_indices(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   uint64_t heap = kk_heap(cmd);

   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   return (struct kk_addr_range){
      .addr = heap + sizeof(struct poly_heap),
      .range = dev->heap->size_B - sizeof(struct poly_heap),
   };
}

enum kk_predicate_op : uint16_t {
   /* value > draw_id */
   KK_PREDICATE_GT_DRAW_ID,
   /* value == 0 */
   KK_PREDICATE_EQ_ZERO,
   /* value != 0 */
   KK_PREDICATE_NEQ_ZERO,
};

struct kk_draw_command {
   enum mesa_prim prim;
   /* Mask of stages that need per-draw data uploaded */
   uint32_t upload_mask;
   struct kk_addr_range index_buffer;
   uint32_t restart_index;
   uint8_t index_buffer_el_size_B;
   bool indirect;
   bool indexed;
   bool restart;
   bool flatshade_first;
   uint8_t pad_[3];
   uint32_t predicate_count;
   enum kk_predicate_op predicate_op[2];
   uint32_t draw_count;
   uint64_t predicate_addr[2];

   union {
      struct {
         uint64_t addr;
         uint32_t stride;
      } indirect_command;
      /* These arrays will be >1 when draw_count is >1 as this struct is
       * dynamically allocated. */
      VkDrawIndirectCommand draws[1];
      VkDrawIndexedIndirectCommand indexed_draws[1];
   };
};
static_assert(sizeof(struct kk_draw_command) == 88u, "Packed struct");

struct kk_draw_data {
   /* For non-indirect, 0 is vertex/index count, 1 instance count and 2 first
    * instance */
   struct kk_grid grid;
   struct {
      struct kk_addr_range gpu;
      uint32_t el_size_B;
   } index;
   uint32_t vertex_offset;
   enum mtl_primitive_type primitive_type;
};

static uint64_t
kk_upload_vertex_params(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_data *data)
{
   /* Threadgroup size of indirect-local dispatches */
   const uint32_t wg_size[3] = {KK_POLY_WG_SIZE, 1, 1};

   struct poly_vertex_params params;
   poly_vertex_params_init(&params, 0, wg_size);

   /* XXX: We should deduplicate this logic */
   bool indirect = kk_grid_is_indirect(data->grid);

   if (!indirect)
      poly_vertex_params_set_draw(&params, data->grid.size.x,
                                  data->grid.size.y);

   if (data->index.el_size_B) {
      params.index_buffer = data->index.gpu.addr;
      params.index_buffer_range_el =
         data->index.gpu.range / data->index.el_size_B;
   }

   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   params.outputs = vs->info.outputs_written;

   if (!indirect) {
      uint32_t verts = data->grid.size.x, instances = data->grid.size.y;
      unsigned vb_size =
         poly_tcs_in_size(verts * instances, vs->info.outputs_written);

      /* Allocate if there are any outputs, or use the null sink to trap
       * reads if there aren't. Those reads are undefined but should not
       * fault. Affects:
       *
       *    dEQP-VK.pipeline.monolithic.no_position.explicit_declarations.basic.single_view.v0_g1
       */
      if (vb_size)
         params.output_buffer = kk_pool_alloc(cmd, vb_size, 4).gpu;
      else
         params.output_buffer = 0u;
   }

   cmd->state.gfx.per_draw_data.vertex_outputs = params.outputs;

   return kk_pool_upload(cmd, &params, sizeof(params), 8).gpu;
}

static void
kk_upload_tess_params(struct kk_cmd_buffer *cmd, struct poly_tess_params *out,
                      const struct kk_draw_data *draw)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *tcs = cmd->state.shaders[MESA_SHADER_TESS_CTRL];

   enum poly_tess_partitioning partitioning =
      gfx->tess.info.spacing == TESS_SPACING_EQUAL
         ? POLY_TESS_PARTITIONING_INTEGER
      : gfx->tess.info.spacing == TESS_SPACING_FRACTIONAL_ODD
         ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
         : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;

   struct poly_tess_params args = {
      .heap = kk_heap(cmd),
      .tcs_stride_el = tcs->info.tess.tcs_output_stride / 4,
      .statistic = 0u,
      .input_patch_size = dyn->ts.patch_control_points,
      .output_patch_size = tcs->info.tess.tcs_output_patch_size,
      .tcs_patch_constants = tcs->info.tess.tcs_nr_patch_outputs,
      .tcs_per_vertex_outputs = tcs->info.tess.tcs_per_vertex_outputs,
      .partitioning = partitioning,
      .points_mode = gfx->tess.info.points,
      .isolines = gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES,
   };

   if (!args.points_mode && gfx->tess.info.mode != TESS_PRIMITIVE_ISOLINES) {
      args.ccw = gfx->tess.info.ccw;
      args.ccw ^=
         dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
   }

   uint32_t draw_stride_el = 5;
   size_t draw_stride_B = draw_stride_el * sizeof(uint32_t);

   /* heap is allocated by kk_heap */
   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   args.patch_coord_buffer = dev->heap->gpu + sizeof(struct poly_heap);

   if (!kk_grid_is_indirect(draw->grid)) {
      unsigned in_patches = draw->grid.size.x / args.input_patch_size;
      unsigned unrolled_patches = in_patches * draw->grid.size.y;

      uint32_t alloc = 0;
      uint32_t tcs_out_offs = alloc;
      alloc += unrolled_patches * args.tcs_stride_el * sizeof(uint32_t);

      uint32_t patch_coord_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      uint32_t count_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      /* Single API draw */
      uint32_t draw_offs = alloc;
      alloc += draw_stride_B;

      struct kk_ptr ptr = kk_pool_alloc(cmd, alloc, 4);
      gfx->tess.out_draws_addr = ptr.gpu + draw_offs;
      uint64_t addr = ptr.gpu;
      args.tcs_buffer = addr + tcs_out_offs;
      args.patches_per_instance = in_patches;
      args.coord_allocs = addr + patch_coord_offs;
      args.nr_patches = unrolled_patches;
      args.out_draws = addr + draw_offs;
      args.counts = addr + count_offs;
   } else {
      /* Allocate 3x indirect global+local grids for VS/TCS/tess */
      gfx->tess.indirect_ptr =
         kk_pool_alloc(cmd, KK_GRID_INDIRECT_THREADS_SIZE_B * 3, 4);

      struct kk_ptr ptr = kk_pool_alloc(cmd, draw_stride_B, 4);
      gfx->tess.out_draws_addr = ptr.gpu;
      args.out_draws = ptr.gpu;
   }

   memcpy(out, &args, sizeof(args));
}

static enum mesa_prim
kk_gs_in_prim(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.shaders[MESA_SHADER_TESS_EVAL])
      return cmd->state.gfx.tess.prim;

   return vk_topology_to_mesa(
      cmd->vk.dynamic_graphics_state.ia.primitive_topology);
}

static void
kk_init_gs_sink(const void *data)
{
   struct kk_device *dev = (struct kk_device *)data;
   const uint32_t size_B = 256u;

   if (kk_alloc_bo(dev, &dev->vk.base, size_B, 0, &dev->gs_sink) !=
       VK_SUCCESS) {
      dev->gs_sink = NULL;
      return;
   }
   memset(dev->gs_sink->cpu, 0, size_B);
}

static uint64_t
kk_gs_sink(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   util_call_once_data(&dev->gs_sink_once, kk_init_gs_sink, dev);
   return dev->gs_sink ? dev->gs_sink->gpu : 0u;
}

static uint64_t
kk_zeroed_alloc(struct kk_cmd_buffer *cmd, uint32_t size_B)
{
   struct kk_ptr ptr = kk_pool_alloc(cmd, size_B, 4u);
   if (ptr.cpu)
      memset(ptr.cpu, 0, size_B);
   return ptr.gpu;
}

/* Moves the transform feedback session's append offsets to the GPU, where a
 * geometry shader's pre-GS program advances them, seeded from the offsets the
 * CPU tracked so far. */
static uint64_t
kk_xfb_gpu_offsets(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   if (gfx->xfb.gpu_offsets)
      return gfx->xfb.gpu_offsets;

   struct kk_ptr ptr = kk_pool_alloc(cmd, 4u * sizeof(uint32_t), 4u);
   if (unlikely(!ptr.cpu))
      return 0u;

   uint32_t *offsets = ptr.cpu;
   for (unsigned i = 0; i < 4; i++)
      offsets[i] = (uint32_t)gfx->xfb.buf[i].offset_B;

   gfx->xfb.gpu_offsets = ptr.gpu;
   return ptr.gpu;
}

/* Points poly's transform feedback and query counters at the session's
 * buffers and the active queries' accumulators, or at the sink. */
static void
kk_geometry_params_set_counters(struct kk_cmd_buffer *cmd,
                                struct poly_geometry_params *params)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *gs = cmd->state.shaders[MESA_SHADER_GEOMETRY];

   uint64_t sink = kk_gs_sink(cmd);
   for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; ++i) {
      params->prims_generated_counter[i] = sink;
      params->xfb_prims_generated_counter[i] = sink;
      params->xfb_overflow[i] = sink;
   }
   for (unsigned i = 0; i < POLY_MAX_SO_BUFFERS; ++i) {
      params->xfb_offs_ptrs[i] = sink;
      params->xfb_base_original[i] = sink;
      params->xfb_size[i] = 0u;
   }
   params->xfb_any_overflow = sink;

   /* Active queries get the draw's stream 0 counts, which
    * kk_launch_gs_prerast adds to their accumulators */
   gfx->gs.counts = 0u;
   if (gfx->xfb.pg_pool || gfx->xfb.tf_pool) {
      gfx->gs.counts = kk_zeroed_alloc(cmd, 2u * sizeof(uint32_t));
      if (gfx->gs.counts) {
         params->prims_generated_counter[0] = gfx->gs.counts;
         params->xfb_prims_generated_counter[0] =
            gfx->gs.counts + sizeof(uint32_t);
      }
   }

   if (gfx->xfb.enabled && gs->info.gs.xfb) {
      uint64_t offsets = kk_xfb_gpu_offsets(cmd);
      for (unsigned i = 0; i < POLY_MAX_SO_BUFFERS && offsets; ++i) {
         if (!gfx->xfb.buf[i].gpu_base)
            continue;
         params->xfb_base_original[i] = gfx->xfb.buf[i].gpu_base;
         params->xfb_size[i] = gfx->xfb.buf[i].size;
         params->xfb_offs_ptrs[i] = offsets + i * sizeof(uint32_t);
      }
   }

   /* Without a prefix sum, the count program accumulates one word per
    * count */
   params->count_buffer_stride = gs->info.gs.count_words * 4u;
   if (!gs->info.gs.prefix_sum && params->count_buffer_stride)
      params->count_buffer = kk_zeroed_alloc(cmd, 16u);
}

static uint64_t
kk_upload_geometry_params(struct kk_cmd_buffer *cmd,
                          const struct kk_draw_data *draw, bool restart)
{
   /* The tessellator output always feeds the GS indirectly */
   bool indirect = kk_grid_is_indirect(draw->grid) ||
                   cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *gs = cmd->state.shaders[MESA_SHADER_GEOMETRY];
   enum poly_gs_shape shape = gs->info.gs.shape;
   uint32_t max_indices = gs->info.gs.max_indices;

   enum mesa_prim mode = kk_gs_in_prim(cmd);
   if (restart)
      mode = u_decomposed_prim(mode);

   const uint32_t wg_size[3] = {KK_POLY_WG_SIZE, 1, 1};

   struct poly_geometry_params params;
   poly_geometry_params_init(&params, mode, wg_size);

   /* The rasterization VS carries the provoking vertex's flat outputs under
    * the last-vertex convention (poly_gs_options::emulate_provoking_last) */
   struct kk_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   params.flat_outputs = fs ? fs->info.fs.flat_inputs : 0u;

   kk_geometry_params_set_counters(cmd, &params);

   if (indirect) {
      /* The indirect setup kernel writes the draw and allocates from the
       * heap, including the index buffer */
      if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED)
         gfx->gs.index = kk_heap_indices(cmd);
   } else {
      poly_geometry_params_set_draw(&params, mode, shape, max_indices,
                                    draw->grid.size.x, draw->grid.size.y);

      gfx->gs.index_count = params.draw.index_count;
      gfx->gs.instance_count = params.draw.instance_count;

      /* The indirect setup kernel allocates it from the heap */
      uint32_t counts_B = params.input_primitives * params.count_buffer_stride;
      if (gs->info.gs.prefix_sum && counts_B)
         params.count_buffer = kk_pool_alloc(cmd, counts_B, 4u).gpu;

      if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         uint32_t size_B = gfx->gs.index_count * sizeof(uint32_t);
         params.output_index_buffer = kk_pool_alloc(cmd, size_B, 4).gpu;
         gfx->gs.index.addr = params.output_index_buffer;
         gfx->gs.index.range = size_B;
      }
   }

   if (shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      /* Metal has no 8-bit indices and restarts 16-bit ones at 0xFFFF */
      uint16_t indices[ARRAY_SIZE(gs->info.gs.topology)];
      for (uint32_t i = 0u; i < max_indices; ++i) {
         uint8_t index = gs->info.gs.topology[i];
         indices[i] = index == UINT8_MAX ? UINT16_MAX : index;
      }

      uint32_t size_B = max_indices * sizeof(uint16_t);
      gfx->gs.index.addr = kk_pool_upload(cmd, indices, size_B, 4).gpu;
      gfx->gs.index.range = size_B;
   }

   return kk_pool_upload(cmd, &params, sizeof(params), 8).gpu;
}

static void
kk_flush_dynamic_state(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   mtl_render_encoder *enc = cs_get_render(cmd);

   if (IS_DIRTY(VI_BINDING_STRIDES)) {
      u_foreach_bit(ndx, dyn->vi->bindings_valid) {
         desc->root.draw.buffer_strides[ndx] = dyn->vi_binding_strides[ndx];
      }
      desc->root_dirty = true;
   }

   if (IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE)) {
      if (dyn->rs.rasterizer_discard_enable) {
         set_empty_scissor(enc);
      } else {
         /* Enforce setting the correct scissors */
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
      }
   }

   if (IS_DIRTY(RS_CULL_MODE) || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) ||
       IS_SHADER_DIRTY(GEOMETRY)) {
      /* Only disable rendering if primitive type is culled. */
      gfx->is_cull_front_and_back =
         dyn->rs.cull_mode == VK_CULL_MODE_FRONT_AND_BACK &&
         u_reduced_prim(kk_rast_prim(cmd)) == MESA_PRIM_TRIANGLES;
      if (gfx->is_cull_front_and_back) {
         set_empty_scissor(enc);
      } else {
         mtl_set_cull_mode(enc,
                           vk_front_face_to_mtl_cull_mode(dyn->rs.cull_mode));
         /* Enforce setting the correct scissors */
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
      }
   }

   /* We enable raster discard by setting scissor to size (0, 0) */
   if (!(dyn->rs.rasterizer_discard_enable || gfx->is_cull_front_and_back) &&
       (IS_DIRTY(VP_VIEWPORT_COUNT) || IS_DIRTY(VP_VIEWPORTS) ||
        IS_DIRTY(VP_SCISSOR_COUNT) || IS_DIRTY(VP_SCISSORS) ||
        IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE)))
      kk_flush_vp_state(cmd);

   if (IS_DIRTY(VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE)) {
      desc->root.draw.clip_z_coeff =
         dyn->vp.depth_clip_negative_one_to_one ? 0.5f : 0.0f;
      desc->root_dirty = true;
   }

   if (IS_DIRTY(RS_FRONT_FACE) || IS_DIRTY(TS_DOMAIN_ORIGIN) ||
       IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL)) {
      bool front_face_ccw = dyn->rs.front_face != VK_FRONT_FACE_CLOCKWISE;
      if (cmd->state.shaders[MESA_SHADER_TESS_EVAL]) {
         front_face_ccw ^= gfx->tess.info.ccw;
         front_face_ccw ^=
            dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
      }
      mtl_set_front_face_winding(enc, front_face_ccw
                                         ? MTL_WINDING_COUNTER_CLOCKWISE
                                         : MTL_WINDING_CLOCKWISE);
   }

   if (IS_DIRTY(RS_DEPTH_BIAS_FACTORS) || IS_DIRTY(RS_DEPTH_BIAS_ENABLE)) {
      if (dyn->rs.depth_bias.enable)
         mtl_set_depth_bias(enc, dyn->rs.depth_bias.constant_factor,
                            dyn->rs.depth_bias.slope_factor,
                            dyn->rs.depth_bias.clamp);
      else
         mtl_set_depth_bias(enc, 0.0f, 0.0f, 0.0f);
   }

   if (IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE) ||
       IS_DIRTY(VP_VIEWPORT_COUNT) || IS_DIRTY(VP_VIEWPORTS)) {
      /* Mapping of Vulkan clamp/clip combinations to Metal:
       * - Clamp Off, Clip Off:
       *     Use Metal's clamp mode with the viewport depth range set to [0, 1],
       *     effectively disabling both clip and clamp. Emulate the viewport Z
       *     transform in the vertex shader.
       * - Clamp Off, Clip On:
       *     Exact match to Metal's clip mode.
       * - Clamp On, Clip Off:
       *     Exact match to Metal's clamp mode.
       * - Clamp On, Clip On:
       *     Use Metal's clip mode, and emulate clamp in the fragment shader.
       */
      bool clamp = dyn->rs.depth_clamp_enable;
      bool clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);

      enum mtl_depth_clip_mode mode =
         clip ? MTL_DEPTH_CLIP_MODE_CLIP : MTL_DEPTH_CLIP_MODE_CLAMP;
      mtl_set_depth_clip_mode(enc, mode);

      desc->root.draw.emulate_depth_clamp = clamp && clip;
      desc->root.draw.emulate_viewport_z = !clamp && !clip;
      if (desc->root.draw.emulate_depth_clamp ||
          desc->root.draw.emulate_viewport_z) {
         /* Ensure viewport depth ranges are up to date now, since we are
          * dirtying root anyway. */
         for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
            const VkViewport *vp = &dyn->vp.viewports[i];

            /* These are mutually exclusive. Clamp expects the actual minimum
             * and maximum values, viewport transform supports inverted depth */
            if (desc->root.draw.emulate_depth_clamp) {
               desc->root.draw.viewport_z_range[i * 2] =
                  MIN2(vp->minDepth, vp->maxDepth);
               desc->root.draw.viewport_z_range[i * 2 + 1] =
                  MAX2(vp->minDepth, vp->maxDepth);
            } else {
               desc->root.draw.viewport_z_range[i * 2] = vp->minDepth;
               desc->root.draw.viewport_z_range[i * 2 + 1] = vp->maxDepth;
            }
         }
      }
      desc->root_dirty = true;
   }

   if ((IS_DIRTY(DS_DEPTH_BOUNDS_TEST_ENABLE) ||
        IS_DIRTY(DS_DEPTH_BOUNDS_TEST_BOUNDS)) &&
       kk_gpu_supports_depth_bounds(&pdev->info)) {
      /* Metal does not expose a separate flag for enabling the depth bounds
       * test. Instead, it treats [0, 1] as disabled. */
      bool bounds_enable = dyn->ds.depth.bounds_test.enable;
      float bounds_min = bounds_enable ? dyn->ds.depth.bounds_test.min : 0.0f;
      float bounds_max = bounds_enable ? dyn->ds.depth.bounds_test.max : 1.0f;
      mtl_set_depth_test_bounds(enc, bounds_min, bounds_max);
   }

   if (IS_DIRTY(DS_STENCIL_REFERENCE))
      mtl_set_stencil_references(
         enc, cmd->vk.dynamic_graphics_state.ds.stencil.front.reference,
         cmd->vk.dynamic_graphics_state.ds.stencil.back.reference);

   if (IS_DIRTY(CB_BLEND_CONSTANTS)) {
      static_assert(sizeof(desc->root.draw.blend_constant) ==
                       sizeof(dyn->cb.blend_constants),
                    "common size");

      memcpy(desc->root.draw.blend_constant, dyn->cb.blend_constants,
             sizeof(dyn->cb.blend_constants));
      desc->root_dirty = true;
   }

   if (IS_DIRTY(VI) || IS_DIRTY(VI_BINDINGS_VALID) ||
       IS_DIRTY(VI_BINDING_STRIDES) || gfx->dirty & KK_DIRTY_VB) {
      struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];

      /* limina: format block sizes change only with VI state, not with vertex
       * buffer binds — and VB binds re-enter this branch per draw on real
       * (zink) streams. Cache them so the per-bind path skips the
       * vk_format_to_pipe_format/util_format_description chain. */
      if (IS_DIRTY(VI)) {
         u_foreach_bit(i, dyn->vi->attributes_valid) {
            gfx->attrib_elsize_B[i] = util_format_get_blocksize(
               vk_format_to_pipe_format(dyn->vi->attributes[i].format));
         }
      }

      unsigned slot = 0;
      u_foreach_bit(i, vs->info.vs.attribs_read) {
         if (dyn->vi->attributes_valid & BITFIELD_BIT(i)) {
            struct vk_vertex_attribute_state attr = dyn->vi->attributes[i];
            struct kk_addr_range vb = gfx->vb.addr_range[attr.binding];

            desc->root.draw.attrib_clamps[slot] = kk_calculate_vbo_clamp(
               vb.addr, 0, gfx->attrib_elsize_B[i], vb.range,
               dyn->vi_binding_strides[attr.binding], attr.offset,
               &desc->root.draw.attrib_base[slot]);
            desc->root.draw.buffer_strides[attr.binding] =
               dyn->vi_binding_strides[attr.binding];
         }
         slot++;
      }
      desc->root_dirty = true;
   }

   if (desc->root_dirty)
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

   if (desc->root.addr) {
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);
   }

   if (gfx->dirty & KK_DIRTY_OCCLUSION) {
      mtl_set_visibility_result_mode(enc, gfx->occlusion.mode,
                                     gfx->occlusion.index * sizeof(uint64_t));
   }
}

static void
kk_flush_gfx_state(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_descriptor_state *desc = &gfx->descriptors;

   kk_flush_render_pass(cmd);
   kk_flush_pipeline(cmd);

   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);

   kk_flush_dynamic_state(cmd);

   cmd->state.dirty_shaders = 0u;
   cmd->state.gfx.dirty = 0u;
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
}
#undef IS_SHADER_DIRTY
#undef IS_DIRTY

/* The byte size of `count` draw records of `stride` bytes, for the pool
 * allocations that hold a copy of a draw list. A guest's draw count is not
 * bounded by the 32-bit size kk_pool_alloc takes, so fail rather than wrap.
 */
static bool
kk_draw_list_size(uint32_t count, uint32_t stride, uint32_t *size_B)
{
   uint64_t size = (uint64_t)count * stride;
   if (size > UINT32_MAX)
      return false;
   *size_B = size;
   return true;
}

/* Returns true if the draw was successfully converted. */
static bool
kk_convert_to_indirect_draw(struct kk_cmd_buffer *cmd,
                            struct kk_draw_command *data)
{
   if (data->indirect)
      return true;

   uint32_t draw_stride = data->indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                        : sizeof(VkDrawIndirectCommand);
   uint32_t size_B;
   if (!kk_draw_list_size(data->draw_count, draw_stride, &size_B))
      return false;
   struct kk_ptr indirect_draw =
      kk_pool_upload(cmd, &data->draws[0], size_B, 4u);

   if (unlikely(!indirect_draw.gpu))
      return false;

   data->indirect_command.addr = indirect_draw.gpu;
   data->indirect_command.stride = draw_stride;
   data->indirect = true;

   return true;
}

/* Returns true if the call succeeds. */
static bool
kk_predicate_draws(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   assert(data->predicate_count);

   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   assert((data->indirect_command.stride % sizeof(uint32_t)) == 0 &&
          "stride is not aligned");

   uint32_t out_stride = data->indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                       : sizeof(VkDrawIndirectCommand);
   uint32_t patched_size_B;
   if (!kk_draw_list_size(data->draw_count, out_stride, &patched_size_B))
      return false;
   struct kk_ptr patched = kk_pool_alloc(cmd, patched_size_B, 4u);
   if (unlikely(!patched.gpu))
      return false;

   uint64_t in_addr = data->indirect_command.addr;
   uint32_t out_stride_el = out_stride / sizeof(uint32_t);
   uint32_t in_stride_el = data->indirect_command.stride / sizeof(uint32_t);

   /* TODO_KOSMICKRISP: This can be accomplished more efficiently using device
    * generated commands, constructing an indirect command buffer on the GPU
    * which only contains the commands to run if the condition is true. For the
    * time being, we apply predicates by zeroing out disabled indirect data */
   struct kk_grid grid = kk_grid_1d(data->draw_count);
   for (uint32_t i = 0; i < data->predicate_count; i++) {
      uint64_t addr = data->predicate_addr[i];
      switch (data->predicate_op[i]) {
      case KK_PREDICATE_GT_DRAW_ID:
         libkk_predicate_indirect_gt_draw_id(cmd, grid, true, patched.gpu,
                                             in_addr, addr, out_stride_el,
                                             in_stride_el);
         break;
      case KK_PREDICATE_EQ_ZERO:
         libkk_predicate_indirect_eq_zero(cmd, grid, true, patched.gpu, in_addr,
                                          addr, out_stride_el, in_stride_el);
         break;
      case KK_PREDICATE_NEQ_ZERO:
         libkk_predicate_indirect_neq_zero(cmd, grid, true, patched.gpu,
                                           in_addr, addr, out_stride_el,
                                           in_stride_el);
         break;
      default:
         UNREACHABLE("Unsupported indirect draw predicate");
      }

      if (i == 0) {
         /* Further predicates will operate on previous patched data */
         in_addr = patched.gpu;
         in_stride_el = out_stride_el;
      }

      /* Make the indirect commands visible for future compute work.
       * There will be a future barrier that makes it visible for the vertex
       * stage. */
      mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   data->indirect_command.addr = patched.gpu;
   data->indirect_command.stride = out_stride;
   data->predicate_count = 0;

   return true;
}

/* Points the draw at the 32-bit heap indices an unroll kernel wrote */
static void
kk_set_unrolled_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                     enum mesa_prim prim, uint64_t out_draws)
{
   data->prim = prim;
   data->index_buffer = kk_heap_indices(cmd);
   data->restart_index = UINT32_MAX;
   data->index_buffer_el_size_B = 4u;
   data->indirect = true;
   data->indexed = true;
   data->restart = false;
   data->flatshade_first = true;
   data->indirect_command.addr = out_draws;
   data->indirect_command.stride = sizeof(VkDrawIndexedIndirectCommand);
}

/* Metal provokes from the first vertex. Under the last-vertex convention, an
 * unroll puts each primitive's provoking vertex first, but only when the
 * fragment shader reads flat inputs: a line drawn reversed covers slightly
 * different pixels than the same line drawn directly. */
static bool
kk_emulates_flatshade_last(struct kk_cmd_buffer *cmd,
                           const struct kk_draw_command *data)
{
   struct kk_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   return !data->flatshade_first && fs && fs->info.fs.uses_flat_varyings;
}

/* Unrolling will always be done through indirect rendering, so if this is
 * called from non-indirect calls, we will fake it. */
static bool
kk_unroll_geometry(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   assert((data->indirect_command.stride % sizeof(uint32_t)) == 0 &&
          "stride is not aligned");

   uint32_t out_size_B;
   if (!kk_draw_list_size(data->draw_count,
                          sizeof(VkDrawIndexedIndirectCommand), &out_size_B))
      return false;
   struct kk_ptr out_draws = kk_pool_alloc(cmd, out_size_B, 4u);
   if (unlikely(!out_draws.gpu))
      return false;

   struct libkk_unroll_geometry_args info = {
      .index_buffer = data->index_buffer.addr,
      .heap = kk_heap(cmd),
      .in_draw = data->indirect_command.addr,
      .out_draw = out_draws.gpu,
      .in_draw_stride_el = data->indirect_command.stride / sizeof(uint32_t),
      /* Handle primitive restart disable by forcing index to UINT32_MAX */
      .restart_index = !data->restart ? UINT32_MAX : data->restart_index,
      .index_buffer_size_el =
         data->indexed ? data->index_buffer.range / data->index_buffer_el_size_B
                       : 0u,
      .in_el_size_B = data->index_buffer_el_size_B,
      .out_el_size_B = 4u,
      .flatshade_first = data->flatshade_first,
      .emulate_flatshade_last = kk_emulates_flatshade_last(cmd, data),
      .mode = data->prim,
   };

   libkk_unroll_geometry_struct(cmd, kk_grid_1d(1024 * data->draw_count), true,
                                info);

   cmd->limina_unrolls++;

   kk_set_unrolled_draw(cmd, data, u_decomposed_prim(data->prim),
                        out_draws.gpu);

   /* Intra-encoder barrier in case there's more pre-draw compute work after
    * this. */
   mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   return true;
}

/* Metal has no adjacency topologies, so draws without a GS draw the lines or
 * triangles they rasterize instead. */
static bool
kk_unroll_adjacency(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   struct kk_ptr out_draws = kk_pool_alloc(
      cmd, data->draw_count * sizeof(VkDrawIndexedIndirectCommand), 4u);
   if (unlikely(!out_draws.gpu))
      return false;

   struct libkk_unroll_adjacency_args info = {
      .index_buffer = data->index_buffer.addr,
      .heap = kk_heap(cmd),
      .in_draw = data->indirect_command.addr,
      .out_draw = out_draws.gpu,
      .in_draw_stride_el = data->indirect_command.stride / sizeof(uint32_t),
      .index_buffer_size_el =
         data->indexed ? data->index_buffer.range / data->index_buffer_el_size_B
                       : 0u,
      .in_el_size_B = data->index_buffer_el_size_B,
      .flatshade_first = data->flatshade_first,
      .emulate_flatshade_last = kk_emulates_flatshade_last(cmd, data),
      .mode = data->prim,
   };

   libkk_unroll_adjacency_struct(cmd, kk_grid_1d(1024 * data->draw_count), true,
                                 info);

   kk_set_unrolled_draw(cmd, data, u_reduced_prim(data->prim), out_draws.gpu);

   /* Intra-encoder barrier in case there's more pre-draw compute work after
    * this. */
   mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   return true;
}

static enum mtl_primitive_type
mesa_prim_to_mtl_primitive_type(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return MTL_PRIMITIVE_TYPE_POINT;
   case MESA_PRIM_LINES:
      return MTL_PRIMITIVE_TYPE_LINE;
   case MESA_PRIM_LINE_STRIP:
      return MTL_PRIMITIVE_TYPE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return MTL_PRIMITIVE_TYPE_TRIANGLE;
   case MESA_PRIM_TRIANGLE_STRIP:
      return MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP;
   default:
      UNREACHABLE("Unsupported primitive type");
   }
}

static uint32_t
build_per_draw_upload_mask(struct kk_cmd_buffer *cmd)
{
   uint32_t mask = 0;

   struct kk_shader *vertex = cmd->state.shaders[MESA_SHADER_VERTEX];
   if (vertex && vertex->info.uses_per_draw_data) {
      mask |= BITFIELD_BIT(MESA_SHADER_VERTEX);
   }

   /* Tessellation will always require per draw data to be submitted. */
   struct kk_shader *tese = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   if (tese) {
      mask |= BITFIELD_BIT(MESA_SHADER_TESS_EVAL);
   }

   /* So does a GS */
   if (cmd->state.shaders[MESA_SHADER_GEOMETRY]) {
      mask |= BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   }

   struct kk_shader *fragment = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   if (fragment && fragment->info.uses_per_draw_data) {
      mask |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   }

   return mask;
}

static struct kk_addr_range
kk_sanitize_index_range(struct kk_cmd_buffer *cmd, struct kk_addr_range range)
{
   /* Metal does not support an index buffer address or size of 0. Cache a pool
    * allocation of the maximum index size, filled with 0, and use it to handle
    * these cases. Robustness will handle over-reads.
    *
    * Note that we only need to do this at draw dispatch as our other draw logic
    * for unrolling, tessellation, etc. will properly handle these cases. */
   if (range.addr == 0u || range.range == 0u) {
      struct kk_graphics_state *gfx = &cmd->state.gfx;

      if (!gfx->index.null_addr) {
         struct kk_ptr null_alloc =
            kk_pool_alloc(cmd, sizeof(uint32_t), sizeof(uint32_t));
         *(uint32_t *)null_alloc.cpu = 0u;

         gfx->index.null_addr = null_alloc.gpu;
      }

      range.addr = gfx->index.null_addr;
      range.range = sizeof(uint32_t);
   }

   /* KK_WORKAROUND_12: macOS 26 requires addr + range to be 4 byte aligned due
    * to a known bug where Metal drops the last index if addr + range is not 4
    * byte aligned. The extra bytes will not be read. The issue is not present
    * in macOS 27.
    */
   struct kk_physical_device *pdev =
      kk_device_physical(kk_cmd_buffer_device(cmd));
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(12)))
      range.range = align64(range.addr + range.range, 4u) - range.addr;

   return range;
}

static void
kk_dispatch_draw(struct kk_cmd_buffer *cmd, struct kk_draw_data data)
{
   mtl_render_encoder *enc = cs_get_render(cmd);

   if (kk_grid_is_indirect(data.grid)) {
      if (data.index.el_size_B) {
         struct kk_addr_range index_range =
            kk_sanitize_index_range(cmd, data.index.gpu);
         mtl_draw_indexed_primitives_indirect(
            enc, data.primitive_type,
            index_size_in_bytes_to_mtl_index_type(data.index.el_size_B),
            index_range.addr, index_range.range, data.grid.addr);
      } else {
         mtl_draw_primitives_indirect(enc, data.primitive_type, data.grid.addr);
      }
   } else {
      if (data.index.el_size_B) {
         struct kk_addr_range index_range =
            kk_sanitize_index_range(cmd, data.index.gpu);
         mtl_draw_indexed_primitives(
            enc, data.primitive_type, data.grid.size.x,
            index_size_in_bytes_to_mtl_index_type(data.index.el_size_B),
            index_range.addr, index_range.range, data.grid.size.y,
            data.vertex_offset, data.grid.size.z);
      } else {
         /* Avoid Metal validation error. Empty draws from tessellation will
          * have values set to 0. */
         if (data.grid.size.x != 0 && data.grid.size.y != 0)
            mtl_draw_primitives(enc, data.primitive_type, data.vertex_offset,
                                data.grid.size.x, data.grid.size.y,
                                data.grid.size.z);
      }
   }
}

static bool
requires_unroll_index_promotion(const struct kk_draw_command *data)
{
   if (!data->indexed)
      return false;

   /* uint8_t indices must be promoted since they are not natively supported. */
   if (data->index_buffer_el_size_B == sizeof(uint8_t))
      return true;

   /* For primitive types that support primitive restart, if restart is disabled
    * and the index size is less than uint32_t, we need to make sure to perform
    * unrolling as it automatically promotes the type to uint32_t, preventing
    * valid indices from being treated as restarts. For uint32_t indices with
    * restart disabled, we realistically will never have enough vertices for the
    * restart index to be valid anyway. */
   switch (data->prim) {
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return (!data->restart &&
              data->index_buffer_el_size_B < sizeof(uint32_t));
   default:
      return false;
   }
}

static bool
requires_unroll_robustness(struct kk_cmd_buffer *cmd,
                           const struct kk_draw_command *data)
{
   /* No need for robustness if the draw does not use an index buffer */
   if (!data->indexed)
      return false;

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   /* KK_WORKAROUND_12, KK_WORKAROUND_13 */
   bool workaround_12 =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(12));
   bool workaround_13 =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(13));

   /* Do nothing if both workarounds are disabled */
   if (!workaround_12 && !workaround_13)
      return false;

   /* KK_WORKAROUND_12: Need to handle null descriptor case here as we can't
    * rely on hardware robustness */
   if (workaround_12 &&
       (data->index_buffer.addr == 0u || data->index_buffer.range == 0u))
      return true;

   /* No need to handle robustness if not enabled
    * TODO_KOSMICKRISP: Narrow pipeline robustness to vertex input only */
   if (!dev->vk.enabled_features.robustBufferAccess2 &&
       !dev->vk.enabled_features.pipelineRobustness)
      return false;

   /* Only need to handle case where index buffer is not aligned to 4 bytes.
    * KK_WORKAROUND_12: Need to handle all alignments. */
   if (!workaround_12 && (data->index_buffer.addr & 3u) == 0u &&
       (data->index_buffer.range & 3u) == 0u)
      return false;

   /* We can't tell if the draw over-reads up-front with indirect draws, so we
    * always have to handle it */
   if (data->indirect)
      return true;

   /* For direct draws, we can check now if any over-read the index buffer */
   for (uint32_t i = 0; i < data->draw_count; i++) {
      const VkDrawIndexedIndirectCommand *draw = &data->indexed_draws[i];
      if ((draw->firstIndex + draw->indexCount) * data->index_buffer_el_size_B >
          data->index_buffer.range)
         return true;
   }

   return false;
}

static bool
requires_unroll_restart(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_command *data)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (!data->restart || !data->indexed)
      return false;

   /* The adjacency rewrite reads restart-free input */
   if (mesa_prim_has_adjacency(data->prim))
      return true;

   switch (data->prim) {
   case MESA_PRIM_POINTS:
   case MESA_PRIM_LINES:
   case MESA_PRIM_TRIANGLES:
      /* Unroll list restart only if the user requests it, to avoid associated
       * cost otherwise. Some applications unintentionally leave the primitive
       * restart flag enabled while using list primitives without any restarts,
       * and in these cases we can avoid the cost of unroll, even though they
       * are technically against spec. */
      /* limina: WebGL2/GLES3 mandate always-on restart, so zink sets
       * restartEnable on EVERY indexed draw and each list draw pays a full
       * GPU index-unroll even when no restart index is present (the common
       * case; round 17: 16→60fps on the aquarium). Default ON;
       * LIMINA_KK_NOLISTRESTART=0 restores the spec-strict unroll. */
      {
         static int limina_skip = -1;
         if (limina_skip < 0) {
            const char *e = getenv("LIMINA_KK_NOLISTRESTART");
            limina_skip = !e || e[0] != '0';
         }
         if (limina_skip)
            return false;
      }
      return dev->vk.enabled_features.primitiveTopologyListRestart;
   default:
      break;
   }

   /* For topologies that natively support restart, unroll if unusual primitive
    * restart index is set by user */
   uint32_t default_idx = BITFIELD_RANGE(0, data->index_buffer_el_size_B * 8);
   return data->restart_index != default_idx;
}

static bool
requires_unroll_flatshade(struct kk_cmd_buffer *cmd,
                          struct kk_draw_command *data)
{
   /* If the last vertex is provoking and the fragment shader uses flat inputs,
    * we need to unroll to correct the vertex order */
   return kk_emulates_flatshade_last(cmd, data);
}

static bool
requires_unroll(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   /* No need to unroll for tessellation. Robustness is handled by tessellator,
    * restart is not supported for patch lists, and flat-shading does not have a
    * well-defined vertex used when tessellating. A GS reads any index size and
    * topology through poly's bounds-checked input assembly, and
    * kk_draw_without_restart unrolls restart before it runs. */
   bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   bool geom = cmd->state.shaders[MESA_SHADER_GEOMETRY];
   if (tess || geom)
      return false;

   /* Metal does not support triangle fans */
   if (data->prim == MESA_PRIM_TRIANGLE_FAN)
      return true;

   /* Check for remaining unroll conditions */
   return requires_unroll_index_promotion(data) ||
          requires_unroll_robustness(cmd, data) ||
          requires_unroll_restart(cmd, data) ||
          requires_unroll_flatshade(cmd, data);
}

static uint64_t
upload_base_vertex(struct kk_cmd_buffer *cmd, const struct kk_draw_data *data)
{
   if (kk_grid_is_indirect(data->grid)) {
      uint64_t first_vertex_offset =
         data->index.el_size_B
            ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
            : offsetof(VkDrawIndirectCommand, firstVertex);
      return data->grid.addr + first_vertex_offset;
   } else {
      return kk_pool_upload(cmd, &data->vertex_offset,
                            sizeof(data->vertex_offset), 4u)
         .gpu;
   }
}

static uint64_t
upload_base_instance(struct kk_cmd_buffer *cmd, const struct kk_draw_data *data)
{
   if (kk_grid_is_indirect(data->grid)) {
      uint64_t base_instance_offset =
         data->index.el_size_B
            ? offsetof(VkDrawIndexedIndirectCommand, firstInstance)
            : offsetof(VkDrawIndirectCommand, firstInstance);
      return data->grid.addr + base_instance_offset;
   } else {
      return kk_pool_upload(cmd, &data->grid.size.z, sizeof(data->grid.size.z),
                            4u)
         .gpu;
   }
}

/* Prepares emulation data for stages like tessellation. It also upload system
 * values not present in Metal such as drawID. gs_restart is set when a GS draw
 * unrolls primitive restart. */
static void
kk_upload_per_draw_data(struct kk_cmd_buffer *cmd, uint32_t upload_mask,
                        uint32_t draw_id, const struct kk_draw_data *draw,
                        bool gs_restart)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   gfx->per_draw_data.draw_id = draw_id;

   /* Prepare emulation data for tessellation and GS. */
   bool tess = upload_mask & BITFIELD_BIT(MESA_SHADER_TESS_EVAL);
   bool geom = upload_mask & BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   if (tess || geom) {
      gfx->per_draw_data.index_size = draw->index.el_size_B;
      gfx->per_draw_data.base_vertex_addr = upload_base_vertex(cmd, draw);
      gfx->per_draw_data.base_instance_addr = upload_base_instance(cmd, draw);
      gfx->per_draw_data.vertex_params = kk_upload_vertex_params(cmd, draw);
   }

   if (tess) {
      struct kk_ptr tess_args =
         kk_pool_alloc(cmd, sizeof(struct poly_tess_params), 4);
      gfx->per_draw_data.tess_params = tess_args.gpu;
      if (tess_args.gpu) {
         kk_upload_tess_params(cmd, tess_args.cpu, draw);
      }
   }

   if (geom) {
      gfx->per_draw_data.geometry_params =
         kk_upload_geometry_params(cmd, draw, gs_restart);
      gfx->per_draw_data.gs_sink = kk_gs_sink(cmd);

      const struct vk_dynamic_graphics_state *dyn =
         &cmd->vk.dynamic_graphics_state;
      gfx->per_draw_data.provoking_last =
         dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
   }

   /* limina: non-tess draws usually repeat the same per-draw content (draw_id
    * varies only across multidraw), so the upload can reuse the previous pool
    * location — pool data is immutable for the life of the cmd buffer. Tess
    * never matches (it pool-allocs fresh param addresses into the struct
    * above). */
   struct kk_ptr shader_data_gpu;
   if (!tess && !geom && gfx->per_draw_gpu.gpu &&
       memcmp(&gfx->per_draw_data, &gfx->last_per_draw_data,
              sizeof(gfx->per_draw_data)) == 0) {
      shader_data_gpu = gfx->per_draw_gpu;
   } else {
      shader_data_gpu = kk_pool_upload(cmd, &gfx->per_draw_data,
                                       sizeof(gfx->per_draw_data), 8u);
      if (unlikely(!shader_data_gpu.gpu))
         return;
      gfx->per_draw_gpu = shader_data_gpu;
      gfx->last_per_draw_data = gfx->per_draw_data;
   }

   mtl_set_address(cmd->argument_table, shader_data_gpu.gpu, 2u);
}

static void
kk_dispatch_compute(mtl_compute_encoder *enc, struct kk_grid grid,
                    struct mtl_size local_size)
{
   kk_dispatch_grid(enc, grid, local_size);
}

static struct kk_draw_data
kk_launch_tess(struct kk_cmd_buffer *cmd, struct kk_draw_data draw)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_grid grid_vs, grid_tcs, grid_tess;

   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   struct kk_shader *tcs = cmd->state.shaders[MESA_SHADER_TESS_CTRL];

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t input_patch_size = dyn->ts.patch_control_points;
   uint64_t state = gfx->per_draw_data.tess_params;
   struct kk_tess_info info = gfx->tess.info;

   mtl_compute_encoder *enc = cs_get_compute(cmd);

   /* Setup grids */
   if (kk_grid_is_indirect(draw.grid)) {
      struct libkk_tess_setup_indirect_args args = {
         .p = state,
         .grids = gfx->tess.indirect_ptr.gpu,
         .indirect = draw.grid.addr,
         .vp = gfx->per_draw_data.vertex_params,
         .vertex_outputs = vs->info.outputs_written,
         .tcs_statistic = 0,
         .vs_local_size = KK_SW_VS_LOCAL_SIZE,
      };

      if (draw.index.el_size_B) {
         args.in_index_buffer = draw.index.gpu.addr;
         args.in_index_size_B = draw.index.el_size_B;
         args.in_index_buffer_range_el =
            draw.index.gpu.range / args.in_index_size_B;
      }

      libkk_tess_setup_indirect_struct(cmd, kk_grid_1d(1), true, args);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      uint64_t grids = gfx->tess.indirect_ptr.gpu;
      grid_vs = kk_grid_indirect_threads(grids);
      grid_tcs =
         kk_grid_indirect_threads(grids + KK_GRID_INDIRECT_THREADS_SIZE_B);
      grid_tess =
         kk_grid_indirect_threads(grids + 2u * KK_GRID_INDIRECT_THREADS_SIZE_B);
   } else {
      uint32_t patches = draw.grid.size.x / input_patch_size;
      grid_vs = grid_tcs = kk_grid_2d(draw.grid.size.x, draw.grid.size.y);

      grid_tcs.size.x = patches * tcs->info.tess.tcs_output_patch_size;
      grid_tess = kk_grid_1d(patches * draw.grid.size.y);
   }

   /* First launch the VS and TCS */
   {
      mtl_compute_pipeline_state *pipeline = vs->pipeline.gfx.pre_render[0];
      struct mtl_size local_size = {KK_SW_VS_LOCAL_SIZE, 1, 1};
      mtl_compute_set_pipeline_state(enc, pipeline);
      kk_dispatch_compute(enc, grid_vs, local_size);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }
   {
      mtl_compute_pipeline_state *pipeline = vs->pipeline.gfx.pre_render[1];
      struct mtl_size local_size = {tcs->info.tess.tcs_output_patch_size, 1, 1};
      /* Avoid Metal validation error by trying to launch empty compute. Return
       * empty data. We set restart to true to avoid unroll. */
      if (grid_tcs.mode == KK_GRID_DIRECT && grid_tcs.size.x == 0u)
         return (struct kk_draw_data){.grid = kk_grid_1d(0u)};

      mtl_compute_set_pipeline_state(enc, pipeline);
      kk_dispatch_compute(enc, grid_tcs, local_size);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   /* First generate counts, then prefix sum them, and then tessellate. */
   libkk_tessellate(cmd, grid_tess, true, info.mode, POLY_TESS_MODE_COUNT,
                    state);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   libkk_prefix_sum_tess(cmd, kk_grid_1d(1024u), true, state);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   libkk_tessellate(cmd, grid_tess, true, info.mode, POLY_TESS_MODE_WITH_COUNTS,
                    state);

   /* A geometry shader's indirect setup reads the draw the tessellator just
    * wrote. */
   if (cmd->state.shaders[MESA_SHADER_GEOMETRY])
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   draw.grid = kk_grid_indirect(gfx->tess.out_draws_addr);

   draw.index.gpu = kk_heap_indices(cmd);
   draw.index.el_size_B = 4u;
   draw.primitive_type = mesa_prim_to_mtl_primitive_type(gfx->tess.prim);
   return draw;
}

/* A GS assembles its input in software, which cannot follow restarts, so the
 * draw is unrolled to lists first. */
static struct kk_draw_data
kk_draw_without_restart(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_command *data,
                        struct kk_draw_data draw)
{
   assert(kk_grid_is_indirect(draw.grid));

   struct kk_ptr out_draw =
      kk_pool_alloc(cmd, sizeof(VkDrawIndexedIndirectCommand), 4u);

   struct libkk_unroll_restart_args args = {
      .index_buffer = draw.index.gpu.addr,
      .heap = kk_heap(cmd),
      .in_draw = draw.grid.addr,
      .out_draw = out_draw.gpu,
      .restart_index = data->restart_index,
      .index_buffer_size_el = draw.index.gpu.range / draw.index.el_size_B,
      .index_size_B = draw.index.el_size_B,
      .flatshade_first = data->flatshade_first,
      .mode = data->prim,
   };
   libkk_unroll_restart_struct(cmd, kk_grid_1d(1024u), true, args);

   draw.grid = kk_grid_indirect(out_draw.gpu);
   draw.index.gpu = kk_heap_indices(cmd);
   return draw;
}

/* Runs the stage feeding the GS and the GS compute pass, returning the draw
 * that rasterizes its output. */
static struct kk_draw_data
kk_launch_gs_prerast(struct kk_cmd_buffer *cmd,
                     const struct kk_draw_command *data,
                     struct kk_draw_data draw, bool restart)
{
   struct kk_physical_device *pdev =
      kk_device_physical(kk_cmd_buffer_device(cmd));
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   struct kk_shader *tes = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   struct kk_shader *gs = cmd->state.shaders[MESA_SHADER_GEOMETRY];
   uint64_t vertex_params = gfx->per_draw_data.vertex_params;
   uint64_t geometry_params = gfx->per_draw_data.geometry_params;
   enum poly_gs_shape shape = gs->info.gs.shape;
   struct kk_grid grid_vs, grid_gs;

   enum mesa_prim mode = kk_gs_in_prim(cmd);

   mtl_compute_encoder *enc = cs_get_compute(cmd);

   if (restart) {
      draw = kk_draw_without_restart(cmd, data, draw);
      mode = u_decomposed_prim(mode);

      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   if (kk_grid_is_indirect(draw.grid)) {
      struct libkk_gs_setup_indirect_args args = {
         .index_buffer = draw.index.gpu.addr,
         .draw = draw.grid.addr,
         .vp = vertex_params,
         .p = geometry_params,
         .heap = kk_heap(cmd),
         .vs_outputs = (tes ? tes : vs)->info.outputs_written,
         .prim = mode,
         .max_indices = gs->info.gs.max_indices,
         .shape = shape,
         .vs_local_size = KK_POLY_WG_SIZE,
         .gs_local_size = KK_POLY_WG_SIZE,
         .is_prefix_summing = gs->info.gs.prefix_sum,
      };

      if (draw.index.el_size_B) {
         args.index_size_B = draw.index.el_size_B;
         args.index_buffer_range_el =
            draw.index.gpu.range / draw.index.el_size_B;
      }

      libkk_gs_setup_indirect_struct(cmd, kk_grid_1d(1u), true, args);

      /* In threadgroups, as indirect tessellation dispatches: the stage
       * feeding the GS and the GS bound-check their partial last group */
      grid_vs = kk_grid_indirect_threads(
         vertex_params + offsetof(struct poly_vertex_params, grid));
      grid_gs = kk_grid_indirect_threads(
         geometry_params + offsetof(struct poly_geometry_params, grid));
   } else {
      grid_vs = grid_gs = kk_grid_2d(draw.grid.size.x, draw.grid.size.y);
      grid_gs.size.x = u_decomposed_prims_for_vertices(mode, draw.grid.size.x);

      /* Avoid Metal validation errors from empty dispatches and draws */
      if (grid_gs.size.x == 0u)
         return (struct kk_draw_data){.grid = kk_grid_1d(0u)};
   }

   /* The stage feeding the GS and its compute pass are the last two pre-render
    * pipelines */
   uint32_t pre_render_count = vs->pipeline.gfx.pre_render_count;
   struct mtl_size local_size = {KK_POLY_WG_SIZE, 1, 1};

   /* KK_WORKAROUND_19 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19)))
      mtl_set_threadgroup_memory_length(enc, 16u, 0u);

   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   mtl_compute_set_pipeline_state(
      enc, vs->pipeline.gfx.pre_render[pre_render_count - 2u]);
   kk_dispatch_compute(enc, grid_vs, local_size);

   /* Transform feedback and queries need the primitive counts first: the
    * count program and its prefix sum when they are not static, then the
    * pre-GS program, which counts, places each buffer's captures and advances
    * the append offsets. */
   if (gs->info.gs.xfb || gfx->gs.counts) {
      if (vs->pipeline.gfx.gs_count) {
         mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         mtl_compute_set_pipeline_state(enc, vs->pipeline.gfx.gs_count);
         kk_dispatch_compute(enc, grid_gs, local_size);
      }

      if (gs->info.gs.prefix_sum) {
         mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         libkk_prefix_sum_geom(cmd,
                               kk_grid_1d(1024u * gs->info.gs.count_words),
                               true, geometry_params);
         enc = cs_get_compute(cmd);
      }

      if (vs->pipeline.gfx.gs_pre) {
         mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         mtl_compute_set_pipeline_state(enc, vs->pipeline.gfx.gs_pre);
         kk_dispatch_compute(enc, kk_grid_1d(1u), (struct mtl_size){1, 1, 1});
      }

      if (gfx->gs.counts) {
         if (gfx->xfb.pg_pool && !gfx->xfb.pg_gpu)
            gfx->xfb.pg_gpu = kk_zeroed_alloc(cmd, sizeof(uint32_t));
         if (gfx->xfb.tf_pool && !gfx->xfb.tf_gpu)
            gfx->xfb.tf_gpu = kk_zeroed_alloc(cmd, 2u * sizeof(uint32_t));

         mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         libkk_gs_accumulate_counts(cmd, kk_grid_1d(1u), true, gfx->gs.counts,
                                    gfx->xfb.pg_pool ? gfx->xfb.pg_gpu : 0u,
                                    gfx->xfb.tf_pool ? gfx->xfb.tf_gpu : 0u);
         enc = cs_get_compute(cmd);
      }
   }

   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   mtl_compute_set_pipeline_state(
      enc, vs->pipeline.gfx.pre_render[pre_render_count - 1u]);
   kk_dispatch_compute(enc, grid_gs, local_size);

   struct kk_draw_data rast = {
      .primitive_type = mesa_prim_to_mtl_primitive_type(gs->info.gs.mode),
   };

   if (poly_gs_indexed(shape)) {
      rast.index.gpu = gfx->gs.index;
      rast.index.el_size_B = shape == POLY_GS_SHAPE_DYNAMIC_INDEXED
                                ? sizeof(uint32_t)
                                : sizeof(uint16_t);
   }

   if (kk_grid_is_indirect(draw.grid)) {
      rast.grid = kk_grid_indirect(geometry_params +
                                   offsetof(struct poly_geometry_params, draw));
   } else {
      rast.grid = kk_grid_3d(gfx->gs.index_count, gfx->gs.instance_count, 0u);
   }

   return rast;
}

/* Get modifiable per draw data. */
static struct kk_draw_data
build_draw_data(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                uint32_t draw_id)
{
   /* Emulated stages rasterize a primitive of their own */
   bool emulated = cmd->state.shaders[MESA_SHADER_TESS_EVAL] ||
                   cmd->state.shaders[MESA_SHADER_GEOMETRY];
   struct kk_draw_data draw = {
      .index.gpu = data->index_buffer,
      .index.el_size_B = data->index_buffer_el_size_B,
      .primitive_type =
         emulated ? 0u : mesa_prim_to_mtl_primitive_type(data->prim),
   };

   if (data->indirect) {
      uint64_t addr =
         data->indirect_command.addr + draw_id * data->indirect_command.stride;
      draw.grid = kk_grid_indirect(addr);
   } else if (data->indexed) {
      VkDrawIndexedIndirectCommand draw_cmd = data->indexed_draws[draw_id];
      draw.grid = kk_grid_3d(draw_cmd.indexCount, draw_cmd.instanceCount,
                             draw_cmd.firstInstance);
      draw.vertex_offset = draw_cmd.vertexOffset;

      uint64_t index_offset =
         draw_cmd.firstIndex * data->index_buffer_el_size_B;
      draw.index.gpu.addr += index_offset;
      draw.index.gpu.range = index_offset < draw.index.gpu.range
                                ? draw.index.gpu.range - index_offset
                                : 0u;
   } else {
      VkDrawIndirectCommand draw_cmd = data->draws[draw_id];
      draw.grid = kk_grid_3d(draw_cmd.vertexCount, draw_cmd.instanceCount,
                             draw_cmd.firstInstance);
      draw.vertex_offset = draw_cmd.firstVertex;
   }

   return draw;
}

/* Primitives for a vertex count; list topologies exact, strips/fans best
 * effort (GLES3 only permits lists while transform feedback is active). */
static uint32_t
kk_prims_for_vertices(enum mesa_prim mode, uint32_t count)
{
   switch (mode) {
   case MESA_PRIM_POINTS:
      return count;
   case MESA_PRIM_LINES:
      return count / 2;
   case MESA_PRIM_LINE_STRIP:
      return count >= 2 ? count - 1 : 0;
   case MESA_PRIM_LINE_LOOP:
      return count >= 2 ? count : 0;
   case MESA_PRIM_TRIANGLES:
      return count / 3;
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return count >= 3 ? count - 2 : 0;
   default:
      return 0;
   }
}

/* Shadow value of a counter buffer written on the GPU, by the end of a session
 * that captured from a geometry shader */
#define KK_XFB_COUNTER_ON_GPU UINT64_MAX

static void
kk_xfb_counter_shadow_store(struct kk_device *dev, mtl_buffer *buffer,
                            uint64_t offset, uint64_t value)
{
   for (unsigned i = 0; i < ARRAY_SIZE(dev->xfb_counters.entries); i++) {
      if (dev->xfb_counters.entries[i].buffer == buffer &&
          dev->xfb_counters.entries[i].offset == offset) {
         dev->xfb_counters.entries[i].value = value;
         return;
      }
   }
   uint32_t slot = dev->xfb_counters.next++ % ARRAY_SIZE(dev->xfb_counters.entries);
   dev->xfb_counters.entries[slot].buffer = buffer;
   dev->xfb_counters.entries[slot].offset = offset;
   dev->xfb_counters.entries[slot].value = value;
}

static bool
kk_xfb_counter_shadow_load(struct kk_device *dev, mtl_buffer *buffer,
                           uint64_t offset, uint64_t *value)
{
   for (unsigned i = 0; i < ARRAY_SIZE(dev->xfb_counters.entries); i++) {
      if (dev->xfb_counters.entries[i].buffer == buffer &&
          dev->xfb_counters.entries[i].offset == offset) {
         *value = dev->xfb_counters.entries[i].value;
         return true;
      }
   }
   return false;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer commandBuffer,
                                      uint32_t firstBinding,
                                      uint32_t bindingCount,
                                      const VkBuffer *pBuffers,
                                      const VkDeviceSize *pOffsets,
                                      const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   for (uint32_t i = 0; i < bindingCount; i++) {
      uint32_t idx = firstBinding + i;
      /* firstBinding/bindingCount are guest-controlled (venus). A conformant
       * app keeps firstBinding + bindingCount <= maxTransformFeedbackBuffers,
       * but a non-conformant guest can overrun the fixed buf[] and write a
       * guest-supplied address/size past the array. idx is monotonic in i, so
       * stop once it leaves range rather than corrupting host memory. */
      if (idx >= ARRAY_SIZE(gfx->xfb.buf))
         break;
      VK_FROM_HANDLE(kk_buffer, buffer, pBuffers[i]);

      /* pOffsets/pSizes are the guest's. vk_buffer_range only asserts they fit the buffer
       * (compiled out in release), and the VK_WHOLE_SIZE size below is vk.size - offset, which
       * underflows to a huge value for an offset past the buffer -- the capture shader would
       * then write out of bounds through range.addr/range.range. Refuse an out-of-range offset
       * and clamp an oversized size so the captured range stays inside the buffer. */
      VkDeviceSize bsize = buffer ? buffer->vk.size : 0u;
      if (!buffer || pOffsets[i] > bsize) {
         gfx->xfb.buf[idx].gpu_base = 0u;
         gfx->xfb.buf[idx].size = 0u;
         continue;
      }
      VkDeviceSize avail = bsize - pOffsets[i];
      VkDeviceSize size =
         pSizes && pSizes[i] != VK_WHOLE_SIZE ? pSizes[i] : avail;
      if (size > avail)
         size = avail;

      struct kk_addr_range range =
         kk_buffer_addr_range(buffer, pOffsets[i], size);
      gfx->xfb.buf[idx].gpu_base = range.addr;
      gfx->xfb.buf[idx].size = range.range;
   }
}

/* The transform feedback counter kernels (libkk_copy_u32 and
 * libkk_xfb_byte_count_draw) read what an earlier dispatch wrote -- a counter
 * buffer, or the append offsets a geometry shader's pre-GS program advanced --
 * in this compute encoder or an earlier one. Nothing else orders those
 * dispatches, so do it here. */
static void
kk_xfb_counter_read_barrier(struct kk_cmd_buffer *cmd)
{
   mtl_compute_encoder *enc = cs_get_compute(cmd);
   mtl_barrier_after_queue_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

/* What such a kernel wrote is read by later dispatches, in this encoder or a
 * later one, and by the vertex stage when it is an indirect draw. */
static void
kk_xfb_counter_write_barrier(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   mtl_compute_encoder *enc = cs_get_compute(cmd);
   mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH, kk_enabled_stages(dev),
                            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                                uint32_t firstCounterBuffer,
                                uint32_t counterBufferCount,
                                const VkBuffer *pCounterBuffers,
                                const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   gfx->xfb.enabled = true;
   gfx->xfb.gpu_offsets = 0u;
   for (unsigned i = 0; i < 4; i++) {
      gfx->xfb.buf[i].offset_B = 0;
      gfx->xfb.buf[i].counter_handle = NULL;
   }

   for (uint32_t i = 0; i < counterBufferCount; i++) {
      uint32_t idx = firstCounterBuffer + i;
      /* Guest-controlled index; clamp to the fixed buf[] (see the note in
       * kk_CmdBindTransformFeedbackBuffersEXT). */
      if (idx >= ARRAY_SIZE(gfx->xfb.buf))
         break;
      VK_FROM_HANDLE(kk_buffer, buffer,
                     pCounterBuffers ? pCounterBuffers[i] : VK_NULL_HANDLE);
      if (!buffer)
         continue;

      uint64_t off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
      gfx->xfb.buf[idx].counter_handle = buffer->metal.handle;
      gfx->xfb.buf[idx].counter_offset = kk_buffer_mtl_offset(buffer, off);

      /* Resume from the shadowed counter value (see kk_device.h). A session
       * that captured from a geometry shader left its value on the GPU only:
       * resume with the offsets there. */
      uint64_t value;
      if (kk_xfb_counter_shadow_load(dev, buffer->metal.handle,
                                     kk_buffer_mtl_offset(buffer, off),
                                     &value)) {
         if (value == KK_XFB_COUNTER_ON_GPU) {
            uint64_t offsets = kk_xfb_gpu_offsets(cmd);
            if (offsets) {
               kk_xfb_counter_read_barrier(cmd);
               libkk_copy_u32(cmd, kk_grid_1d(1u), true,
                              offsets + idx * sizeof(uint32_t),
                              kk_buffer_addr_range(buffer, off, 4u).addr);
               kk_xfb_counter_write_barrier(cmd);
            }
         } else {
            gfx->xfb.buf[idx].offset_B = value;
         }
      }
      if (kk_limina_rtlog())
         fprintf(stderr, "[LIMINA-KK-XFB] Begin buf%u counter=%p+%llu resume=%llu\n",
                 idx, (void *)buffer->metal.handle, (unsigned long long)off,
                 (unsigned long long)gfx->xfb.buf[idx].offset_B);
   }
   if (kk_limina_rtlog())
      fprintf(stderr, "[LIMINA-KK-XFB] Begin count=%u (first=%u)\n",
              counterBufferCount, firstCounterBuffer);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                              uint32_t firstCounterBuffer,
                              uint32_t counterBufferCount,
                              const VkBuffer *pCounterBuffers,
                              const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   for (uint32_t i = 0; i < counterBufferCount; i++) {
      uint32_t idx = firstCounterBuffer + i;
      /* Guest-controlled index; clamp to the fixed buf[] (see the note in
       * kk_CmdBindTransformFeedbackBuffersEXT). */
      if (idx >= ARRAY_SIZE(gfx->xfb.buf))
         break;
      VK_FROM_HANDLE(kk_buffer, buffer,
                     pCounterBuffers ? pCounterBuffers[i] : VK_NULL_HANDLE);
      if (!buffer)
         continue;

      uint64_t off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
      if (gfx->xfb.gpu_offsets) {
         kk_xfb_counter_read_barrier(cmd);
         libkk_copy_u32(cmd, kk_grid_1d(1u), true,
                        kk_buffer_addr_range(buffer, off, 4u).addr,
                        gfx->xfb.gpu_offsets + idx * sizeof(uint32_t));
         kk_xfb_counter_write_barrier(cmd);
         kk_xfb_counter_shadow_store(dev, buffer->metal.handle,
                                     kk_buffer_mtl_offset(buffer, off),
                                     KK_XFB_COUNTER_ON_GPU);
         continue;
      }
      kk_xfb_counter_shadow_store(dev, buffer->metal.handle,
                                  kk_buffer_mtl_offset(buffer, off),
                                  gfx->xfb.buf[idx].offset_B);
      if (kk_limina_rtlog())
         fprintf(stderr, "[LIMINA-KK-XFB] End buf%u counter=%p+%llu store=%llu\n",
                 idx, (void *)buffer->metal.handle, (unsigned long long)off,
                 (unsigned long long)gfx->xfb.buf[idx].offset_B);
   }

   gfx->xfb.enabled = false;
   gfx->xfb.gpu_offsets = 0u;
   gfx->descriptors.root.draw.xfb_active_mask = 0;
   gfx->descriptors.root.draw.xfb_remap = 0;
   gfx->descriptors.root_dirty = true;
}

static void kk_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data);

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer,
                               uint32_t instanceCount, uint32_t firstInstance,
                               VkBuffer counterBuffer,
                               VkDeviceSize counterBufferOffset,
                               uint32_t counterOffset, uint32_t vertexStride)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, buffer, counterBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   uint64_t counter = 0;
   if (!kk_xfb_counter_shadow_load(dev, buffer->metal.handle,
                                   kk_buffer_mtl_offset(buffer, counterBufferOffset),
                                   &counter)) {
      vk_logw(VK_LOG_OBJS(&cmd->vk.base),
              "DrawIndirectByteCount: counter buffer value unknown, "
              "skipping draw");
      return;
   }

   /* Only the GPU knows how much a geometry shader captured: build the draw
    * there and issue it indirectly. */
   if (counter == KK_XFB_COUNTER_ON_GPU) {
      struct kk_ptr args =
         kk_pool_alloc(cmd, sizeof(VkDrawIndirectCommand), 4u);
      if (unlikely(!args.gpu))
         return;
      kk_xfb_counter_read_barrier(cmd);
      libkk_xfb_byte_count_draw(
         cmd, kk_grid_1d(1u), true, args.gpu,
         kk_buffer_addr_range(buffer, counterBufferOffset, 4u).addr,
         counterOffset, vertexStride, instanceCount, firstInstance);
      /* The draw reads args in the vertex stage, or in an unroll or predicate
       * dispatch first */
      kk_xfb_counter_write_barrier(cmd);

      const struct vk_dynamic_graphics_state *dyn =
         &cmd->vk.dynamic_graphics_state;
      struct kk_draw_command data = {
         .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
         .upload_mask = build_per_draw_upload_mask(cmd),
         .indirect = true,
         .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
         .predicate_op[0] = cmd->state.cond_render.inverted
                               ? KK_PREDICATE_EQ_ZERO
                               : KK_PREDICATE_NEQ_ZERO,
         .draw_count = 1u,
         .predicate_addr[0] = cmd->state.cond_render.address,
         .indirect_command.addr = args.gpu,
         .indirect_command.stride = sizeof(VkDrawIndirectCommand),
      };
      kk_draw(cmd, &data);
      return;
   }

   uint32_t vertexCount =
      counter > counterOffset ? (counter - counterOffset) / vertexStride : 0;
   kk_CmdDraw(commandBuffer, vertexCount, instanceCount, 0, firstInstance);
}

static uint32_t
kk_prim_vertices(enum mesa_prim mode)
{
   switch (mode) {
   case MESA_PRIM_POINTS:
      return 1;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_LINE_LOOP:
      return 2;
   default:
      return 3;
   }
}

/* Primitives a direct draw generates, before any unroll rewrites it. */
static uint32_t
kk_xfb_gen_prims(const struct kk_draw_command *data, uint32_t draw_id)
{
   uint32_t count = data->indexed ? data->indexed_draws[draw_id].indexCount
                                  : data->draws[draw_id].vertexCount;
   uint32_t instances = data->indexed
                           ? data->indexed_draws[draw_id].instanceCount
                           : data->draws[draw_id].instanceCount;
   return kk_prims_for_vertices(data->prim, count) * instances;
}

/* Per-draw transform feedback setup: point the root descriptor's capture
 * base at the current append offsets, limit capture to the whole primitives
 * that fit, and re-upload the root. Only the primitive-vertex lists
 * kk_xfb_draw issues capture; every other draw masks capture off. */
static void
kk_xfb_pre_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                uint32_t draw_id, bool *captured, uint32_t *fit_prims,
                uint32_t *gen_prims)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_descriptor_state *desc = &gfx->descriptors;
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];

   *captured = false;
   *fit_prims = 0;
   *gen_prims = 0;

   bool capturable = gfx->xfb.remap.mode && vs && vs->info.vs.has_xfb &&
                     !data->indirect && !data->indexed;

   /* After a geometry shader draw in the same session, the append offsets
    * are only known to the GPU. */
   if (capturable && gfx->xfb.gpu_offsets) {
      if (!gfx->xfb.warned_gpu_offsets) {
         vk_logw(VK_LOG_OBJS(&cmd->vk.base),
                 "transform feedback capture skipped: the session already "
                 "captured from a geometry shader");
         gfx->xfb.warned_gpu_offsets = true;
      }
      capturable = false;
   }

   if (!capturable) {
      if (!gfx->xfb.warned_indirect && gfx->xfb.enabled && data->indirect) {
         vk_logw(VK_LOG_OBJS(&cmd->vk.base),
                 "transform feedback capture skipped for an indirect draw "
                 "(unsupported)");
         gfx->xfb.warned_indirect = true;
      }
      if (desc->root.draw.xfb_active_mask || desc->root.draw.xfb_remap) {
         desc->root.draw.xfb_active_mask = 0;
         desc->root.draw.xfb_remap = 0;
         desc->root_dirty = true;
      }
      if (data->indirect)
         return; /* primitive counts unknown */

      *gen_prims = kk_xfb_gen_prims(data, draw_id);
      return;
   }

   VkDrawIndirectCommand dc = data->draws[draw_id];
   uint32_t vpp = kk_prim_vertices(data->prim);
   uint32_t prims = kk_prims_for_vertices(data->prim, dc.vertexCount);
   *gen_prims = prims * dc.instanceCount;

   /* GL writes the whole primitives that fit in every bound buffer and
    * drops the rest; the shader stores only slots below the limit. */
   uint32_t mask = 0;
   uint64_t fit_verts = UINT64_MAX;
   u_foreach_bit(b, vs->info.vs.xfb_buffers_written) {
      uint32_t stride = vs->info.vs.xfb_stride_B[b];
      if (!gfx->xfb.buf[b].gpu_base || !stride)
         continue;
      uint64_t room = gfx->xfb.buf[b].size > gfx->xfb.buf[b].offset_B
                         ? gfx->xfb.buf[b].size - gfx->xfb.buf[b].offset_B
                         : 0;
      fit_verts = MIN2(fit_verts, room / stride);
      mask |= BITFIELD_BIT(b);
   }
   uint64_t fit = mask ? MIN2(*gen_prims, fit_verts / vpp) : 0;

   desc->root.draw.xfb_remap = gfx->xfb.remap.mode;
   desc->root.draw.xfb_remap_count = gfx->xfb.remap.count;
   desc->root.draw.xfb_remap_base = gfx->xfb.remap.base;
   desc->root.draw.xfb_remap_index_addr = gfx->xfb.remap.index_addr;
   desc->root.draw.xfb_active_mask = fit ? mask : 0;
   desc->root.draw.xfb_slot_limit = fit * vpp;
   u_foreach_bit(b, mask) {
      uint32_t stride = vs->info.vs.xfb_stride_B[b];
      desc->root.draw.xfb_base[b] = gfx->xfb.buf[b].gpu_base +
                                    gfx->xfb.buf[b].offset_B -
                                    (uint64_t)dc.firstVertex * stride;
   }
   desc->root.draw.xfb_verts_per_instance = dc.vertexCount;
   desc->root.draw.xfb_first_instance = dc.firstInstance;
   desc->root_dirty = true;

   *captured = fit > 0;
   *fit_prims = fit;

   if (kk_limina_rtlog())
      fprintf(stderr,
              "[LIMINA-KK-XFB] capture mask=0x%x remap=0x%x count=%u "
              "base0=0x%llx off0=%llu verts=%u inst=%u prims=%u fit=%llu\n",
              mask, gfx->xfb.remap.mode, gfx->xfb.remap.count,
              (unsigned long long)desc->root.draw.xfb_base[0],
              (unsigned long long)gfx->xfb.buf[0].offset_B, dc.vertexCount,
              dc.instanceCount, prims, (unsigned long long)fit);
}

static void
kk_xfb_post_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                 uint32_t draw_id, bool captured, uint32_t fit_prims,
                 uint32_t gen_prims)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];

   if (captured) {
      uint64_t verts = (uint64_t)fit_prims * kk_prim_vertices(data->prim);
      u_foreach_bit(b, gfx->descriptors.root.draw.xfb_active_mask) {
         gfx->xfb.buf[b].offset_B += verts * vs->info.vs.xfb_stride_B[b];
      }
   }

   if (gfx->xfb.tf_pool) {
      gfx->xfb.tf_written += fit_prims;
      gfx->xfb.tf_needed += gen_prims;
   }
   if (gfx->xfb.pg_pool)
      gfx->xfb.pg_count += gen_prims;
}

static void
kk_draw_impl(struct kk_cmd_buffer *cmd, struct kk_draw_command *data, bool fan_static)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   kk_flush_gfx_state(cmd);

   /* A fan rewritten onto the static index buffer was non-indexed, so restart never applied to
    * it; the buffer holds no restart index either. */
   data->restart = !fan_static && dyn->ia.primitive_restart_enable;
   data->restart_index = dyn->ia.primitive_restart_index;
   data->flatshade_first =
      dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;

   bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];

   /* The patch size divides the vertex count, on the CPU here and on the GPU
    * for an indirect draw (libkk_tess_setup_indirect). A venus guest's reaches
    * us unvalidated, so drop a draw whose patch size is not one we serve.
    */
   if (tess) {
      uint32_t patch_size = dyn->ts.patch_control_points;
      if (patch_size == 0 ||
          patch_size > kk_cmd_buffer_device(cmd)
                          ->vk.physical->properties.maxTessellationPatchSize)
         return;
   }

   /* Convert to indirect and process predicates. Skip draw if we fail. */
   bool draw_was_predicated = data->predicate_count > 0;
   if (data->predicate_count > 0 && !kk_predicate_draws(cmd, data))
      return;

   bool geom = cmd->state.shaders[MESA_SHADER_GEOMETRY];
   bool fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   bool draw_requires_unroll = !fan_static && requires_unroll(cmd, data);
   if (draw_requires_unroll || mesa_prim_has_adjacency(data->prim) || tess ||
       geom) {
      /* Do a barrier here because the vertex shader is now executed as a
       * compute shader or relies on work that comes from a compute shader.
       * We want to avoid emitting MTL_STAGE_DISPATCH for regular
       * VK_PIPELINE_STAGE_VERTEX_SHADER and
       * VK_PIPELINE_STAGE_VERTEX_ATTRIBUTE_BIT barriers. Make sure any changes
       * to the vertex/index buffers are visible to compute shaders. We can use
       * the emulated dependency chains here. */

      /* Make sure we have interrupted the render pass. */
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);

      enum mtl_stages stages =
         MTL_STAGE_VERTEX |
         cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_VERTEX)];
      mtl_barrier_after_queue_stages(enc, stages, MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
      if (stages & used_stages) {
         /* Compute or copy was in the chained stages, and we had compute/copy
          * work in the encoder. */
         mtl_barrier_after_encoder_stages(enc, stages & used_stages,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
   }


   /* A geometry shader draw counts and captures on the GPU
    * (kk_launch_gs_prerast) */
   bool xfb_track =
      unlikely(cmd->state.gfx.xfb.enabled || cmd->state.gfx.xfb.pg_pool) &&
      !cmd->state.shaders[MESA_SHADER_GEOMETRY];

   /* Unroll geometry. Skip draw if we fail. The unroll turns the draw
    * indirect, so count its primitives for the queries first. */
   if (draw_requires_unroll) {
      if (xfb_track && !data->indirect) {
         uint64_t gen = 0;
         for (uint32_t i = 0; i < data->draw_count; i++)
            gen += kk_xfb_gen_prims(data, i);
         if (cmd->state.gfx.xfb.tf_pool)
            cmd->state.gfx.xfb.tf_needed += gen;
         if (cmd->state.gfx.xfb.pg_pool)
            cmd->state.gfx.xfb.pg_count += gen;
      }
      if (!kk_unroll_geometry(cmd, data))
         return;
   }

   if (!geom && mesa_prim_has_adjacency(data->prim) &&
       !kk_unroll_adjacency(cmd, data))
      return;

   if (draw_requires_unroll || mesa_prim_has_adjacency(data->prim) ||
       draw_was_predicated) {
      /* Make the unrolled geometry or the indirect command visible to the
       * vertex stage. Do this even when TESS/GS is active because that might
       * execute as a Metal VS. */
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);
      mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                               MTL_STAGE_VERTEX | MTL_STAGE_DISPATCH,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      /* There might be more compute work because of tess or geometry shaders. */
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   /* Patch lists do not restart, so only a GS fed by the input assembly needs
    * its restarts unrolled. The unroll kernel reads an indirect draw. */
   bool gs_restart = geom && !tess && data->restart && data->indexed;
   if (gs_restart && !kk_convert_to_indirect_draw(cmd, data))
      return;

   if (fs)
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_FRAGMENT);

   /* Only clear VERTEX chain stages after unroll and emulated stage barrier.
    * So we can use the chained stages there. */
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_VERTEX);

   cmd->limina_draws += data->draw_count;


   for (uint32_t i = 0; i < data->draw_count; i++) {
      struct kk_draw_data draw_data = build_draw_data(cmd, data, i);

      bool xfb_captured = false;
      uint32_t xfb_fit = 0, xfb_gen = 0;
      if (xfb_track) {
         kk_xfb_pre_draw(cmd, data, i, &xfb_captured, &xfb_fit, &xfb_gen);
         /* The pre-draw writes XFB state into the root table; re-upload and
          * re-bind it the same way the regular draw path does (MTL4 argument
          * table, not per-stage buffer binds). */
         if (cmd->state.gfx.descriptors.root_dirty) {
            kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
            if (cmd->state.gfx.descriptors.root.addr)
               kk_cmd_bind_root_to_argument_table(
                  cmd, cmd->state.gfx.descriptors.root.addr);
         }
      }

      if (data->upload_mask)
         kk_upload_per_draw_data(cmd, data->upload_mask, i, &draw_data,
                                 gs_restart);

      if (tess)
         draw_data = kk_launch_tess(cmd, draw_data);
      if (geom)
         draw_data = kk_launch_gs_prerast(cmd, data, draw_data, gs_restart);

      if (tess || geom) {
         mtl_compute_encoder *enc = cs_get_compute(cmd);
         mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                                  kk_enabled_stages(dev),
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      /* TODO_KOSMICKRISP Remove this once unroll, tess and any compute does not
       * split render pass */
      if (cmd->state.gfx.need_to_start_render_pass)
         kk_flush_gfx_state(cmd);

      kk_dispatch_draw(cmd, draw_data);

      if (xfb_track)
         kk_xfb_post_draw(cmd, data, i, xfb_captured, xfb_fit, xfb_gen);
   }
}

/* A direct, non-indexed triangle fan needs no per-draw index data: its triangle list is a function
 * of the vertex count alone, so it can be drawn indexed from one device-wide buffer with
 * vertexOffset = firstVertex. That skips the GPU geometry unroll, and with it the compute encoder
 * the unroll is dispatched on -- which per fan draw costs a compute pass plus the encoder churn
 * around it, and is what let a fan-heavy WebGL page outrun the GPU. */
static bool
kk_fan_can_use_static_indices(struct kk_cmd_buffer *cmd,
                              const struct kk_draw_command *data)
{
   if (data->prim != MESA_PRIM_TRIANGLE_FAN || data->indexed || data->indirect ||
       data->predicate_count > 0)
      return false;

   /* LIMINA A/B lever, LIMINA_KK_NO_FAN_STATIC=1: send every fan through the GPU unroll again. */
   static int off = -1;
   if (unlikely(off < 0)) {
      const char *e = getenv("LIMINA_KK_NO_FAN_STATIC");
      off = e && strcmp(e, "0") != 0;
   }
   if (off)
      return false;

   /* Tessellation unrolls on its own, a geometry shader assembles the fan itself and reads
    * its vertices in API order, and transform feedback counts and captures by the original
    * topology. */
   if (cmd->state.shaders[MESA_SHADER_TESS_EVAL] ||
       cmd->state.shaders[MESA_SHADER_GEOMETRY] || cmd->state.gfx.xfb.enabled ||
       cmd->state.gfx.xfb.pg_pool)
      return false;

   for (uint32_t i = 0; i < data->draw_count; i++) {
      if (data->draws[i].vertexCount > KK_FAN_MAX_VERTICES)
         return false;
   }

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   util_call_once_data(&dev->fan_indices_once, kk_init_fan_indices, dev);
   return dev->fan_indices != NULL;
}

/* While transform feedback captures, issue each direct draw as a non-indexed
 * list of its primitive vertices from vertex 0; the vertex shader maps each
 * invocation back to the vertex it stands for (kk_nir_lower_xfb.c). That
 * covers indexed draws, strips, fans and loops, and the last-vertex
 * provoking convention, without the GPU unroll. Indirect and predicated
 * draws keep the normal path and do not capture. */
static bool
kk_xfb_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];

   if (!gfx->xfb.enabled || !vs || !vs->info.vs.has_xfb ||
       cmd->state.shaders[MESA_SHADER_TESS_EVAL] || data->indirect ||
       data->predicate_count > 0 || data->prim > MESA_PRIM_TRIANGLE_FAN)
      return false;
   if (data->indexed && !data->index_buffer.addr)
      return false;

   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   bool last = dyn->rs.provoking_vertex != VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
   uint32_t vpp = kk_prim_vertices(data->prim);
   enum mesa_prim list_prim = vpp == 1   ? MESA_PRIM_POINTS
                              : vpp == 2 ? MESA_PRIM_LINES
                                         : MESA_PRIM_TRIANGLES;

   for (uint32_t i = 0; i < data->draw_count; i++) {
      uint32_t count, instances, first_instance;
      int32_t base;
      uint64_t index_addr = 0;
      if (data->indexed) {
         const VkDrawIndexedIndirectCommand *d = &data->indexed_draws[i];
         uint32_t size = data->index_buffer_el_size_B;
         /* The shader reads the indices itself, so keep it inside the bound
          * range: a guest-supplied count past the buffer draws fewer. */
         uint64_t offset = (uint64_t)d->firstIndex * size;
         uint64_t avail = data->index_buffer.range > offset
                             ? (data->index_buffer.range - offset) / size
                             : 0;
         count = MIN2(d->indexCount, avail);
         instances = d->instanceCount;
         first_instance = d->firstInstance;
         base = d->vertexOffset;
         index_addr = data->index_buffer.addr + offset;
      } else {
         const VkDrawIndirectCommand *d = &data->draws[i];
         count = d->vertexCount;
         instances = d->instanceCount;
         first_instance = d->firstInstance;
         base = (int32_t)d->firstVertex;
      }

      uint32_t verts = kk_prims_for_vertices(data->prim, count) * vpp;
      if (!verts || !instances)
         continue;

      gfx->xfb.remap.mode = KK_XFB_REMAP_ON | data->prim |
                            (data->indexed ? data->index_buffer_el_size_B : 0)
                               << KK_XFB_REMAP_INDEX_SHIFT |
                            (last ? KK_XFB_REMAP_PROVOKE_LAST : 0);
      gfx->xfb.remap.count = count;
      gfx->xfb.remap.base = base;
      gfx->xfb.remap.index_addr = index_addr;

      struct kk_draw_command list = {
         .prim = list_prim,
         .upload_mask = data->upload_mask,
         .draw_count = 1,
         .draws[0] = {
            .vertexCount = verts,
            .instanceCount = instances,
            .firstVertex = 0,
            .firstInstance = first_instance,
         },
      };
      /* No unroll: the list is non-indexed with nothing to restart, and the
       * shader already puts the provoking vertex first. */
      kk_draw_impl(cmd, &list, true);
   }

   gfx->xfb.remap.mode = 0;
   return true;
}

static void
kk_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   /* limina: no render pass is active or pending -- e.g. a guest recorded a draw after an
    * attachment-less pass ended. There is nothing to draw into; drop it rather than reach
    * cs_get_render and start a pass from a freed descriptor. */
   if (!cmd->metal.render && !cmd->state.gfx.need_to_start_render_pass)
      return;

   if (kk_xfb_draw(cmd, data))
      return;

   if (!kk_fan_can_use_static_indices(cmd, data)) {
      kk_draw_impl(cmd, data, false);
      return;
   }

   /* The indexed draw records are larger than the non-indexed ones the caller sized `data` for,
    * so build the rewritten command separately rather than in place. */
   struct kk_draw_command *list = rzalloc_size(
      NULL, sizeof(*list) + sizeof(VkDrawIndexedIndirectCommand) * (data->draw_count - 1u));
   if (!list) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t first_index =
      dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT
         ? 0u
         : 3u * (KK_FAN_MAX_VERTICES - 2u);
   *list = (struct kk_draw_command){
      .prim = MESA_PRIM_TRIANGLES,
      .upload_mask = data->upload_mask,
      .index_buffer = {.addr = dev->fan_indices->gpu,
                       .range = dev->fan_indices->size_B},
      .index_buffer_el_size_B = sizeof(uint16_t),
      .indexed = true,
   };

   for (uint32_t i = 0; i < data->draw_count; i++) {
      const VkDrawIndirectCommand *d = &data->draws[i];
      /* Fewer than three vertices draw nothing, and Metal validation rejects an empty draw. */
      if (d->vertexCount < 3u)
         continue;
      list->indexed_draws[list->draw_count++] = (VkDrawIndexedIndirectCommand){
         .indexCount = 3u * (d->vertexCount - 2u),
         .instanceCount = d->instanceCount,
         .firstIndex = first_index,
         .vertexOffset = (int32_t)d->firstVertex,
         .firstInstance = d->firstInstance,
      };
   }

   if (list->draw_count > 0)
      kk_draw_impl(cmd, list, true);

   ralloc_free(list);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
           uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   /* Metal validation dislikes empty calls */
   if (instanceCount == 0 || vertexCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = 1,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .draws[0] = {
         .vertexCount = vertexCount,
         .instanceCount = instanceCount,
         .firstVertex = firstVertex,
         .firstInstance = firstInstance,
      }};

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount, uint32_t firstInstance,
                   uint32_t stride)
{
   /* Metal validation dislikes empty calls */
   if (drawCount == 0 || instanceCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* Build final draw list from parameters */
   struct kk_draw_command *data =
      rzalloc_size(NULL, sizeof(struct kk_draw_command) +
                            sizeof(VkDrawIndirectCommand) * (drawCount - 1u));
   if (!data) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   *data = (struct kk_draw_command){
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .predicate_addr[0] = cmd->state.cond_render.address,
   };

   for (uint32_t i = 0; i < drawCount; ++i) {
      /* Metal validation dislikes empty calls */
      if (pVertexInfo->vertexCount > 0) {
         data->draws[data->draw_count] = (VkDrawIndirectCommand){
            .vertexCount = pVertexInfo->vertexCount,
            .instanceCount = instanceCount,
            .firstVertex = pVertexInfo->firstVertex,
            .firstInstance = firstInstance,
         };
         data->draw_count += 1u;
      }

      pVertexInfo = ((void *)pVertexInfo) + stride;
   }

   if (data->draw_count > 0)
      kk_draw(cmd, data);

   ralloc_free(data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                  uint32_t instanceCount, uint32_t firstIndex,
                  int32_t vertexOffset, uint32_t firstInstance)
{
   /* Metal validation dislikes empty calls */
   if (instanceCount == 0 || indexCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = 1,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indexed_draws[0] =
         {
            .indexCount = indexCount,
            .instanceCount = instanceCount,
            .firstIndex = firstIndex,
            .vertexOffset = vertexOffset,
            .firstInstance = firstInstance,
         },
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount, uint32_t firstInstance,
                          uint32_t stride, const int32_t *pVertexOffset)
{
   /* Metal validation dislikes empty calls */
   if (drawCount == 0 || instanceCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* Build final draw list from parameters */
   struct kk_draw_command *data = ralloc_size(
      NULL, sizeof(struct kk_draw_command) +
               sizeof(VkDrawIndexedIndirectCommand) * (drawCount - 1u));
   if (!data) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   *data = (struct kk_draw_command){
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .predicate_addr[0] = cmd->state.cond_render.address,
   };

   for (uint32_t i = 0; i < drawCount; ++i) {
      /* Metal validation dislikes empty calls */
      if (pIndexInfo->indexCount > 0) {
         data->indexed_draws[data->draw_count] = (VkDrawIndexedIndirectCommand){
            .indexCount = pIndexInfo->indexCount,
            .instanceCount = instanceCount,
            .firstIndex = pIndexInfo->firstIndex,
            .vertexOffset = pVertexOffset != NULL ? *pVertexOffset
                                                  : pIndexInfo->vertexOffset,
            .firstInstance = firstInstance,
         };
         data->draw_count += 1u;
      }

      pIndexInfo = ((void *)pIndexInfo) + stride;
   }

   if (data->draw_count > 0)
      kk_draw(cmd, data);

   ralloc_free(data);
}

/* A venus guest's indirect draw count reaches us unvalidated. One above
 * maxDrawIndirectCount is invalid, and acting on it would encode a Metal draw
 * per count and size the rewritten draw lists from it: drop the draw.
 */
static bool
kk_indirect_count_ok(struct kk_cmd_buffer *cmd, uint32_t count)
{
   return count != 0 &&
          count <= kk_cmd_buffer_device(cmd)
                      ->vk.physical->properties.maxDrawIndirectCount;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirect2KHR(VkCommandBuffer commandBuffer,
                       const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (!kk_indirect_count_ok(cmd, pInfo->drawCount))
      return;

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .indirect = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->drawCount,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexedIndirect2KHR(VkCommandBuffer commandBuffer,
                              const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (!kk_indirect_count_ok(cmd, pInfo->drawCount))
      return;

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indirect = true,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->drawCount,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirectCount2KHR(VkCommandBuffer commandBuffer,
                            const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (!kk_indirect_count_ok(cmd, pInfo->maxDrawCount))
      return;

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .indirect = true,
      .predicate_count = cmd->state.cond_render.enabled ? 2u : 1u,
      .predicate_op[0] = KK_PREDICATE_GT_DRAW_ID,
      .predicate_op[1] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->maxDrawCount,
      .predicate_addr[0] = pInfo->countAddressRange.address,
      .predicate_addr[1] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexedIndirectCount2KHR(VkCommandBuffer commandBuffer,
                                   const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (!kk_indirect_count_ok(cmd, pInfo->maxDrawCount))
      return;

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indirect = true,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 2u : 1u,
      .predicate_op[0] = KK_PREDICATE_GT_DRAW_ID,
      .predicate_op[1] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->maxDrawCount,
      .predicate_addr[0] = pInfo->countAddressRange.address,
      .predicate_addr[1] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}
