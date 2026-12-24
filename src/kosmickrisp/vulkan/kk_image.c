/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_image.h"
#include "kk_limina_work.h"

#include "kk_bo.h"
#include "kk_device.h"
#include "kk_device_memory.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_enum_defines.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_util.h"
#include "wsi_common_private.h"

#include "drm-uapi/drm_fourcc.h"

static bool
vk_format_is_bc(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      return true;
   default:
      return false;
   }
}

static bool
format_is_32bit_float(enum pipe_format p_format)
{
   const struct util_format_description *desc =
      util_format_description(p_format);
   int c = util_format_get_first_non_void_channel(p_format);

   return c >= 0 && desc->channel[c].type == UTIL_FORMAT_TYPE_FLOAT &&
          desc->channel[c].size == 32;
}

static VkFormatFeatureFlags2
kk_get_image_plane_format_features(struct kk_physical_device *pdev,
                                   VkFormat vk_format, VkImageTiling tiling,
                                   uint64_t drm_format_mod)
{
   VkFormatFeatureFlags2 features = 0;

   if (!pdev->info.supports_bc_texture_compression &&
       vk_format_is_bc(vk_format))
      return 0;

   /* Metal does not support linear tiling for compressed formats */
   if (tiling == VK_IMAGE_TILING_LINEAR && vk_format_is_compressed(vk_format))
      return 0;

   enum pipe_format p_format = vk_format_to_pipe_format(vk_format);
   if (p_format == PIPE_FORMAT_NONE)
      return 0;

   /* You can't tile a non-power-of-two */
   if (!util_is_power_of_two_nonzero(util_format_get_blocksize(p_format)))
      return 0;

   const struct kk_va_format *va_format = kk_get_va_format(p_format);
   if (va_format == NULL)
      return 0;

   /* Some formats require a minimum GPU family, or may be texel buffer only */
   if (pdev->info.gpu_apple_family < va_format->gpu_family ||
       va_format->image_feats == 0)
      return 0;

   // Textures can at least be sampled
   features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
   features |= VK_FORMAT_FEATURE_2_BLIT_SRC_BIT;

   /* Not all GPUs support linear filtering of 32bit float formats (A chips) */
   if (va_format->filter && (pdev->info.supports_32_bit_float_filtering ||
                             !format_is_32bit_float(p_format))) {
      features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      if (pdev->vk.supported_extensions.EXT_sampler_filter_minmax)
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
   }

   /* TODO: VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT */
   if (vk_format_has_depth(vk_format)) {
      features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
   }

   /* We disable A8 format due to lower blend pass issues */
   if (va_format->color && tiling != VK_IMAGE_TILING_LINEAR &&
       vk_format != VK_FORMAT_A8_UNORM) {
      features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
      features |= VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      // TODO_KOSMICKRISP Support snorm formats once the following spec issue is
      // resolved: https://gitlab.khronos.org/vulkan/vulkan/-/issues/4293
      if (!vk_format_is_snorm(vk_format))
         features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT;
   }

   if (vk_format_is_depth_or_stencil(vk_format)) {
      if (tiling == VK_IMAGE_TILING_LINEAR)
         return 0;

      features |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   }

   if (va_format->write) {
      features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
      features |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
      features |= VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   }

   if (va_format->atomic)
      features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;

   if (features != 0) {
      features |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;
      features |= VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

      /* Metal does not allow CPU access to combined depth-stencil */
      if (!util_format_is_depth_and_stencil(p_format))
         features |= VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;
   }

   return features;
}

VkFormatFeatureFlags2
kk_get_image_format_features(struct kk_physical_device *pdev,
                             VkFormat vk_format, VkImageTiling tiling,
                             uint64_t drm_format_mod)
{
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(vk_format);
   if (ycbcr_info == NULL) {
      return kk_get_image_plane_format_features(pdev, vk_format, tiling,
                                                drm_format_mod);
   }

   /* For multi-plane, we get the feature flags of each plane separately,
    * then take their intersection as the overall format feature flags
    */
   VkFormatFeatureFlags2 features = ~0ull;
   bool cosited_chroma = false;
   for (uint8_t plane = 0; plane < ycbcr_info->n_planes; plane++) {
      const struct vk_format_ycbcr_plane *plane_info =
         &ycbcr_info->planes[plane];
      features &= kk_get_image_plane_format_features(pdev, plane_info->format,
                                                     tiling, drm_format_mod);
      if (plane_info->denominator_scales[0] > 1 ||
          plane_info->denominator_scales[1] > 1)
         cosited_chroma = true;
   }
   if (features == 0)
      return 0;

   /* Uh... We really should be able to sample from YCbCr */
   assert(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);
   assert(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT);

   /* These aren't allowed for YCbCr formats */
   features &=
      ~(VK_FORMAT_FEATURE_2_BLIT_SRC_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
        VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT);

   /* This is supported on all YCbCr formats */
   features |=
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT;

   if (ycbcr_info->n_planes > 1) {
      /* DISJOINT_BIT implies that each plane has its own separate binding,
       * while SEPARATE_RECONSTRUCTION_FILTER_BIT implies that luma and chroma
       * each have their own, separate filters, so these two bits make sense
       * for multi-planar formats only.
       *
       * For MIDPOINT_CHROMA_SAMPLES_BIT, NVIDIA HW on single-plane interleaved
       * YCbCr defaults to COSITED_EVEN, which is inaccurate and fails tests.
       * This can be fixed with a NIR tweak but for now, we only enable this bit
       * for multi-plane formats. See Issue #9525 on the mesa/main tracker.
       */
      features |=
         VK_FORMAT_FEATURE_DISJOINT_BIT |
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT |
         VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT;
   }

   if (cosited_chroma)
      features |= VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT;

   return features;
}

static VkFormatFeatureFlags2
vk_image_usage_to_format_features(VkImageUsageFlagBits2KHR usage_flag)
{
   assert(util_bitcount64(usage_flag) == 1);
   switch (usage_flag) {
   case VK_IMAGE_USAGE_TRANSFER_SRC_BIT:
      return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_BLIT_SRC_BIT;
   case VK_IMAGE_USAGE_TRANSFER_DST_BIT:
      return VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_BLIT_DST_BIT;
   case VK_IMAGE_USAGE_SAMPLED_BIT:
      return VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
   case VK_IMAGE_USAGE_STORAGE_BIT:
      return VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
   case VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT:
      return VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
   case VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT:
      return VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   case VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT:
      return VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
             VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   case VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR:
      return VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
   default:
      return 0;
   }
}

uint32_t
kk_image_max_dimension(const struct kk_physical_device *pdev,
                       VkImageType image_type)
{
   /* Base values taken from Apple7
    * https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf */
   switch (image_type) {
   case VK_IMAGE_TYPE_1D:
   case VK_IMAGE_TYPE_2D:
      /* Apple10 and later raise the 1D/2D/cube limit to 32768. */
      return pdev->info.gpu_apple_family >= 10 ? 32768 : 16384;
   case VK_IMAGE_TYPE_3D:
      return 2048;
   default:
      UNREACHABLE("Invalid image type");
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);

   const VkImageUsageFlags2KHR all_usage =
      vk_image_format_info_2_usage(pImageFormatInfo) |
      vk_image_format_info_2_stencil_usage(pImageFormatInfo);

   const VkPhysicalDeviceExternalImageFormatInfo *external_info =
      vk_find_struct_const(pImageFormatInfo->pNext,
                           PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);

   /* Initialize to zero in case we return VK_ERROR_FORMAT_NOT_SUPPORTED */
   memset(&pImageFormatProperties->imageFormatProperties, 0,
          sizeof(pImageFormatProperties->imageFormatProperties));

   /* VK_EXT_image_drm_format_modifier: LINEAR is the only modifier we offer,
    * and only for the formats kk_get_drm_format_modifier_features admits. */
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *mod_info =
         vk_find_struct_const(
            pImageFormatInfo->pNext,
            PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT);

      if (mod_info == NULL ||
          mod_info->drmFormatModifier != DRM_FORMAT_MOD_LINEAR ||
          !kk_get_drm_format_modifier_features(pdev, pImageFormatInfo->format))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   /* Metal does not support depth/stencil textures that are not 2D (we make 1D
    * textures 2D) */
   if (vk_format_is_depth_or_stencil(pImageFormatInfo->format) &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_3D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const enum pipe_format p_format =
      vk_format_to_pipe_format(pImageFormatInfo->format);

   /* Metal does not support EAC/ETC formats for 3D textures. */
   if (util_format_is_etc(p_format) &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_3D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(pImageFormatInfo->format);

   /* For the purposes of these checks, we don't care about all the extra
    * YCbCr features and we just want the accumulation of features available
    * to all planes of the given format.
    */
   VkFormatFeatureFlags2 features;
   if (ycbcr_info == NULL) {
      features = kk_get_image_plane_format_features(
         pdev, pImageFormatInfo->format, pImageFormatInfo->tiling, 0u);
   } else {
      features = ~0ull;
      assert(ycbcr_info->n_planes > 0);
      for (uint8_t plane = 0; plane < ycbcr_info->n_planes; plane++) {
         const VkFormat plane_format = ycbcr_info->planes[plane].format;
         features &= kk_get_image_plane_format_features(
            pdev, plane_format, pImageFormatInfo->tiling, 0u);
      }
   }

   if (features == 0)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_3D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* TODO_KOSMICKRISP Linear images cannot be used as color attachments as long
    * as input attachments are changed to arrays. Vulkan specifies that any
    * image format supporting the color attachment feature also supports being
    * used as an input attachment, and Metal disallows arrays for linear
    * textures.
    */
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR &&
       (all_usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (ycbcr_info && pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* Don't support sparse residency */
   if ((pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* From the Vulkan 1.3.279 spec:
    *
    *    VUID-VkImageCreateInfo-tiling-04121
    *
    *    "If tiling is VK_IMAGE_TILING_LINEAR, flags must not contain
    *    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT"
    *
    *    VUID-VkImageCreateInfo-imageType-00970
    *
    *    "If imageType is VK_IMAGE_TYPE_1D, flags must not contain
    *    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT"
    */
   if ((pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) &&
       (pImageFormatInfo->type == VK_IMAGE_TYPE_1D ||
        pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* From the Vulkan 1.3.279 spec:
    *
    *    VUID-VkImageCreateInfo-flags-09403
    *
    *    "If flags contains VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, flags
    *    must not include VK_IMAGE_CREATE_SPARSE_ALIASED_BIT,
    *    VK_IMAGE_CREATE_SPARSE_BINDING_BIT, or
    *    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT"
    */
   if ((pImageFormatInfo->flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) &&
       (pImageFormatInfo->flags & (VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
                                   VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                   VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
       pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const uint32_t max_dim =
      kk_image_max_dimension(pdev, pImageFormatInfo->type);
   assert(util_is_power_of_two_nonzero(max_dim));
   uint32_t maxMipLevels = util_logbase2(max_dim) + 1;
   VkExtent3D maxExtent;
   uint32_t maxArraySize;
   switch (pImageFormatInfo->type) {
   case VK_IMAGE_TYPE_1D:
      maxExtent = (VkExtent3D){max_dim, 1, 1};
      maxArraySize = 2048u;
      break;
   case VK_IMAGE_TYPE_2D:
      maxExtent = (VkExtent3D){max_dim, max_dim, 1};
      maxArraySize = 2048u;
      break;
   case VK_IMAGE_TYPE_3D:
      maxExtent = (VkExtent3D){max_dim, max_dim, max_dim};
      maxArraySize = 1u;
      break;
   default:
      UNREACHABLE("Invalid image type");
   }
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR)
      maxArraySize = 1;

   if (ycbcr_info != NULL || pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR)
      maxMipLevels = 1;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      maxArraySize = 1;
      maxMipLevels = 1;
   }

   VkSampleCountFlags sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_OPTIMAL &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_2D && ycbcr_info == NULL &&
       (features & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                    VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       !(pImageFormatInfo->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       !(all_usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
      sampleCounts = pdev->info.supported_sample_counts;
   }

   /* From the Vulkan 1.2.199 spec:
    *
    *    "VK_IMAGE_CREATE_EXTENDED_USAGE_BIT specifies that the image can be
    *    created with usage flags that are not supported for the format the
    *    image is created with but are supported for at least one format a
    *    VkImageView created from the image can have."
    *
    * If VK_IMAGE_CREATE_EXTENDED_USAGE_BIT is set, views can be created with
    * different usage than the image so we can't always filter on usage.
    * There is one exception to this below for storage.
    */
   VkImageUsageFlags2KHR view_usage = all_usage;
   if (pImageFormatInfo->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
      view_usage = 0;

   u_foreach_bit64(b, view_usage) {
      VkFormatFeatureFlags2 usage_features =
         vk_image_usage_to_format_features(1ull << b);
      if (usage_features && !(features & usage_features))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   const VkExternalMemoryProperties *ext_mem_props = NULL;
   if (external_info != NULL && external_info->handleType != 0) {
      /* We only support heaps since that's the backing for all our memory and
       * simplifies implementation */
      switch (external_info->handleType) {
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
         ext_mem_props = &kk_mtlheap_mem_props;
         break;
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLTEXTURE_BIT_EXT:
         /* The imported texture supplies the layout, so the tiling the caller
          * asks for is not ours to choose — but a LINEAR request would make
          * kk_image_plane_create_texture take the buffer-backed path and ignore
          * the import entirely, so refuse it rather than silently diverge. */
         if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR) {
            return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                             "MTLTexture import image must not be linear");
         }
         ext_mem_props = &kk_mtltexture_mem_props;
         break;
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT:
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT: {
         /* DRM-format-modifier tiling qualifies: our only modifier is
          * DRM_FORMAT_MOD_LINEAR, laid out exactly like TILING_LINEAR. */
         if (pImageFormatInfo->tiling != VK_IMAGE_TILING_LINEAR &&
             pImageFormatInfo->tiling !=
                VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
            return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                             "host memory import image must be linear");
         }
         ext_mem_props = &kk_host_mem_props;
         break;
      }
#if !DETECT_OS_APPLE
      /* Without modifiers a dma-buf image means this driver's own layout, which another
       * KosmicKrisp context binds the same way. */
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
         ext_mem_props = &kk_fd_mem_props;
         break;
#endif
      default:
         /* From the Vulkan 1.3.256 spec:
          *
          *    "If handleType is not compatible with the [parameters] in
          *    VkPhysicalDeviceImageFormatInfo2, then
          *    vkGetPhysicalDeviceImageFormatProperties2 returns
          *    VK_ERROR_FORMAT_NOT_SUPPORTED."
          */
         return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                          "unsupported VkExternalMemoryHandleTypeFlagBits: %s ",
                          vk_ExternalMemoryHandleTypeFlagBits_to_str(
                             external_info->handleType));
      }
   }

   const unsigned plane_count =
      vk_format_get_plane_count(pImageFormatInfo->format);

   /* From the Vulkan 1.3.259 spec, VkImageCreateInfo:
    *
    *    VUID-VkImageCreateInfo-imageCreateFormatFeatures-02260
    *
    *    "If format is a multi-planar format, and if imageCreateFormatFeatures
    *    (as defined in Image Creation Limits) does not contain
    *    VK_FORMAT_FEATURE_DISJOINT_BIT, then flags must not contain
    *    VK_IMAGE_CREATE_DISJOINT_BIT"
    *
    * This is satisfied trivially because we support DISJOINT on all
    * multi-plane formats.  Also,
    *
    *    VUID-VkImageCreateInfo-format-01577
    *
    *    "If format is not a multi-planar format, and flags does not include
    *    VK_IMAGE_CREATE_ALIAS_BIT, flags must not contain
    *    VK_IMAGE_CREATE_DISJOINT_BIT"
    */
   if (plane_count == 1 &&
       !(pImageFormatInfo->flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
       (pImageFormatInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (ycbcr_info &&
       ((pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
        (pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if ((pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
       (all_usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = maxExtent,
      .maxMipLevels = maxMipLevels,
      .maxArrayLayers = maxArraySize,
      .sampleCounts = sampleCounts,
      .maxResourceSize = UINT32_MAX, /* TODO */
   };

   vk_foreach_struct(sType, s, pImageFormatProperties->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES: {
         VkExternalImageFormatProperties *p = s;
         /* From the Vulkan 1.3.256 spec:
          *
          *    "If handleType is 0, vkGetPhysicalDeviceImageFormatProperties2
          *    will behave as if VkPhysicalDeviceExternalImageFormatInfo was
          *    not present, and VkExternalImageFormatProperties will be
          *    ignored."
          *
          * This is true if and only if ext_mem_props == NULL
          */
         if (ext_mem_props != NULL)
            p->externalMemoryProperties = *ext_mem_props;
         break;
      }
      case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES: {
         VkSamplerYcbcrConversionImageFormatProperties *ycbcr_props = s;
         ycbcr_props->combinedImageSamplerDescriptorCount = plane_count;
         break;
      }
      case VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT: {
         VkHostImageCopyDevicePerformanceQueryEXT *host_props = s;
         /* Optimal device access and identical memory layout if optimization
          * is the same both with and without host transfer usage */
         bool with_host_transfer = kk_image_layout_can_optimize(
            pdev, all_usage, pImageFormatInfo->tiling, pImageFormatInfo->flags,
            p_format);
         bool without_host_transfer = kk_image_layout_can_optimize(
            pdev, all_usage & ~VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
            pImageFormatInfo->tiling, pImageFormatInfo->flags, p_format);
         host_props->optimalDeviceAccess =
            with_host_transfer == without_host_transfer;
         host_props->identicalMemoryLayout = host_props->optimalDeviceAccess;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount, VkSparseImageFormatProperties2 *pProperties)
{
   *pPropertyCount = 0;
   return;
}

/* Whether the create info stays inside what KK advertises. Metal asserts on a
 * texture descriptor past its limits, and KK's layout keeps per-level arrays of
 * KK_MAX_MIP_LEVELS entries, one more than the levels they describe. Invalid
 * usage reaches both, and under venus a guest sends it unchecked. */
static bool
kk_image_create_info_is_valid(const struct kk_physical_device *pdev,
                              const VkImageCreateInfo *pCreateInfo)
{
   if (pCreateInfo->imageType != VK_IMAGE_TYPE_1D &&
       pCreateInfo->imageType != VK_IMAGE_TYPE_2D &&
       pCreateInfo->imageType != VK_IMAGE_TYPE_3D)
      return false;

   const VkExtent3D *extent = &pCreateInfo->extent;
   const uint32_t max_dim =
      kk_image_max_dimension(pdev, pCreateInfo->imageType);
   if (extent->width == 0 || extent->height == 0 || extent->depth == 0 ||
       extent->width > max_dim || extent->height > max_dim ||
       extent->depth > max_dim)
      return false;

   if (pCreateInfo->arrayLayers == 0 || pCreateInfo->arrayLayers > 2048)
      return false;

   const uint32_t full_chain =
      util_logbase2(MAX3(extent->width, extent->height, extent->depth)) + 1;
   if (pCreateInfo->mipLevels == 0 || pCreateInfo->mipLevels > full_chain ||
       pCreateInfo->mipLevels >= KK_MAX_MIP_LEVELS)
      return false;

   return true;
}

static VkResult
kk_image_init(struct kk_device *dev, struct kk_image *image,
              const VkImageCreateInfo *pCreateInfo)
{
   if (!kk_image_create_info_is_valid(kk_device_physical(dev), pCreateInfo)) {
      mesa_loge("kk: refusing a %ux%ux%u image with %u levels and %u layers, "
                "outside what KK advertises",
                pCreateInfo->extent.width, pCreateInfo->extent.height,
                pCreateInfo->extent.depth, pCreateInfo->mipLevels,
                pCreateInfo->arrayLayers);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   vk_image_init(&dev->vk, &image->vk, pCreateInfo);

   if ((image->vk.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       image->vk.samples > 1) {
      image->vk.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
      image->vk.stencil_usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
   }

   if (image->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
      image->vk.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
   if (image->vk.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) {
      if (util_format_is_depth_or_stencil(
             vk_format_to_pipe_format(image->vk.format))) {
         image->vk.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
         image->vk.stencil_usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
      } else {
         image->vk.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      }
   }

   image->plane_count = vk_format_get_plane_count(pCreateInfo->format);
   image->disjoint = image->plane_count > 1 &&
                     (pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT);

   /* VK_EXT_image_drm_format_modifier: DRM_FORMAT_MOD_LINEAR is the only
    * modifier we advertise, so it is the only one a valid LIST can offer us
    * and the only one a valid EXPLICIT can name. A multi-plane image is
    * disjoint, every plane in memory of its own (limina: one surface per
    * plane), since no single allocation lays its planes out for us. */
   uint32_t explicit_row_stride_B[3] = {0};
   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      if (image->plane_count > 1 && !image->disjoint)
         return vk_errorf(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                          "a multi-plane image with a modifier must be disjoint");

      const VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_explicit_info =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
      if (mod_explicit_info) {
         if (mod_explicit_info->drmFormatModifier != DRM_FORMAT_MOD_LINEAR ||
             mod_explicit_info->drmFormatModifierPlaneCount != image->plane_count)
            return vk_errorf(dev,
                             VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                             "unsupported DRM format modifier 0x%" PRIx64
                             " (plane count %u)",
                             mod_explicit_info->drmFormatModifier,
                             mod_explicit_info->drmFormatModifierPlaneCount);
         for (uint8_t p = 0; p < image->plane_count; p++) {
            const VkSubresourceLayout *pl = &mod_explicit_info->pPlaneLayouts[p];
            /* A disjoint image's planes each start their own memory. */
            if ((pl->offset != 0 && image->plane_count != 1) || pl->rowPitch > UINT32_MAX)
               return vk_errorf(dev,
                                VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                                "unsupported explicit plane %u layout (offset %" PRIu64
                                ", rowPitch %" PRIu64 ")",
                                p, pl->offset, pl->rowPitch);
            explicit_row_stride_B[p] = pl->rowPitch;
            image->planes[p].layout_offset_B = pl->offset;
         }
      } else {
         const VkImageDrmFormatModifierListCreateInfoEXT *mod_list_info =
            vk_find_struct_const(pCreateInfo->pNext,
                                 IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
         bool has_linear = false;
         for (uint32_t i = 0;
              mod_list_info && i < mod_list_info->drmFormatModifierCount; i++)
            has_linear |=
               mod_list_info->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR;
         if (!has_linear)
            return vk_errorf(dev,
                             VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                             "modifier list offers none we support (LINEAR)");
      }

      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_INVALID);
      image->vk.drm_format_mod = DRM_FORMAT_MOD_LINEAR;
   }

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(pCreateInfo->format);
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      VkFormat format =
         ycbcr_info ? ycbcr_info->planes[plane].format : pCreateInfo->format;
      const uint8_t width_scale =
         ycbcr_info ? ycbcr_info->planes[plane].denominator_scales[0] : 1;
      const uint8_t height_scale =
         ycbcr_info ? ycbcr_info->planes[plane].denominator_scales[1] : 1;
      kk_image_layout_init(dev, &image->vk, vk_format_to_pipe_format(format),
                           width_scale, height_scale, explicit_row_stride_B[plane],
                           &image->planes[plane].layout);
   }

   /* An EXPLICIT rowPitch we could not adopt (narrower than Metal's minimum
    * for this format/width, or violating its linear-texture row alignment) is
    * an invalid plane layout — app-side undefined behavior, which we define as
    * "the image uses the computed pitch instead", loudly. Rationale: in the VM
    * stack the exporter's buffer at the same width really does have this pitch,
    * so substituting stays coherent end to end. That is ENFORCED, not
    * coincidental: virglrenderer (limina 5c76245) forces the exported
    * IOSurface's bytesPerRow to Metal's minimumLinearTextureAlignment for the
    * format, precisely so the pitch we compute here is the truth. Before that
    * fix IOSurface's own 256-byte row alignment won and every linear import
    * addressed rows short — diagonal shear in every GL window, with this log
    * line silent at most of the affected widths. If that virgl commit is ever
    * reverted or the exporter changes, this substitution goes back to
    * corrupting; and the transition-era guest driver
    * (mesa 0010(b)) fabricates tight-packed pitches that are wrong exactly
    * when width*bpp misses the alignment. The queries always report the pitch
    * actually in use, never the rejected value — the claim stays truthful.
    * This log line disappearing is the tripwire that the guest went truthful. */
   for (uint8_t p = 0; p < image->plane_count; p++) {
      if (explicit_row_stride_B[p] != 0 &&
          image->planes[p].layout.linear_stride_B != explicit_row_stride_B[p]) {
         fprintf(stderr,
                 "[KK-MODIFIER] EXPLICIT plane %u rowPitch %u unusable (minimum %u, "
                 "alignment %" PRIu64 "); using the computed pitch\n",
                 p, explicit_row_stride_B[p], image->planes[p].layout.linear_stride_B,
                 image->planes[p].layout.align_B);
      }
   }

   return VK_SUCCESS;
}

static void
kk_image_plane_size_align_B(struct kk_device *dev, const struct kk_image *image,
                            const struct kk_image_plane *plane,
                            uint64_t *size_B_out, uint64_t *align_B_out)
{
   *size_B_out = plane->layout_offset_B + plane->layout.size_B;
   *align_B_out = plane->layout.align_B;
}

static void
kk_image_plane_finish(struct kk_device *dev, struct kk_image_plane *plane,
                      VkImageCreateFlags create_flags,
                      const VkAllocationCallbacks *pAllocator)
{
   /* limina: bisection knob, LIMINA_KK_TEX_LEAK=1. The counterpart of LIMINA_KK_VIEW_LEAK for
    * the image's own textures: a descriptor caches a MTLResourceID, and a released texture can
    * have its ID reissued to an unrelated one, which is what a scattered read fault in a draw
    * whose attachments are alive would look like. Leaking makes that unrepresentable. Costs
    * memory without bound -- a bisection arm, never a shipping mode. */
   {
      static int leak = -1;
      if (leak < 0) {
         const char *e = getenv("LIMINA_KK_TEX_LEAK");
         leak = e && e[0] && e[0] != '0';
         if (leak)
            fprintf(stderr, "[LIMINA] KK image textures LEAKING (LIMINA_KK_TEX_LEAK)\n");
      }
      if (leak)
         return;
   }

   if (plane->mtl_handle != NULL) {
      kk_limina_addr_log("img- tex=%p gpu=0x%llx..0x%llx %ux%u s%u fmt%u",
                         (void *)plane->mtl_handle, (unsigned long long)plane->addr,
                         (unsigned long long)(plane->addr + plane->layout.size_B),
                         plane->layout.width_px, plane->layout.height_px,
                         (unsigned)plane->layout.sample_count_sa,
                         (unsigned)plane->layout.format.mtl);
      KK_TEX_CENSUS_RELEASE(); /* limina census */
      kk_device_remove_texture_from_residency_set(dev, plane->mtl_handle);
      mtl_release(plane->mtl_handle);
   }
   if (plane->mtl_handle_array != NULL) {
      KK_TEX_CENSUS_RELEASE(); /* limina census */
      kk_device_remove_texture_from_residency_set(dev, plane->mtl_handle_array);
      mtl_release(plane->mtl_handle_array);
   }
   /* limina: free the private heap-backed bo, if this plane got one (heap-less backing). */
   if (plane->private_bo != NULL)
      kk_destroy_bo(dev, plane->private_bo);
}

static void
kk_image_finish(struct kk_device *dev, struct kk_image *image,
                const VkAllocationCallbacks *pAllocator)
{
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      kk_image_plane_finish(dev, &image->planes[plane], image->vk.create_flags,
                            pAllocator);
   }

   vk_image_finish(&image->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   struct kk_image *image;
   VkResult result;

   if (wsi_common_is_swapchain_image(pCreateInfo))
      return wsi_common_create_swapchain_image(&pdev->wsi_device, pCreateInfo,
                                               pImage);

   image = vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*image), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!image)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = kk_image_init(dev, image, pCreateInfo);
   if (result != VK_SUCCESS) {
      vk_free2(&dev->vk.alloc, pAllocator, image);
      return result;
   }

   *pImage = kk_image_to_handle(image);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyImage(VkDevice device, VkImage _image,
                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_image, image, _image);

   if (!image)
      return;

   kk_image_finish(dev, image, pAllocator);
   vk_free2(&dev->vk.alloc, pAllocator, image);
}

static void
kk_image_plane_add_req(struct kk_device *dev, const struct kk_image *image,
                       const struct kk_image_plane *plane, uint64_t *size_B,
                       uint32_t *align_B)
{
   assert(util_is_power_of_two_or_zero64(*align_B));
   uint64_t plane_size_B, plane_align_B;
   kk_image_plane_size_align_B(dev, image, plane, &plane_size_B,
                               &plane_align_B);

   *align_B = MAX2(*align_B, plane_align_B);
   *size_B = align64(*size_B, plane_align_B);
   *size_B += plane_size_B;
}

static void
kk_get_image_memory_requirements(struct kk_device *dev, struct kk_image *image,
                                 VkImageAspectFlags aspects,
                                 VkMemoryRequirements2 *pMemoryRequirements)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   uint32_t memory_types = (1 << pdev->mem_type_count) - 1;

   /* Remove non host visible heaps from the types for host image copy in case
    * of potential issues. This should be removed when we get ReBAR.
    */
   if (image->vk.usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT) {
      for (uint32_t i = 0; i < pdev->mem_type_count; i++) {
         if (!(pdev->mem_types[i].propertyFlags &
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            memory_types &= ~BITFIELD_BIT(i);
      }
   }

   // TODO hope for the best?

   uint64_t size_B = 0;
   uint32_t align_B = 0;
   if (image->disjoint) {
      uint8_t plane = kk_image_memory_aspects_to_plane(image, aspects);
      kk_image_plane_add_req(dev, image, &image->planes[plane], &size_B,
                             &align_B);
   } else {
      for (unsigned plane = 0; plane < image->plane_count; plane++) {
         kk_image_plane_add_req(dev, image, &image->planes[plane], &size_B,
                                &align_B);
      }
   }

   pMemoryRequirements->memoryRequirements.memoryTypeBits = memory_types;
   pMemoryRequirements->memoryRequirements.alignment = align_B;
   pMemoryRequirements->memoryRequirements.size = size_B;

   vk_foreach_struct(sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *dedicated = ext;
         dedicated->prefersDedicatedAllocation =
            image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
         dedicated->requiresDedicatedAllocation =
            image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_GetImageMemoryRequirements2(VkDevice device,
                               const VkImageMemoryRequirementsInfo2 *pInfo,
                               VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_image, image, pInfo->image);

   const VkImagePlaneMemoryRequirementsInfo *plane_info =
      vk_find_struct_const(pInfo->pNext, IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO);
   const VkImageAspectFlags aspects =
      image->disjoint ? plane_info->planeAspect : image->vk.aspects;

   kk_get_image_memory_requirements(dev, image, aspects, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceImageMemoryRequirements(VkDevice device,
                                    const VkDeviceImageMemoryRequirements *pInfo,
                                    VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_image image = {0};

   if (kk_image_init(dev, &image, pInfo->pCreateInfo) != VK_SUCCESS) {
      pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){0};
      return;
   }

   const VkImageAspectFlags aspects =
      image.disjoint ? pInfo->planeAspect : image.vk.aspects;

   kk_get_image_memory_requirements(dev, &image, aspects, pMemoryRequirements);

   kk_image_finish(dev, &image, NULL);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetImageSparseMemoryRequirements2(
   VkDevice device, const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0u;
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceImageSparseMemoryRequirements(
   VkDevice device, const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0u;
}

static void
kk_get_image_subresource_layout(struct kk_device *dev, struct kk_image *image,
                                const VkImageSubresource2KHR *pSubresource,
                                VkSubresourceLayout2KHR *pLayout)
{
   const VkImageSubresource *isr = &pSubresource->imageSubresource;

   const uint8_t p = kk_image_memory_aspects_to_plane(image, isr->aspectMask);
   const struct kk_image_plane *plane = &image->planes[p];

   uint64_t offset_B = 0;
   if (!image->disjoint) {
      uint32_t align_B = 0;
      for (unsigned i = 0; i < p; i++) {
         kk_image_plane_add_req(dev, image, &image->planes[i], &offset_B,
                                &align_B);
      }
   }

   pLayout->subresourceLayout = (VkSubresourceLayout){
      .offset = offset_B + plane->layout_offset_B,
      .size = plane->layout.size_B,
      .rowPitch = plane->layout.linear_stride_B,
      .arrayPitch = plane->layout.layer_stride_B,
      .depthPitch = 1u,
   };

   VkSubresourceHostMemcpySize *memcpy_size =
      vk_find_struct(pLayout, SUBRESOURCE_HOST_MEMCPY_SIZE_EXT);
   if (memcpy_size) {
      memcpy_size->size = pLayout->subresourceLayout.size;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_GetImageSubresourceLayout2KHR(VkDevice device, VkImage _image,
                                 const VkImageSubresource2KHR *pSubresource,
                                 VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_image, image, _image);

   kk_get_image_subresource_layout(dev, image, pSubresource, pLayout);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceImageSubresourceLayoutKHR(
   VkDevice device, const VkDeviceImageSubresourceInfoKHR *pInfo,
   VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_image image = {0};

   if (kk_image_init(dev, &image, pInfo->pCreateInfo) != VK_SUCCESS) {
      pLayout->subresourceLayout = (VkSubresourceLayout){0};
      return;
   }

   kk_get_image_subresource_layout(dev, &image, pInfo->pSubresource, pLayout);

   kk_image_finish(dev, &image, NULL);
}

mtl_texture *
kk_image_plane_create_texture(struct kk_image_plane *plane,
                              struct kk_image_layout *layout, uint64_t offset_B)
{
   uint64_t mem_offset_B = plane->mem_offset_B + offset_B;

   /* Linear textures in Metal need to be allocated through a buffer... */
   if (plane->layout.linear)
      return mtl_new_texture_with_descriptor_linear(plane->mem->bo->map, layout,
                                                    mem_offset_B);

   /* limina: a tiled plane bound to heap-less (venus host-imported) memory was given its own
    * dedicated heap-backed bo in kk_image_plane_bind; texture it from that heap at offset 0. */
   if (plane->private_bo != NULL)
      return mtl_new_texture_with_descriptor(plane->private_bo->mtl_handle, layout,
                                             0u);

   return mtl_new_texture_with_descriptor(plane->mem->bo->mtl_handle, layout,
                                          mem_offset_B);
}

/* LIMINA_KK_IMPORT_TRACE: per-texture import logging. Off by default — it is one line per
 * adopted texture, which is thousands a second at frame rate. */
static bool
kk_limina_import_trace(void)
{
   static int on = -1;
   if (unlikely(on < 0)) {
      const char *e = getenv("LIMINA_KK_IMPORT_TRACE");
      on = e && e[0] && e[0] != '0';
   }
   return on;
}

static VkResult
kk_image_plane_bind(struct kk_device *dev, struct kk_image *image,
                    struct kk_image_plane *plane, struct kk_device_memory *mem,
                    uint64_t *offset_B)
{
   uint64_t plane_size_B, plane_align_B;
   kk_image_plane_size_align_B(dev, image, plane, &plane_size_B,
                               &plane_align_B);
   *offset_B = align64(*offset_B, plane_align_B);

   /* VK_EXT_external_memory_metal, MTLTEXTURE handle: the imported texture IS
    * the image's storage, so adopt it instead of creating one. The handle type
    * is DEDICATED_ONLY, so this binds a single-plane image at offset 0 — a
    * disjoint/multi-plane image would need one handle per plane, which we do
    * not accept. Validate against the texture we were actually given: Vulkan
    * says a mismatched handle is undefined, and Metal will not complain later,
    * it will just render somewhere unexpected. */
   if (mem->bo->texture) {
      struct mtl_texture_props props;
      mtl_texture_get_props(mem->bo->texture, &props);

      /* Validate HARD, and especially on format and usage. Adopting a texture
       * verbatim has a known, proven silent-failure mode: on a usage or format
       * mismatch Metal does not complain, the render simply no-ops and the
       * texture's memory is never written (observed on the MoltenVK equivalent of
       * this path — a magenta-prefilled scanout surface stayed pure magenta). A
       * wrong image here is therefore invisible at every later layer, so it has to
       * die at bind time. */
      const bool geometry_ok =
         (image->plane_count == 1 || image->disjoint) && *offset_B == 0 &&
         props.width == plane->layout.width_px &&
         props.height == plane->layout.height_px &&
         props.mip_levels == plane->layout.levels &&
         props.array_length == plane->layout.layers &&
         props.sample_count == plane->layout.sample_count_sa &&
         props.texture_type == (uint32_t)plane->layout.type;
      const bool format_ok = props.pixel_format == plane->layout.format.mtl;

      /* limina: an sRGB image over a linear-format imported texture is the ONE mismatch worth
       * accepting rather than rejecting. It is exactly what the scanout path produces -- venus
       * imports a BGRA8Unorm IOSurface (fmt 80) and the guest binds a BGRA8Unorm_sRGB image
       * (fmt 81) to it -- and it is not the silent-wrong-render class the hard reject exists
       * for: the two formats have identical memory layout and Metal's own texture view does
       * the sRGB reinterpretation. Rejecting it instead left the plane with a NULL texture,
       * whose attachment then made an attachment-less render pass and AGX aborted the whole
       * process from inside the Metal compiler (see mtl_new_render_command_encoder_with_-
       * descriptor and spikes/agx-compiler-abort in the limina tree).
       *
       * Gate it tightly: the formats must be exactly each other's linear/sRGB counterpart, and
       * the imported texture must carry MTLTextureUsagePixelFormatView -- without that bit
       * newTextureViewWithPixelFormat: cannot reinterpret and returns nil. Every other
       * mismatch keeps dying loudly at bind time. */
      const enum pipe_format linear_pipe =
         util_format_linear(plane->layout.format.pipe);
      const struct kk_va_format *linear_fmt =
         linear_pipe != plane->layout.format.pipe ? kk_get_va_format(linear_pipe) : NULL;
      const bool srgb_view_ok =
         !format_ok && linear_fmt != NULL &&
         props.pixel_format == (uint32_t)linear_fmt->mtl_pixel_format &&
         (props.usage & MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW) != 0u;
      /* The texture must offer at least what the image will ask of it; extra
       * usage bits on the imported texture are harmless. */
      const bool usage_ok =
         (props.usage & (uint32_t)plane->layout.usage) == (uint32_t)plane->layout.usage;
      if (!geometry_ok || (!format_ok && !srgb_view_ok) || !usage_ok) {
         fprintf(stderr,
                 "[LIMINA-KK-IMPORT] REJECTED MTLTexture (geom=%d fmt=%d usage=%d): "
                 "tex %ux%u type=%u samples=%u lv=%u ly=%u fmt=%u usage=0x%x | image "
                 "%ux%u type=%u samples=%u lv=%u ly=%u fmt=%u usage=0x%x\n",
                 geometry_ok, format_ok, usage_ok, (unsigned)props.width,
                 (unsigned)props.height, props.texture_type, props.sample_count,
                 props.mip_levels, props.array_length, props.pixel_format, props.usage,
                 plane->layout.width_px, plane->layout.height_px,
                 (unsigned)plane->layout.type, plane->layout.sample_count_sa,
                 plane->layout.levels, plane->layout.layers, plane->layout.format.mtl,
                 (unsigned)plane->layout.usage);
         return vk_errorf(
            dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
            "imported MTLTexture does not match the image it is bound to "
            "(geometry_ok=%d format_ok=%d usage_ok=%d): texture %ux%u type=%u "
            "samples=%u levels=%u layers=%u fmt=%u usage=0x%x vs image %ux%u "
            "type=%u samples=%u levels=%u layers=%u fmt=%u usage=0x%x "
            "(planes=%u offset=%" PRIu64 ")",
            geometry_ok, format_ok, usage_ok, (unsigned)props.width,
            (unsigned)props.height, props.texture_type, props.sample_count,
            props.mip_levels, props.array_length, props.pixel_format, props.usage,
            plane->layout.width_px, plane->layout.height_px,
            (unsigned)plane->layout.type, plane->layout.sample_count_sa,
            plane->layout.levels, plane->layout.layers, plane->layout.format.mtl,
            (unsigned)plane->layout.usage, image->plane_count, *offset_B);
      }

      plane->mem = mem;
      plane->mem_offset_B = 0u;
      /* limina: when the import needed the sRGB reinterpretation, the plane owns the VIEW, not
       * the imported texture -- so the rest of KK sees a handle in the image's own format, as
       * it would for a texture it allocated itself. The view retains its parent. */
      if (srgb_view_ok) {
         plane->mtl_handle = mtl_new_texture_view_with_format(
            mem->bo->texture, plane->layout.format.mtl);
         if (plane->mtl_handle == NULL)
            return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                             "could not reinterpret imported MTLTexture (fmt %u) as the "
                             "image format (fmt %u)",
                             props.pixel_format, plane->layout.format.mtl);
      } else {
         plane->mtl_handle = mtl_retain(mem->bo->texture);
      }
      KK_TEX_CENSUS_ACQUIRE(); /* limina census: adopted import (or its sRGB view) */
      plane->addr = 0u;
      /* limina: one line per adopted texture is thousands a second at frame rate — 1.4 GB of
       * dogfood supervisor log in 45 minutes. Keep it for import debugging, behind a switch. */
      if (unlikely(kk_limina_import_trace()))
         fprintf(stderr,
              "[LIMINA-KK-IMPORT] adopted MTLTexture %p (srgb_view=%d) for image plane: %ux%u "
              "type=%u fmt=%u usage=0x%x (image usage=0x%x linear=%u optimized=%u)\n",
              mem->bo->texture, srgb_view_ok, plane->layout.width_px, plane->layout.height_px,
              props.texture_type, props.pixel_format, props.usage,
              (unsigned)plane->layout.usage, plane->layout.linear,
              plane->layout.optimized_layout);
      *offset_B += plane_size_B;
      return VK_SUCCESS;
   }

   /* limina: venus host-imports some VkDeviceMemory as a plain Metal buffer with NO heap
    * (mem->bo->mtl_handle == NULL) — observed with wgpu, which maps the only host-visible memory
    * type, so venus imports the guest pages. A non-linear (tiled) image cannot be textured from a
    * buffer, so give this plane its own heap-backed bo and texture from that. Safe: an OPTIMAL
    * image is opaque to the guest CPU (touched only via GPU copies/renders), so its host storage
    * living in a private heap rather than the imported buffer is transparent. */
   if (!plane->layout.linear && mem->bo->mtl_handle == NULL) {
      VkResult result = kk_alloc_bo(dev, &dev->vk.base, plane_size_B, plane_align_B,
                                    &plane->private_bo);
      if (result != VK_SUCCESS)
         return result;
   }
   assert(plane->layout.linear || mem->bo->mtl_handle || plane->private_bo);

   if (plane->layout_offset_B % plane->layout.align_B)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "a linear texture cannot start at offset %" PRIu64 " of its memory",
                       plane->layout_offset_B);

   plane->mem = mem;
   plane->mem_offset_B = *offset_B + plane->layout_offset_B;
   plane->mtl_handle = kk_image_plane_create_texture(plane, &plane->layout, 0u);
   if (plane->mtl_handle == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   if (image->vk.base.object_name)
      mtl_resource_set_label(plane->mtl_handle, image->vk.base.object_name);

   KK_TEX_CENSUS_ACQUIRE(); /* limina census: freshly created plane texture */

   /* limina DIAGNOSTIC: name the texture so Metal's debug layer identifies it. Its
    * reports otherwise say "(Label: (null))", which cannot be acted on -- naming them is
    * what turned "some attachment is not resident" into "the 4-sample one is". Only worth
    * the snprintf and the NSString when something is reading labels. */
   static int label = -1;
   if (label < 0) {
      const char *dbg = getenv("MTL_DEBUG_LAYER");
      label = (dbg && strcmp(dbg, "0") != 0) || getenv("LIMINA_KK_LABELS") != NULL;
   }
   if (label) {
      char lbl[128];
      snprintf(lbl, sizeof(lbl),
               "kkimg %ux%u s=%u fmt=%u ty=%u lv=%u ly=%u use=0x%x %s%s",
               plane->layout.width_px, plane->layout.height_px,
               (unsigned)plane->layout.sample_count_sa, (unsigned)plane->layout.format.mtl,
               (unsigned)plane->layout.type, (unsigned)plane->layout.levels,
               (unsigned)plane->layout.layers, (unsigned)plane->layout.usage,
               plane->layout.linear ? "linear" : "tiled",
               plane->private_bo ? " privbo" : "");
      mtl_limina_set_label(plane->mtl_handle, lbl);
   }

   /* limina: put the texture itself in the residency set, not just the heap it was
    * placed on. Metal's validation reports these textures as "not added to any
    * residency set on the command buffer or command queue" even though their heap is
    * in it, and an MSAA attachment used that way takes a GPU address fault. */
   kk_device_add_texture_to_residency_set(dev, plane->mtl_handle);
   plane->addr = mem->bo->gpu + plane->mem_offset_B;

   kk_limina_addr_log("img+ tex=%p gpu=0x%llx..0x%llx %ux%u s%u fmt%u", (void *)plane->mtl_handle,
                      (unsigned long long)plane->addr,
                      (unsigned long long)(plane->addr + plane->layout.size_B),
                      plane->layout.width_px, plane->layout.height_px,
                      (unsigned)plane->layout.sample_count_sa,
                      (unsigned)plane->layout.format.mtl);

   /* Create auxiliary 2D array texture for 3D images so we can use 2D views of
    * it */
   if (plane->layout.type == MTL_TEXTURE_TYPE_3D &&
       (image->vk.create_flags &
        (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
         VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT))) {
      struct kk_image_layout array_layout = plane->layout;
      array_layout.type = MTL_TEXTURE_TYPE_2D_ARRAY;
      array_layout.layers = array_layout.layers * array_layout.depth_px;
      array_layout.depth_px = 1u;
      /* A 3D image's mip chain runs as far as its depth does, but a 2D array's
       * only as far as its width and height, and Metal aborts on a descriptor
       * asking for more: a legal 8x4x16 image with five levels takes the
       * process down. Levels past the 2D chain get no 2D view. */
      const uint32_t levels_2d =
         util_logbase2(MAX2(array_layout.width_px, array_layout.height_px)) + 1;
      array_layout.levels = MIN2(array_layout.levels, levels_2d);
      /* limina: honor the private heap-backed bo (heap-less host-imported backing) here too. */
      plane->mtl_handle_array = mtl_new_texture_with_descriptor(
         plane->private_bo ? plane->private_bo->mtl_handle : mem->bo->mtl_handle,
         &array_layout, plane->private_bo ? 0u : *offset_B);
      if (plane->mtl_handle_array == NULL)
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      if (image->vk.base.object_name)
         mtl_resource_set_label(plane->mtl_handle_array,
                                image->vk.base.object_name);
      KK_TEX_CENSUS_ACQUIRE(); /* limina census: 3D array aux texture */
      kk_device_add_texture_to_residency_set(dev, plane->mtl_handle_array);
   }

   *offset_B += plane_size_B;

   return VK_SUCCESS;
}

static VkResult
kk_bind_image_memory(struct kk_device *dev, const VkBindImageMemoryInfo *info)
{
   VK_FROM_HANDLE(kk_device_memory, mem, info->memory);
   VK_FROM_HANDLE(kk_image, image, info->image);
   VkResult result;

   /* Ignore this struct on Android, we cannot access swapchain structures
    * there. */
#ifdef KK_USE_WSI_PLATFORM
   const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
      vk_find_struct_const(info->pNext, BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

   if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(wsi_swapchain, swapchain, swapchain_info->swapchain);
      VkImage _wsi_image =
         swapchain->get_wsi_image(swapchain, swapchain_info->imageIndex)->image;
      VK_FROM_HANDLE(kk_image, wsi_img, _wsi_image);

      assert(image->plane_count == 1);
      assert(wsi_img->plane_count == 1);

      struct kk_image_plane *plane = &image->planes[0];
      struct kk_image_plane *swapchain_plane = &wsi_img->planes[0];

      /* Copy swapchain plane data retaining relevant resources. */
      plane->layout = swapchain_plane->layout;
      plane->mtl_handle = mtl_retain(swapchain_plane->mtl_handle);
      KK_TEX_CENSUS_ACQUIRE(); /* limina census: swapchain plane adoption */
      plane->mtl_handle_array =
         swapchain_plane->mtl_handle_array
            ? mtl_retain(swapchain_plane->mtl_handle_array)
            : NULL;
      if (plane->mtl_handle_array)
         KK_TEX_CENSUS_ACQUIRE(); /* limina census */
      plane->addr = swapchain_plane->addr;

      return VK_SUCCESS;
   }
#endif

   uint64_t offset_B = info->memoryOffset;
   if (image->disjoint) {
      const VkBindImagePlaneMemoryInfo *plane_info =
         vk_find_struct_const(info->pNext, BIND_IMAGE_PLANE_MEMORY_INFO);
      const uint8_t plane =
         kk_image_memory_aspects_to_plane(image, plane_info->planeAspect);
      result =
         kk_image_plane_bind(dev, image, &image->planes[plane], mem, &offset_B);
      if (result != VK_SUCCESS)
         return result;
   } else {
      for (unsigned plane = 0; plane < image->plane_count; plane++) {
         result = kk_image_plane_bind(dev, image, &image->planes[plane], mem,
                                      &offset_B);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_BindImageMemory2(VkDevice device, uint32_t bindInfoCount,
                    const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VkResult first_error_or_success = VK_SUCCESS;

   for (uint32_t i = 0; i < bindInfoCount; ++i) {
      VkResult result = kk_bind_image_memory(dev, &pBindInfos[i]);

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status != NULL && status->pResult != NULL)
         *status->pResult = result;

      if (first_error_or_success == VK_SUCCESS)
         first_error_or_success = result;
   }

   return first_error_or_success;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetImageOpaqueCaptureDescriptorDataEXT(
   VkDevice _device, const VkImageCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   return VK_SUCCESS;
}

struct kk_host_copy_info {
   struct mtl_texture_memory_copy mtl_data;
   size_t buffer_slice_size_B;
};

static struct kk_host_copy_info
vk_image_to_memory_copy_to_mtl_texture_memory_copy(
   const VkImageToMemoryCopy *region, const struct kk_image_plane *plane)
{
   struct kk_host_copy_info copy;
   enum pipe_format p_format = plane->layout.format.pipe;
   if (region->imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT)
      p_format = util_format_get_depth_only(p_format);
   else if (region->imageSubresource.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT)
      p_format = PIPE_FORMAT_S8_UINT;

   const uint32_t buffer_width = region->memoryRowLength
                                    ? region->memoryRowLength
                                    : region->imageExtent.width;
   const uint32_t buffer_height = region->memoryImageHeight
                                     ? region->memoryImageHeight
                                     : region->imageExtent.height;

   const uint32_t buffer_stride_B =
      util_format_get_stride(p_format, buffer_width);
   const uint32_t buffer_size_2d_B =
      util_format_get_2d_size(p_format, buffer_stride_B, buffer_height);

   /* Metal requires this value to be 0 for 2D images, otherwise the number of
    * bytes between each 2D image of a 3D texture */
   copy.mtl_data.buffer_2d_image_size_B =
      plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   copy.mtl_data.buffer_stride_B = buffer_stride_B;
   copy.mtl_data.image_size = vk_extent_3d_to_mtl_size(&region->imageExtent);
   copy.mtl_data.image_origin =
      vk_offset_3d_to_mtl_origin(&region->imageOffset);
   copy.mtl_data.image_level = region->imageSubresource.mipLevel;
   copy.buffer_slice_size_B = buffer_size_2d_B * region->imageExtent.depth;

   return copy;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CopyImageToMemory(UNUSED VkDevice device,
                     const VkCopyImageToMemoryInfo *pCopyImageToMemoryInfo)
{
   VK_FROM_HANDLE(kk_image, image, pCopyImageToMemoryInfo->srcImage);

   for (unsigned r = 0; r < pCopyImageToMemoryInfo->regionCount; r++) {
      const VkImageToMemoryCopy *region = &pCopyImageToMemoryInfo->pRegions[r];

      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];

      struct kk_host_copy_info info =
         vk_image_to_memory_copy_to_mtl_texture_memory_copy(region, plane);

      uint8_t *host_ptr = region->pHostPointer;
      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         mtl_texture_get_bytes(plane->mtl_handle, host_ptr, &info.mtl_data);
         host_ptr += info.buffer_slice_size_B;
      }
   }

   return VK_SUCCESS;
}

static struct kk_host_copy_info
vk_memory_to_image_copy_to_mtl_texture_memory_copy(
   const VkMemoryToImageCopy *region, const struct kk_image_plane *plane)
{
   /* Prevent code duplication by mapping between structures */
   const VkImageToMemoryCopy mapped = {
      .memoryRowLength = region->memoryRowLength,
      .memoryImageHeight = region->memoryImageHeight,
      .imageSubresource = region->imageSubresource,
      .imageOffset = region->imageOffset,
      .imageExtent = region->imageExtent,
   };
   return vk_image_to_memory_copy_to_mtl_texture_memory_copy(&mapped, plane);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CopyMemoryToImage(UNUSED VkDevice device,
                     const VkCopyMemoryToImageInfo *pCopyMemoryToImageInfo)
{
   VK_FROM_HANDLE(kk_image, image, pCopyMemoryToImageInfo->dstImage);

   for (int r = 0; r < pCopyMemoryToImageInfo->regionCount; r++) {
      const VkMemoryToImageCopy *region = &pCopyMemoryToImageInfo->pRegions[r];

      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];

      struct kk_host_copy_info info =
         vk_memory_to_image_copy_to_mtl_texture_memory_copy(region, plane);

      const uint8_t *host_ptr = region->pHostPointer;
      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         mtl_texture_replace_region(plane->mtl_handle, host_ptr,
                                    &info.mtl_data);
         host_ptr += info.buffer_slice_size_B;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CopyImageToImage(VkDevice device,
                    const VkCopyImageToImageInfo *pCopyImageToImageInfo)
{
   VK_FROM_HANDLE(kk_image, src, pCopyImageToImageInfo->srcImage);

   /* Determine the buffer size required to satisfy all copies */
   uint64_t buffer_size = 0;
   for (uint32_t i = 0u; i < pCopyImageToImageInfo->regionCount; i++) {
      const VkImageCopy2 *region = &pCopyImageToImageInfo->pRegions[i];

      uint8_t src_index =
         kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
      struct kk_image_plane *src_plane = &src->planes[src_index];

      buffer_size = MAX2(buffer_size, src_plane->layout.size_B);
   }

   /* Metal does not provide a direct image-to-image host copy, so we implement
    * host image-to-image copy using CopyImageToMemory and CopyMemoryToImage */
   uint8_t *temp = ralloc_size(NULL, buffer_size);
   if (!temp)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0u; i < pCopyImageToImageInfo->regionCount; ++i) {
      const VkImageCopy2 *region = &pCopyImageToImageInfo->pRegions[i];

      VkImageToMemoryCopy src_copy = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
         .pNext = NULL,
         .pHostPointer = temp,
         .memoryRowLength = 0,
         .memoryImageHeight = 0,
         .imageSubresource = region->srcSubresource,
         .imageOffset = region->srcOffset,
         .imageExtent = region->extent,
      };
      VkCopyImageToMemoryInfo src_copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
         .pNext = NULL,
         .flags = pCopyImageToImageInfo->flags,
         .srcImage = pCopyImageToImageInfo->srcImage,
         .srcImageLayout = pCopyImageToImageInfo->srcImageLayout,
         .regionCount = 1,
         .pRegions = &src_copy,
      };
      result = kk_CopyImageToMemory(device, &src_copy_info);
      if (result != VK_SUCCESS)
         break;

      VkMemoryToImageCopy dst_copy = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
         .pNext = NULL,
         .pHostPointer = temp,
         .memoryRowLength = 0,
         .memoryImageHeight = 0,
         .imageSubresource = region->dstSubresource,
         .imageOffset = region->dstOffset,
         .imageExtent = region->extent,
      };
      VkCopyMemoryToImageInfo dst_copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
         .pNext = NULL,
         .flags = pCopyImageToImageInfo->flags,
         .dstImage = pCopyImageToImageInfo->dstImage,
         .dstImageLayout = pCopyImageToImageInfo->dstImageLayout,
         .regionCount = 1,
         .pRegions = &dst_copy,
      };
      result = kk_CopyMemoryToImage(device, &dst_copy_info);
      if (result != VK_SUCCESS)
         break;
   }

   ralloc_free(temp);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_TransitionImageLayoutEXT(
   UNUSED VkDevice device, UNUSED uint32_t transitionCount,
   UNUSED const VkHostImageLayoutTransitionInfoEXT *transitions)
{
   /* We don't do anything with layouts so this should be a no-op */
   return VK_SUCCESS;
}

void
kk_image_set_label(struct kk_image *image, const char *label)
{
   for (uint8_t i = 0; i < image->plane_count; i++) {
      if (image->planes[i].mtl_handle)
         mtl_resource_set_label(image->planes[i].mtl_handle, label);
      if (image->planes[i].mtl_handle_array)
         mtl_resource_set_label(image->planes[i].mtl_handle_array, label);
   }
}
