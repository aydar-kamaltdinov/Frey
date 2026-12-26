// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Vulkan instance, physical device, logical device and graphics queue, without any
//! window: frames go back to the core as pixels for now.
//!
//! The loader is found at run time: the system one on Android, Homebrew's on macOS (where
//! MoltenVK implements Vulkan as a "portability" driver, enumerated only when asked for).
//! Vulkan 1.3 is required: dynamic rendering and synchronization2 are core there.

use ash::vk;
use std::ffi::{c_char, CStr};
use std::sync::{Mutex, MutexGuard};

/// Where the loader is on macOS when it is not on the default search path.
#[cfg(target_os = "macos")]
const MACOS_LOADER_PATHS: [&str; 2] = [
    "/opt/homebrew/lib/libvulkan.1.dylib",
    "/usr/local/lib/libvulkan.1.dylib",
];

const APPLICATION_NAME: &CStr = c"Frey";
const PORTABILITY_ENUMERATION: &CStr = c"VK_KHR_portability_enumeration";
const PORTABILITY_SUBSET: &CStr = c"VK_KHR_portability_subset";

#[derive(Debug)]
pub enum DeviceError {
    /// No Vulkan loader could be opened.
    Loader(String),
    Vulkan(vk::Result),
    /// No device with Vulkan 1.3 and a graphics queue.
    NoDevice,
}

impl From<vk::Result> for DeviceError {
    fn from(result: vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

/// The graphics queue. Vulkan has every submission, present and wait on a queue (and every
/// device-wide wait) synchronized by the host. The recording thread, presenting, shared
/// memory copies and direct reads (`Context::submit_and_wait`) run on different threads, so
/// the handle is only reachable through `lock`
pub struct Queue {
    handle: vk::Queue,
    lock: Mutex<()>,
}

/// The queue, held until this guard drops
pub struct HeldQueue<'a> {
    pub handle: vk::Queue,
    _held: MutexGuard<'a, ()>,
}

impl Queue {
    fn new(handle: vk::Queue) -> Self {
        Self {
            handle,
            lock: Mutex::new(()),
        }
    }

    /// Waits until no other thread uses the queue, then holds it
    pub fn lock(&self) -> HeldQueue<'_> {
        HeldQueue {
            handle: self.handle,
            _held: self.lock.lock().unwrap_or_else(|p| p.into_inner()),
        }
    }
}

/// Everything the renderer creates objects with.
pub struct Device {
    /// Kept loaded while the device lives.
    pub entry: ash::Entry,
    /// Surfaces of the platform's windows and a swapchain on them can be made (`present`)
    pub presentable: bool,
    /// `VK_GOOGLE_display_timing` (Android's swapchain): the panel's refresh period and when
    /// each presented frame reached the screen (`present::Presenter`, `set_displayed_listener`)
    pub display_timing: bool,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: Queue,
    pub queue_family: u32,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) dma_buf_import: bool,
    /// The device's name, for logs.
    pub name: String,
    /// Which driver this is (driver-specific costs, e.g. `transfer_copy`)
    pub driver_id: vk::DriverId,
    /// What a saved pipeline cache must match (`pipeline_cache`): the driver's cache UUID
    /// and version, the vendor and device
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    /// Nanoseconds per timestamp tick, when the queue writes timestamps.
    pub timestamp_period: Option<f32>,
    /// Low timestamp bits written by this graphics queue (zero means unsupported).
    pub timestamp_valid_bits: u32,
    /// Occlusion queries count samples exactly (else they may answer only 0 or not 0)
    pub precise_occlusion: bool,
    /// Depth clamping instead of clipping (draws with Xenos clipping disabled)
    pub depth_clamp: bool,
    /// Vertex clip distances for draws that clip depth before polygon offset.
    pub clip_distance: bool,
    /// The cache binding also exposes the upload buffer to dynamically uniform reads.
    pub(crate) indexed_vertex_buffers: bool,
    /// The largest anisotropy of a sampler (the device's limit), 0 without the feature
    pub max_anisotropy: f32,
    /// The largest absolute LOD bias of a sampler (the device's limit)
    pub max_lod_bias: f32,
    /// Move the sampler LOD bias into the sampling operation when unavailable natively.
    pub(crate) sampler_lod_bias_in_shader: Option<f32>,
    /// Hardware tessellation enabled for comparisons (`FREY_HW_TESSELLATION=1`).
    pub tessellation: bool,
    /// Graphics pipeline libraries with fast linking are on (`pipeline_library`)
    pub pipeline_library: bool,
    /// `VK_EXT_transform_feedback` (`transformFeedback`): vertex positions captured for the
    /// screen extents `EVENT_WRITE_EXT` reports (`extents`). Opt-in via FREY_EXTENTS_CAPTURE=1:
    /// on Turnip (Odin 3, 2026-11-24) it doubled device time a frame (16 -> 34 ms) and the wait
    /// at the interrupt took the CPU/GPU overlap (30 -> 20 fps); off, the whole surface is reported
    pub transform_feedback: bool,
    /// Active `VK_EXT_extended_dynamic_state3` capabilities (blend/mask, alpha-to-coverage,
    /// depth clamp). Collapses pipeline variants and duplicate shader parts on Turnip.
    pub(crate) eds3: crate::dynamic_state::Eds3Caps,
    /// `vkMapMemory2` (core 1.4 or `VK_KHR_map_memory2`) when `VK_EXT_map_memory_placed` is
    /// enabled (`shared_memory`). Opt-out via `FREY_NO_PLACED_MEMORY=1`.
    pub map_memory2: Option<vk::PFN_vkMapMemory2KHR>,
    /// Minimum alignment required for `VK_EXT_map_memory_placed` addresses and sizes
    /// (`VkPhysicalDeviceMapMemoryPlacedPropertiesEXT::minPlacedMemoryMapAlignment`).
    pub min_placed_memory_map_alignment: u64,
    /// Upload buffer sub-allocation alignment satisfying UBO, SSBO, and buffer-to-image copy
    /// offset alignment limits of this device.
    pub upload_alignment: u64,
    /// Quad group operations work in fragment shaders (pixel programs' quad shuffles run
    /// as them).
    pub quad_operations: bool,
    /// `VK_KHR_pipeline_executable_properties`: the driver's statistics of each compiled
    /// shader part (instruction counts, registers), for the report (`pipeline_library`)
    pub executable_statistics: Option<ash::khr::pipeline_executable_properties::Device>,
    /// `VK_KHR_push_descriptor`: a draw's textures written into the command buffer at the
    /// draw, no descriptor set made, looked up or kept (`recorder`)
    pub push_descriptor: Option<ash::khr::push_descriptor::Device>,
    /// `VK_EXT_transform_feedback` commands when `transform_feedback` (`extents`)
    pub transform_feedback_commands: Option<ash::ext::transform_feedback::Device>,
    /// Available when the device supports conditional rendering in primary command buffers.
    pub(crate) conditional_rendering: Option<ash::ext::conditional_rendering::Device>,
    /// Sample counts supported for both color and depth attachments (1x/2x/4x MSAA).
    pub supported_samples: vk::SampleCountFlags,
    /// `VK_EXT_shader_stencil_export` enabled: a fragment shader writes the stencil value
    /// (`edram_transfer` loads a stencil plane in one draw instead of one a bit)
    pub stencil_export: bool,
    /// `VK_KHR_load_store_op_none` or `VK_EXT_load_store_op_none` enabled (`LOAD_OP_NONE`).
    pub load_op_none: bool,
    /// Measuring (env FREY_PIPELINE_DEVICES=n): more logical devices on the same GPU, made
    /// with the device's own create info, where the pipeline threads compile
    /// (`helper_compile`). Qualcomm's driver compiles one pipeline at a time per process or per
    /// device (two processes compiled side by side at full speed, six threads in one at 2.4x
    /// the time per pipeline); these tell which
    pub helper_devices: Vec<ash::Device>,
}

fn load_entry() -> Result<ash::Entry, DeviceError> {
    // A driver the user chose in the app (`driver`): through the system loader, else directly
    #[cfg(target_os = "android")]
    if let Some(path) = crate::driver::chosen() {
        return crate::driver::load(&path).map_err(DeviceError::Loader);
    }
    // SAFETY: loading the Vulkan loader runs its initializers, which is what it is for
    match unsafe { ash::Entry::load() } {
        Ok(entry) => Ok(entry),
        #[cfg(target_os = "macos")]
        Err(error) => MACOS_LOADER_PATHS
            .iter()
            // SAFETY: as above
            .find_map(|path| unsafe { ash::Entry::load_from(path) }.ok())
            .ok_or_else(|| DeviceError::Loader(error.to_string())),
        #[cfg(not(target_os = "macos"))]
        Err(error) => Err(DeviceError::Loader(error.to_string())),
    }
}

/// Whether `name` is among `available` extensions.
pub(crate) fn has_extension(available: &[vk::ExtensionProperties], name: &CStr) -> bool {
    available
        .iter()
        .any(|extension| extension.extension_name_as_c_str() == Ok(name))
}

// The original four storage descriptors stay in place for the interpreter
// and memory exports. A second element of the cache binding aliases the upload.
fn can_index_vertex_buffers(
    features: &vk::PhysicalDeviceFeatures,
    limits: &vk::PhysicalDeviceLimits,
) -> bool {
    const STORAGE: u32 = 5;
    features.shader_storage_buffer_array_dynamic_indexing != 0
        && limits.max_per_stage_descriptor_storage_buffers >= STORAGE
        && limits.max_descriptor_set_storage_buffers >= STORAGE
        && limits.max_per_stage_resources >= STORAGE + 2 + crate::shader::PIXEL_TEXTURES
}

impl Device {
    pub fn new() -> Result<Self, DeviceError> {
        let entry = load_entry()?;
        // SAFETY: plain queries and object creation with valid create infos throughout
        unsafe {
            let instance_extensions = entry.enumerate_instance_extension_properties(None)?;
            let portability = has_extension(&instance_extensions, PORTABILITY_ENUMERATION);
            let mut extension_names: Vec<*const c_char> = Vec::new();
            let mut flags = vk::InstanceCreateFlags::empty();
            if portability {
                extension_names.push(PORTABILITY_ENUMERATION.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
            // Android windows as surfaces: frames presented without a copy through the CPU
            let surfaces = cfg!(target_os = "android")
                && has_extension(&instance_extensions, ash::khr::surface::NAME)
                && has_extension(&instance_extensions, ash::khr::android_surface::NAME);
            if surfaces {
                extension_names.push(ash::khr::surface::NAME.as_ptr());
                extension_names.push(ash::khr::android_surface::NAME.as_ptr());
            }
            // Request Vulkan 1.4 so Turnip exposes core `vkMapMemory2` for placed memory maps;
            // Vulkan 1.3 devices (e.g. Qualcomm) still pass the >= 1.3 check below.
            let application = vk::ApplicationInfo::default()
                .application_name(APPLICATION_NAME)
                .api_version(vk::make_api_version(0, 1, 4, 0));
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&application)
                    .enabled_extension_names(&extension_names)
                    .flags(flags),
                None,
            )?;
            let chosen = instance
                .enumerate_physical_devices()?
                .into_iter()
                .filter(|&physical| {
                    instance
                        .get_physical_device_properties(physical)
                        .api_version
                        >= vk::API_VERSION_1_3
                })
                .find_map(|physical| {
                    let family = instance
                        .get_physical_device_queue_family_properties(physical)
                        .iter()
                        .position(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))?;
                    Some((physical, family as u32))
                });
            let Some((physical, queue_family)) = chosen else {
                instance.destroy_instance(None);
                return Err(DeviceError::NoDevice);
            };
            let properties = instance.get_physical_device_properties(physical);
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            instance.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup),
            );
            eprintln!(
                "subgroups: size {}, stages {:?}, operations {:?}, quad operations in all stages {}",
                subgroup.subgroup_size,
                subgroup.supported_stages,
                subgroup.supported_operations,
                subgroup.quad_operations_in_all_stages
            );
            let quad_operations = subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::FRAGMENT)
                && subgroup
                    .supported_operations
                    .contains(vk::SubgroupFeatureFlags::QUAD | vk::SubgroupFeatureFlags::BASIC);
            let name = properties
                .device_name_as_c_str()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
            instance.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut driver_props),
            );
            eprintln!("driver id: {:?}", driver_props.driver_id);
            let device_extensions = instance.enumerate_device_extension_properties(physical)?;
            // Capabilities worth knowing for later work, logged once
            eprintln!(
                "device extensions: external_memory_host={} external_memory_fd={} map_memory_placed={} extended_dynamic_state3={} graphics_pipeline_library={} robustness2={} push_descriptor={} custom_border_color={}",
                has_extension(&device_extensions, ash::ext::external_memory_host::NAME),
                has_extension(&device_extensions, ash::khr::external_memory_fd::NAME),
                has_extension(&device_extensions, ash::ext::map_memory_placed::NAME),
                has_extension(&device_extensions, ash::ext::extended_dynamic_state3::NAME),
                has_extension(&device_extensions, ash::ext::graphics_pipeline_library::NAME),
                has_extension(&device_extensions, ash::ext::robustness2::NAME),
                has_extension(&device_extensions, ash::khr::push_descriptor::NAME),
                has_extension(&device_extensions, ash::ext::custom_border_color::NAME),
            );
            let has_load_store_op_none_khr =
                has_extension(&device_extensions, c"VK_KHR_load_store_op_none");
            let has_load_store_op_none_ext =
                has_extension(&device_extensions, c"VK_EXT_load_store_op_none");
            eprintln!(
                "device extensions (tile/msaa): load_store_op_none_khr={} load_store_op_none_ext={} feedback_loop={} local_read={} unused_attachments={} host_image_copy={} descriptor_buffer={} msaa_to_single={} custom_resolve={} qcom_shader_resolve={} qcom_tile_memory_heap={} qcom_tile_shading={} qcom_render_pass_transform={} present_wait={}",
                has_load_store_op_none_khr,
                has_load_store_op_none_ext,
                has_extension(&device_extensions, c"VK_EXT_attachment_feedback_loop_layout"),
                has_extension(&device_extensions, c"VK_KHR_dynamic_rendering_local_read"),
                has_extension(&device_extensions, c"VK_EXT_dynamic_rendering_unused_attachments"),
                has_extension(&device_extensions, c"VK_EXT_host_image_copy"),
                has_extension(&device_extensions, c"VK_EXT_descriptor_buffer"),
                has_extension(&device_extensions, c"VK_EXT_multisampled_render_to_single_sampled"),
                has_extension(&device_extensions, c"VK_EXT_custom_resolve"),
                has_extension(&device_extensions, c"VK_QCOM_render_pass_shader_resolve"),
                has_extension(&device_extensions, c"VK_QCOM_tile_memory_heap"),
                has_extension(&device_extensions, c"VK_QCOM_tile_shading"),
                has_extension(&device_extensions, c"VK_QCOM_render_pass_transform"),
                has_extension(&device_extensions, c"VK_KHR_present_wait"),
            );
            let mut device_extension_names: Vec<*const c_char> = Vec::new();
            // Portability devices opt into these otherwise-core features explicitly.
            let portability_subset = has_extension(&device_extensions, PORTABILITY_SUBSET);
            let mut portability_features =
                vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
            if portability_subset {
                device_extension_names.push(PORTABILITY_SUBSET.as_ptr());
                let mut queried = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
                let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut queried);
                instance.get_physical_device_features2(physical, &mut features);
                let swizzle = queried.image_view_format_swizzle == vk::TRUE;
                let lod_bias = queried.sampler_mip_lod_bias == vk::TRUE;
                portability_features = portability_features
                    .image_view_format_swizzle(swizzle)
                    .sampler_mip_lod_bias(lod_bias);
                eprintln!(
                    "Vulkan portability features: image view swizzle={swizzle}, sampler LOD bias={lod_bias}"
                );
            }
            let sampler_lod_bias_in_shader = (portability_subset
                && portability_features.sampler_mip_lod_bias == vk::FALSE)
                .then_some(properties.limits.max_sampler_lod_bias);
            // Graphics pipeline libraries with fast linking (Turnip; Qualcomm's driver has none):
            // each shader compiles on its own when it comes and draws link pairs in a moment
            // (`pipeline_library`). Off with FREY_NO_PIPELINE_LIBRARY=1
            let pipeline_library = std::env::var_os("FREY_NO_PIPELINE_LIBRARY").is_none()
                && has_extension(
                    &device_extensions,
                    ash::ext::graphics_pipeline_library::NAME,
                )
                && has_extension(&device_extensions, ash::khr::pipeline_library::NAME)
                && {
                    let mut library =
                        vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
                    let mut features2 =
                        vk::PhysicalDeviceFeatures2::default().push_next(&mut library);
                    instance.get_physical_device_features2(physical, &mut features2);
                    let mut library_properties =
                        vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
                    let mut properties2 =
                        vk::PhysicalDeviceProperties2::default().push_next(&mut library_properties);
                    instance.get_physical_device_properties2(physical, &mut properties2);
                    library.graphics_pipeline_library == vk::TRUE
                        && library_properties.graphics_pipeline_library_fast_linking == vk::TRUE
                };
            if pipeline_library {
                device_extension_names.push(ash::khr::pipeline_library::NAME.as_ptr());
                device_extension_names.push(ash::ext::graphics_pipeline_library::NAME.as_ptr());
            }
            eprintln!(
                "graphics pipeline libraries: {}",
                if pipeline_library {
                    "on (fast linking)"
                } else {
                    "off"
                }
            );
            let supported = instance.get_physical_device_features(physical);
            // VK_EXT_extended_dynamic_state3 (Turnip): dynamic blend/write-mask, alpha-to-coverage,
            // and depth clamp. Opt-out via FREY_NO_DYNAMIC_EDS3=1 (all) or FREY_NO_DYNAMIC_BLEND=1
            // (blend/mask only), or FREY_STATIC_RASTER=1.
            let mut eds3_caps = if std::env::var_os("FREY_NO_DYNAMIC_EDS3").is_none()
                && crate::dynamic_state::enabled()
                && has_extension(&device_extensions, ash::ext::extended_dynamic_state3::NAME)
            {
                let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
                let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut eds3);
                instance.get_physical_device_features2(physical, &mut features2);
                let blend_enable = eds3.extended_dynamic_state3_color_blend_enable == vk::TRUE;
                let blend_equation = eds3.extended_dynamic_state3_color_blend_equation == vk::TRUE;
                let write_mask = eds3.extended_dynamic_state3_color_write_mask == vk::TRUE;
                if std::env::var("FREY_PIPELINE_TRACE").is_ok_and(|value| value == "1") {
                    eprintln!(
                        "pipeline trace EDS3 features blend_enable={blend_enable} blend_equation={blend_equation} color_write_mask={write_mask}",
                    );
                }
                let blend = std::env::var_os("FREY_NO_DYNAMIC_BLEND").is_none()
                    && blend_enable
                    && blend_equation
                    && write_mask;
                let alpha_to_coverage =
                    eds3.extended_dynamic_state3_alpha_to_coverage_enable == vk::TRUE;
                let depth_clamp = supported.depth_clamp != 0
                    && eds3.extended_dynamic_state3_depth_clamp_enable == vk::TRUE;
                crate::dynamic_state::Eds3Caps {
                    blend,
                    alpha_to_coverage,
                    depth_clamp,
                    unused_attachments: false,
                }
            } else {
                crate::dynamic_state::Eds3Caps::default()
            };
            if eds3_caps.any() {
                device_extension_names.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
            }
            // VK_EXT_dynamic_rendering_unused_attachments (Turnip): a pass keeps going for draws
            // writing some of its targets (`Eds3Caps::unused_attachments`). Opt-out via
            // FREY_NO_UNUSED_ATTACHMENTS=1
            eds3_caps.unused_attachments = std::env::var_os("FREY_NO_UNUSED_ATTACHMENTS").is_none()
                && has_extension(
                    &device_extensions,
                    ash::ext::dynamic_rendering_unused_attachments::NAME,
                )
                && {
                    let mut unused =
                        vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
                    let mut features2 =
                        vk::PhysicalDeviceFeatures2::default().push_next(&mut unused);
                    instance.get_physical_device_features2(physical, &mut features2);
                    unused.dynamic_rendering_unused_attachments == vk::TRUE
                };
            if eds3_caps.unused_attachments {
                device_extension_names
                    .push(ash::ext::dynamic_rendering_unused_attachments::NAME.as_ptr());
            }
            // Keep the entire experimental path opt-in, including device features.
            let conditional_rendering = std::env::var("FREY_VIZ_QUERY").is_ok_and(|v| v == "1")
                && has_extension(&device_extensions, ash::ext::conditional_rendering::NAME)
                && {
                    let mut conditional =
                        vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
                    let mut features2 =
                        vk::PhysicalDeviceFeatures2::default().push_next(&mut conditional);
                    instance.get_physical_device_features2(physical, &mut features2);
                    conditional.conditional_rendering == vk::TRUE
                };
            if conditional_rendering {
                device_extension_names.push(ash::ext::conditional_rendering::NAME.as_ptr());
            }
            let transform_feedback = std::env::var("FREY_EXTENTS_CAPTURE").is_ok_and(|v| v == "1")
                && has_extension(&device_extensions, ash::ext::transform_feedback::NAME)
                && {
                    let mut xfb = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
                    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut xfb);
                    instance.get_physical_device_features2(physical, &mut features2);
                    let mut xfb_props = vk::PhysicalDeviceTransformFeedbackPropertiesEXT::default();
                    let mut props2 =
                        vk::PhysicalDeviceProperties2::default().push_next(&mut xfb_props);
                    instance.get_physical_device_properties2(physical, &mut props2);
                    xfb.transform_feedback == vk::TRUE
                        && xfb_props.max_transform_feedback_buffers >= 1
                        && xfb_props.max_transform_feedback_buffer_data_stride
                            >= crate::shader::POSITION_CAPTURE_STRIDE
                        && xfb_props.max_transform_feedback_buffer_size
                            >= crate::extents::POSITION_BYTES
                };
            if transform_feedback {
                device_extension_names.push(ash::ext::transform_feedback::NAME.as_ptr());
            }
            eprintln!(
                "transform feedback: {}",
                if transform_feedback { "on" } else { "off" }
            );
            eprintln!(
                "unused attachments: {}",
                if eds3_caps.unused_attachments {
                    "on"
                } else {
                    "off"
                }
            );
            eprintln!(
                "extended dynamic state 3: blend={} alpha_to_coverage={} depth_clamp={}",
                eds3_caps.blend, eds3_caps.alpha_to_coverage, eds3_caps.depth_clamp
            );
            // VK_EXT_robustness2 (Turnip): out-of-bounds buffer/image reads return zero (matching
            // Xenos hardware). Opt-out via FREY_NO_ROBUSTNESS2=1.
            let (robust_buffer2, robust_image2) = if std::env::var_os("FREY_NO_ROBUSTNESS2")
                .is_none()
                && has_extension(&device_extensions, ash::ext::robustness2::NAME)
            {
                let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
                let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut rob2);
                instance.get_physical_device_features2(physical, &mut features2);
                (
                    rob2.robust_buffer_access2 == vk::TRUE,
                    rob2.robust_image_access2 == vk::TRUE,
                )
            } else {
                (false, false)
            };
            if robust_buffer2 || robust_image2 {
                device_extension_names.push(ash::ext::robustness2::NAME.as_ptr());
            }
            eprintln!(
                "robustness2: buffer={} image={}",
                robust_buffer2, robust_image2
            );
            // VK_EXT_map_memory_placed (Turnip): placed host-cached Vulkan memory (`shared_memory`).
            // Opt-out via FREY_NO_PLACED_MEMORY=1.
            let placed_maps = if std::env::var_os("FREY_NO_PLACED_MEMORY").is_none()
                && has_extension(&device_extensions, ash::ext::map_memory_placed::NAME)
            {
                let map2_extension = has_extension(&device_extensions, ash::khr::map_memory2::NAME);
                let api_1_4 = properties.api_version >= vk::make_api_version(0, 1, 4, 0);
                if map2_extension || api_1_4 {
                    let mut placed = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
                    let mut features2 =
                        vk::PhysicalDeviceFeatures2::default().push_next(&mut placed);
                    instance.get_physical_device_features2(physical, &mut features2);
                    (placed.memory_map_placed == vk::TRUE).then_some(map2_extension)
                } else {
                    None
                }
            } else {
                None
            };
            let min_placed_memory_map_alignment = if let Some(map2_extension) = placed_maps {
                device_extension_names.push(ash::ext::map_memory_placed::NAME.as_ptr());
                if map2_extension {
                    device_extension_names.push(ash::khr::map_memory2::NAME.as_ptr());
                }
                let mut placed_props = vk::PhysicalDeviceMapMemoryPlacedPropertiesEXT::default();
                let mut props2 =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut placed_props);
                instance.get_physical_device_properties2(physical, &mut props2);
                placed_props.min_placed_memory_map_alignment.max(4096)
            } else {
                4096
            };
            let upload_alignment = properties
                .limits
                .min_uniform_buffer_offset_alignment
                .max(properties.limits.min_storage_buffer_offset_alignment)
                .max(properties.limits.optimal_buffer_copy_offset_alignment)
                .max(16);
            eprintln!(
                "placed memory maps: {} (align={}); upload alignment: {}",
                if placed_maps.is_some() { "on" } else { "off" },
                min_placed_memory_map_alignment,
                upload_alignment,
            );
            // VK_KHR_pipeline_executable_properties: what the driver's compiler made of each
            // shader (measuring shader cost on the device itself). Opt-in via
            // FREY_EXECUTABLE_STATISTICS=1 so CAPTURE_STATISTICS_KHR does not add compile
            // overhead or inhibit driver fast paths during normal play.
            let executable_statistics = std::env::var("FREY_EXECUTABLE_STATISTICS")
                .is_ok_and(|v| v == "1")
                && has_extension(
                    &device_extensions,
                    ash::khr::pipeline_executable_properties::NAME,
                )
                && {
                    let mut executable =
                        vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
                    let mut features2 =
                        vk::PhysicalDeviceFeatures2::default().push_next(&mut executable);
                    instance.get_physical_device_features2(physical, &mut features2);
                    executable.pipeline_executable_info == vk::TRUE
                };
            if executable_statistics {
                device_extension_names
                    .push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
            }
            eprintln!(
                "pipeline executable statistics: {}",
                if executable_statistics { "on" } else { "off" }
            );
            // VK_KHR_push_descriptor: opt-in via FREY_PUSH_DESCRIPTORS=1. Pushing all 16
            // texture slots on every texture change slowed Turnip's recording thread by ~2x
            // on heavy Fable II frames compared to binding cached descriptor sets.
            let push_descriptor = std::env::var("FREY_PUSH_DESCRIPTORS").is_ok_and(|v| v == "1")
                && has_extension(&device_extensions, ash::khr::push_descriptor::NAME)
                && {
                    let mut push = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
                    let mut properties2 =
                        vk::PhysicalDeviceProperties2::default().push_next(&mut push);
                    instance.get_physical_device_properties2(physical, &mut properties2);
                    push.max_push_descriptors >= crate::renderer::TEXTURE_SLOTS
                };
            if push_descriptor {
                device_extension_names.push(ash::khr::push_descriptor::NAME.as_ptr());
            }
            eprintln!(
                "push descriptors: {}",
                if push_descriptor { "on" } else { "off" }
            );
            // VK_KHR_load_store_op_none / VK_EXT_load_store_op_none: allows `LOAD_OP_NONE` on
            // unused depth/stencil attachments so tiled GPUs skip DDR->GMEM loads completely.
            let load_op_none = std::env::var_os("FREY_NO_LOAD_OP_NONE").is_none()
                && (has_load_store_op_none_khr || has_load_store_op_none_ext);
            if load_op_none {
                if has_load_store_op_none_khr {
                    device_extension_names.push(c"VK_KHR_load_store_op_none".as_ptr());
                } else {
                    device_extension_names.push(c"VK_EXT_load_store_op_none".as_ptr());
                }
            }
            eprintln!("load_op_none: {}", if load_op_none { "on" } else { "off" });
            // Debugging (env FREY_NO_STENCIL_EXPORT=1): the stencil plane loaded a bit a draw
            let stencil_export = std::env::var_os("FREY_NO_STENCIL_EXPORT").is_none()
                && has_extension(&device_extensions, c"VK_EXT_shader_stencil_export");
            if stencil_export {
                device_extension_names.push(c"VK_EXT_shader_stencil_export".as_ptr());
            }
            eprintln!(
                "stencil_export: {}",
                if stencil_export { "on" } else { "off" }
            );
            let presentable =
                surfaces && has_extension(&device_extensions, ash::khr::swapchain::NAME);
            if presentable {
                device_extension_names.push(ash::khr::swapchain::NAME.as_ptr());
            }
            // Default on when the platform has it; FREY_NO_DISPLAY_TIMING=1 turns it off
            let display_timing = presentable
                && std::env::var_os("FREY_NO_DISPLAY_TIMING").is_none()
                && has_extension(&device_extensions, ash::google::display_timing::NAME);
            if display_timing {
                device_extension_names.push(ash::google::display_timing::NAME.as_ptr());
            }
            eprintln!(
                "display timing: {}",
                if display_timing {
                    "on"
                } else if presentable {
                    "off"
                } else {
                    "off (no presenting)"
                }
            );
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities)];
            let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true);
            // Quad patches use explicit grid indices. Vulkan's hardware subdivision and
            // primitive order are implementation-dependent even with equal tessellation levels.
            let hardware_tessellation_requested =
                std::env::var("FREY_HW_TESSELLATION").as_deref() == Ok("1");
            let tessellation =
                hardware_tessellation_requested && supported.tessellation_shader != 0;
            eprintln!(
                "hardware tessellation: {}",
                if tessellation {
                    "on"
                } else if supported.tessellation_shader == 0 {
                    "off (not supported)"
                } else {
                    "off (using grid indices)"
                }
            );
            // Pixel shader stores: probes (debugging) write their logs with them
            let indexed_vertex_buffers = can_index_vertex_buffers(&supported, &properties.limits);
            let features = vk::PhysicalDeviceFeatures::default()
                .shader_storage_buffer_array_dynamic_indexing(indexed_vertex_buffers)
                .tessellation_shader(tessellation)
                .fragment_stores_and_atomics(supported.fragment_stores_and_atomics != 0)
                .vertex_pipeline_stores_and_atomics(
                    supported.vertex_pipeline_stores_and_atomics != 0,
                )
                // Render targets of one draw blend each their own way (Xenos RB_BLENDCONTROL
                // per target)
                .independent_blend(supported.independent_blend != 0)
                // Sample counts of ZPASS_DONE queries (HDR exposure measures brightness so)
                .occlusion_query_precise(supported.occlusion_query_precise != 0)
                .large_points(supported.large_points != 0)
                .depth_clamp(supported.depth_clamp != 0)
                // Clip the original vertex depth on draws with polygon offset.
                .shader_clip_distance(supported.shader_clip_distance != 0)
                // Anisotropic filtering where the title's samplers ask for it (SQ_TEX_3)
                .sampler_anisotropy(supported.sampler_anisotropy != 0)
                // Native BC1-BC5 compressed textures (`texture_native`)
                .texture_compression_bc(supported.texture_compression_bc != 0);
            let depth_clamp = supported.depth_clamp != 0;
            let clip_distance = supported.shader_clip_distance != 0;
            let max_anisotropy = match supported.sampler_anisotropy != 0 {
                true => properties.limits.max_sampler_anisotropy,
                false => 0.0,
            };
            let precise_occlusion = supported.occlusion_query_precise != 0;
            let mut library_features =
                vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
                    .graphics_pipeline_library(true);
            let mut eds3_features = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
                .extended_dynamic_state3_color_blend_enable(eds3_caps.blend)
                .extended_dynamic_state3_color_blend_equation(eds3_caps.blend)
                .extended_dynamic_state3_color_write_mask(eds3_caps.blend)
                .extended_dynamic_state3_alpha_to_coverage_enable(eds3_caps.alpha_to_coverage)
                .extended_dynamic_state3_depth_clamp_enable(eds3_caps.depth_clamp);
            let mut robustness2_features = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
                .robust_buffer_access2(robust_buffer2)
                .robust_image_access2(robust_image2);
            let mut placed_features =
                vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default().memory_map_placed(true);
            let mut executable_features =
                vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                    .pipeline_executable_info(true);
            // Keep the optional import extensions last so failure can retry the
            // original request with exactly the same features and queue selection.
            let standard_extensions = device_extension_names.len();
            let imports = crate::dma_buf::extensions(&instance, physical, &device_extensions);
            device_extension_names.extend(imports.iter().map(|name| name.as_ptr()));
            let mut device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&device_extension_names)
                .enabled_features(&features)
                .push_next(&mut vulkan13);
            if portability_subset {
                device_info = device_info.push_next(&mut portability_features);
            }
            if pipeline_library {
                device_info = device_info.push_next(&mut library_features);
            }
            if eds3_caps.any() {
                device_info = device_info.push_next(&mut eds3_features);
            }
            if robust_buffer2 || robust_image2 {
                device_info = device_info.push_next(&mut robustness2_features);
            }
            if placed_maps.is_some() {
                device_info = device_info.push_next(&mut placed_features);
            }
            if executable_statistics {
                device_info = device_info.push_next(&mut executable_features);
            }
            let mut unused_attachment_features =
                vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
                    .dynamic_rendering_unused_attachments(true);
            if eds3_caps.unused_attachments {
                device_info = device_info.push_next(&mut unused_attachment_features);
            }
            let mut conditional_features =
                vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default()
                    .conditional_rendering(true);
            if conditional_rendering {
                device_info = device_info.push_next(&mut conditional_features);
            }
            let mut transform_feedback_features =
                vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default().transform_feedback(true);
            if transform_feedback {
                device_info = device_info.push_next(&mut transform_feedback_features);
            }
            let created = instance.create_device(physical, &device_info, None);
            let (device, dma_buf_import) = match created {
                Ok(device) => (device, !imports.is_empty()),
                Err(error) if !imports.is_empty() => {
                    eprintln!("Vulkan device with DMA-BUF: {error:?}, retrying without import");
                    device_info = device_info
                        .enabled_extension_names(&device_extension_names[..standard_extensions]);
                    (instance.create_device(physical, &device_info, None)?, false)
                }
                Err(error) => return Err(error.into()),
            };
            let helper_count = std::env::var("FREY_PIPELINE_DEVICES")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(0)
                .min(8);
            let mut helper_devices = Vec::with_capacity(helper_count);
            for _ in 0..helper_count {
                match instance.create_device(physical, &device_info, None) {
                    Ok(helper) => helper_devices.push(helper),
                    Err(error) => {
                        eprintln!("pipeline helper device: {error:?}");
                        break;
                    }
                }
            }
            if helper_count > 0 {
                eprintln!("pipeline helper devices: {}", helper_devices.len());
            }
            let map_memory2 = placed_maps.and_then(|map2_extension| {
                let name: &CStr = if map2_extension {
                    c"vkMapMemory2KHR"
                } else {
                    c"vkMapMemory2"
                };
                let function =
                    (instance.fp_v1_0().get_device_proc_addr)(device.handle(), name.as_ptr())?;
                Some(std::mem::transmute::<
                    unsafe extern "system" fn(),
                    vk::PFN_vkMapMemory2KHR,
                >(function))
            });
            let executable_statistics = executable_statistics
                .then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device));
            let push_descriptor =
                push_descriptor.then(|| ash::khr::push_descriptor::Device::new(&instance, &device));
            let conditional_rendering = conditional_rendering
                .then(|| ash::ext::conditional_rendering::Device::new(&instance, &device));
            let transform_feedback_commands = transform_feedback
                .then(|| ash::ext::transform_feedback::Device::new(&instance, &device));
            let queue = device.get_device_queue(queue_family, 0);
            let timestamp_valid_bits = instance
                .get_physical_device_queue_family_properties(physical)[queue_family as usize]
                .timestamp_valid_bits;
            let timestamp_period =
                (timestamp_valid_bits > 0).then_some(properties.limits.timestamp_period);
            let memory_properties = instance.get_physical_device_memory_properties(physical);
            let supported_samples = if std::env::var("FREY_MSAA").is_ok_and(|v| v == "1") {
                properties.limits.framebuffer_color_sample_counts
                    & properties.limits.framebuffer_depth_sample_counts
            } else {
                vk::SampleCountFlags::TYPE_1
            };
            eprintln!("hardware MSAA samples: {:?}", supported_samples);
            Ok(Self {
                entry,
                presentable,
                display_timing,
                instance,
                physical,
                device,
                queue: Queue::new(queue),
                dma_buf_import,
                queue_family,
                memory_properties,
                name,
                driver_id: driver_props.driver_id,
                pipeline_cache_uuid: properties.pipeline_cache_uuid,
                driver_version: properties.driver_version,
                vendor_id: properties.vendor_id,
                device_id: properties.device_id,
                timestamp_period,
                timestamp_valid_bits,
                precise_occlusion,
                depth_clamp,
                clip_distance,
                indexed_vertex_buffers,
                max_anisotropy,
                max_lod_bias: properties.limits.max_sampler_lod_bias,
                sampler_lod_bias_in_shader,
                tessellation,
                quad_operations,
                pipeline_library,
                transform_feedback,
                conditional_rendering,
                transform_feedback_commands,
                eds3: eds3_caps,
                map_memory2,
                min_placed_memory_map_alignment,
                upload_alignment,
                executable_statistics,
                push_descriptor,
                supported_samples,
                stencil_export,
                load_op_none,
                helper_devices,
            })
        }
    }

    /// Maps a Xenos `RB_SURFACE_INFO` MSAA mode (`0` = 1x, `1` = 2x, `2` = 4x) to the
    /// highest supported hardware sample count (`1`, `2`, or `4`).
    pub fn sample_count(&self, msaa_mode: u32) -> u32 {
        let requested = match msaa_mode & 3 {
            1 => 2,
            2 => 4,
            _ => 1,
        };
        for candidate in [4u32, 2, 1] {
            if candidate <= requested
                && self
                    .supported_samples
                    .contains(vk::SampleCountFlags::from_raw(candidate))
            {
                return candidate;
            }
        }
        1
    }

    /// A memory type allowed by `type_bits` with all of `flags`.
    pub fn memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        let properties = &self.memory_properties;
        (0..properties.memory_type_count).find(|&index| {
            type_bits & (1 << index) != 0
                && properties.memory_types[index as usize]
                    .property_flags
                    .contains(flags)
        })
    }
}

impl Device {
    /// What shader translations for this device may use
    pub(crate) fn shader_options(&self) -> crate::shader::DeviceOptions {
        crate::shader::DeviceOptions {
            sampler_lod_bias_limit: self.sampler_lod_bias_in_shader,
            indexed_vertex_buffers: self.indexed_vertex_buffers,
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the renderer destroys its objects before the device (field order)
        unsafe {
            let _held = self.queue.lock();
            let _ = self.device.device_wait_idle();
            for helper in &self.helper_devices {
                let _ = helper.device_wait_idle();
                helper.destroy_device(None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_vertex_sources_need_an_extra_storage_descriptor() {
        let features = vk::PhysicalDeviceFeatures::default()
            .shader_storage_buffer_array_dynamic_indexing(true);
        let mut limits = vk::PhysicalDeviceLimits {
            max_per_stage_descriptor_storage_buffers: 5,
            max_descriptor_set_storage_buffers: 5,
            max_per_stage_resources: 128,
            ..Default::default()
        };
        assert!(can_index_vertex_buffers(&features, &limits));
        assert!(!can_index_vertex_buffers(&Default::default(), &limits));
        limits.max_per_stage_descriptor_storage_buffers = 4;
        assert!(!can_index_vertex_buffers(&features, &limits));
        limits.max_per_stage_descriptor_storage_buffers = 5;
        limits.max_descriptor_set_storage_buffers = 4;
        assert!(!can_index_vertex_buffers(&features, &limits));
    }

    /// A capability probe only; support here does not enable a compressed upload path.
    #[test]
    #[ignore = "requires a Vulkan driver; reports native BC sampling support"]
    fn native_bc_texture_capabilities() {
        let device = Device::new().expect("a Vulkan driver is required for this probe");
        // SAFETY: queries use the live physical device selected by Device::new.
        let features = unsafe {
            device
                .instance
                .get_physical_device_features(device.physical)
        };
        eprintln!(
            "native textures device={} textureCompressionBC={}",
            device.name,
            features.texture_compression_bc != 0
        );
        for format in [
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::Format::BC2_UNORM_BLOCK,
            vk::Format::BC3_UNORM_BLOCK,
            vk::Format::BC4_UNORM_BLOCK,
            vk::Format::BC5_UNORM_BLOCK,
            vk::Format::BC7_UNORM_BLOCK,
        ] {
            // SAFETY: plain physical-device capability queries, no image is created.
            let (properties, image) = unsafe {
                (
                    device
                        .instance
                        .get_physical_device_format_properties(device.physical, format),
                    device.instance.get_physical_device_image_format_properties(
                        device.physical,
                        format,
                        vk::ImageType::TYPE_2D,
                        vk::ImageTiling::OPTIMAL,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                        vk::ImageCreateFlags::empty(),
                    ),
                )
            };
            eprintln!(
                "native textures format={format:?} sampled={} linear_filter={} image_supported={}",
                properties
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
                properties
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
                image.is_ok()
            );
        }
    }

    /// Needs a Vulkan 1.3 driver; machines without one skip it.
    #[test]
    fn a_device_comes_up() {
        match Device::new() {
            Ok(device) => eprintln!("vulkan device: {}", device.name),
            Err(error) => eprintln!("no vulkan here: {error:?}"),
        }
    }
}
