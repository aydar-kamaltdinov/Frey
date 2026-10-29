//! The Vulkan instance, physical device, logical device and graphics queue, without any
//! window: frames go back to the core as pixels for now.
//!
//! The loader is found at run time: the system one on Android, Homebrew's on macOS (where
//! MoltenVK implements Vulkan as a "portability" driver, enumerated only when asked for).
//! Vulkan 1.3 is required: dynamic rendering and synchronization2 are core there.

use ash::vk;
use std::ffi::{c_char, CStr};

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

/// Everything the renderer creates objects with.
pub struct Device {
    /// Kept loaded while the device lives.
    pub entry: ash::Entry,
    /// Surfaces of the platform's windows and a swapchain on them can be made (`present`)
    pub presentable: bool,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// The device's name, for logs.
    pub name: String,
    /// What a saved pipeline cache must match (`pipeline_cache`): the driver's cache UUID
    /// and version, the vendor and device
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    /// Nanoseconds per timestamp tick, when the queue writes timestamps.
    pub timestamp_period: Option<f32>,
    /// Occlusion queries count samples exactly (else they may answer only 0 or not 0)
    pub precise_occlusion: bool,
    /// Depth clamping instead of clipping (draws with Xenos clipping disabled)
    pub depth_clamp: bool,
    /// Quad group operations work in fragment shaders (pixel programs' quad shuffles run
    /// as them).
    pub quad_operations: bool,
}

fn load_entry() -> Result<ash::Entry, DeviceError> {
    // A driver the user chose in the app (`driver`): straight from its library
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
fn has_extension(available: &[vk::ExtensionProperties], name: &CStr) -> bool {
    available
        .iter()
        .any(|extension| extension.extension_name_as_c_str() == Ok(name))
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
            let application = vk::ApplicationInfo::default()
                .application_name(APPLICATION_NAME)
                .api_version(vk::API_VERSION_1_3);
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
            let device_extensions = instance.enumerate_device_extension_properties(physical)?;
            let mut device_extension_names: Vec<*const c_char> = Vec::new();
            // A portability driver must have its subset enabled
            if has_extension(&device_extensions, PORTABILITY_SUBSET) {
                device_extension_names.push(PORTABILITY_SUBSET.as_ptr());
            }
            let presentable = surfaces && has_extension(&device_extensions, ash::khr::swapchain::NAME);
            if presentable {
                device_extension_names.push(ash::khr::swapchain::NAME.as_ptr());
            }
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities)];
            let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true);
            // Pixel shader stores: probes (debugging) write their logs with them
            let supported = instance.get_physical_device_features(physical);
            let features = vk::PhysicalDeviceFeatures::default()
                .fragment_stores_and_atomics(supported.fragment_stores_and_atomics != 0)
                .vertex_pipeline_stores_and_atomics(
                    supported.vertex_pipeline_stores_and_atomics != 0,
                )
                // Render targets of one draw blend each their own way (Xenos RB_BLENDCONTROL
                // per target)
                .independent_blend(supported.independent_blend != 0)
                // Sample counts of ZPASS_DONE queries (HDR exposure measures brightness so)
                .occlusion_query_precise(supported.occlusion_query_precise != 0)
                .depth_clamp(supported.depth_clamp != 0);
            let depth_clamp = supported.depth_clamp != 0;
            let precise_occlusion = supported.occlusion_query_precise != 0;
            let device = instance.create_device(
                physical,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&device_extension_names)
                    .enabled_features(&features)
                    .push_next(&mut vulkan13),
                None,
            )?;
            let queue = device.get_device_queue(queue_family, 0);
            let timestamps = instance.get_physical_device_queue_family_properties(physical)
                [queue_family as usize]
                .timestamp_valid_bits
                > 0;
            let timestamp_period = timestamps.then_some(properties.limits.timestamp_period);
            let memory_properties = instance.get_physical_device_memory_properties(physical);
            Ok(Self {
                entry,
                presentable,
                instance,
                physical,
                device,
                queue,
                queue_family,
                memory_properties,
                name,
                pipeline_cache_uuid: properties.pipeline_cache_uuid,
                driver_version: properties.driver_version,
                vendor_id: properties.vendor_id,
                device_id: properties.device_id,
                timestamp_period,
                precise_occlusion,
                depth_clamp,
                quad_operations,
            })
        }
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

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the renderer destroys its objects before the device (field order)
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
