//! A Vulkan driver the user chose in the app instead of the system's (Android).
//!
//! Drivers come as zip packages (`meta.json` and the library, e.g. Turnip's
//! `libvulkan_freedreno.so`); the app unpacks them into its own storage and names the
//! library's path here before the renderer starts. Such a library is an Android Vulkan HAL
//! module: it exports `HMI` (a `hw_module_t`), whose `open("vk0")` gives a `hwvulkan_device_t`
//! with the driver's `vkGetInstanceProcAddr`. The renderer then calls the driver directly,
//! without the system loader (no layers; it needs no window surface).
//!
//! The structures follow AOSP's public HAL headers (`hardware/hardware.h`,
//! `hardware/hwvulkan.h`).

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::Mutex;

use ash::vk;

/// The library path chosen for the next renderer (None: the system driver)
static CHOSEN: Mutex<Option<String>> = Mutex::new(None);

/// `HWVULKAN_DEVICE_0`
const DEVICE_NAME: &CStr = c"vk0";
/// The module symbol of a HAL library (`HAL_MODULE_INFO_SYM_AS_STR`)
const MODULE_SYMBOL: &CStr = c"HMI";
/// libhardware's soname, which drivers list as needed (`frey-hardware-stub` provides it)
const HARDWARE_STUB: &CStr = c"libhardware.so";

/// `struct hw_module_methods_t`
#[repr(C)]
struct ModuleMethods {
    open: unsafe extern "C" fn(*const Module, *const c_char, *mut *mut DeviceHeader) -> c_int,
}

/// `struct hw_module_t` (64-bit layout)
#[repr(C)]
struct Module {
    tag: u32,
    module_api_version: u16,
    hal_api_version: u16,
    id: *const c_char,
    name: *const c_char,
    author: *const c_char,
    methods: *const ModuleMethods,
    dso: *mut c_void,
    reserved: [u64; 32 - 7],
}

/// `struct hw_device_t` (64-bit layout)
#[repr(C)]
struct DeviceHeader {
    tag: u32,
    version: u32,
    module: *const Module,
    reserved: [u64; 12],
    close: Option<unsafe extern "C" fn(*mut DeviceHeader) -> c_int>,
}

/// `struct hwvulkan_device_t`
#[repr(C)]
struct VulkanDevice {
    common: DeviceHeader,
    enumerate_instance_extension_properties: vk::PFN_vkEnumerateInstanceExtensionProperties,
    create_instance: vk::PFN_vkCreateInstance,
    get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
}

/// Names the driver library the next renderer loads (None: the system driver).
pub fn choose(path: Option<String>) {
    *CHOSEN.lock().unwrap_or_else(|poison| poison.into_inner()) = path;
}

/// The chosen library's path, if any.
pub fn chosen() -> Option<String> {
    CHOSEN
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone()
}

fn last_error() -> String {
    // SAFETY: dlerror returns null or a C string valid until the next dl call on this thread
    let error = unsafe { libc::dlerror() };
    if error.is_null() {
        "unknown error".into()
    } else {
        unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned()
    }
}

/// The chosen driver's entry point: its library loaded and its Vulkan device opened. The
/// library stays loaded for the life of the process (the renderer may be made again).
pub fn load(path: &str) -> Result<ash::Entry, String> {
    let library = CString::new(path).map_err(|_| format!("driver path {path}"))?;
    // SAFETY: plain dlopen/dlsym; the HAL calls follow the module's published layout and
    // contract (open fills in the device or returns an error)
    unsafe {
        // libhardware first, ours: the driver's needed library then resolves to it
        if libc::dlopen(HARDWARE_STUB.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL).is_null() {
            return Err(format!("libhardware stub: {}", last_error()));
        }
        let handle = libc::dlopen(library.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if handle.is_null() {
            return Err(format!("driver {path}: {}", last_error()));
        }
        let module = libc::dlsym(handle, MODULE_SYMBOL.as_ptr()) as *const Module;
        if module.is_null() || (*module).methods.is_null() {
            return Err(format!("driver {path}: no Vulkan HAL module (HMI)"));
        }
        let mut device: *mut DeviceHeader = std::ptr::null_mut();
        let status = ((*(*module).methods).open)(module, DEVICE_NAME.as_ptr(), &mut device);
        if status != 0 || device.is_null() {
            return Err(format!("driver {path}: opening its Vulkan device failed ({status})"));
        }
        let device = device as *const VulkanDevice;
        Ok(ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: (*device).get_instance_proc_addr,
        }))
    }
}
