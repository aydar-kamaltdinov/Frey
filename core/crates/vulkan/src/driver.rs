// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A Vulkan driver the user chose in the app instead of the system's (Android).
//!
//! Drivers come as zip packages (`meta.json` and the library, e.g. Turnip's
//! `libvulkan_freedreno.so`); the app unpacks them into its own storage and names the
//! library's path here before the renderer starts. Such a library is an Android Vulkan HAL
//! module: it exports `HMI` (a `hw_module_t`), whose `open("vk0")` gives a `hwvulkan_device_t`
//! with the driver's `vkGetInstanceProcAddr`.
//!
//! Two routes: first through Android's own Vulkan loader with libadrenotools
//! (`open_through_loader`), which alone gives a window surface and swapchain (the loader makes
//! them on the driver's `VK_ANDROID_native_buffer`); if that fails, the driver called directly
//! (`load_direct`: no layers, frames go to the window through memory).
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
        // The command-line tools (frey-replay on the phone): env FREY_VULKAN_DRIVER=<library>
        .or_else(|| std::env::var("FREY_VULKAN_DRIVER").ok())
}

fn last_error() -> String {
    // SAFETY: dlerror returns null or a C string valid until the next dl call on this thread
    let error = unsafe { libc::dlerror() };
    if error.is_null() {
        "unknown error".into()
    } else {
        unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned()
    }
}

/// How the chosen driver was loaded last (for the log): through the system loader, or directly
/// and why the loader route failed
static ROUTE: Mutex<Option<String>> = Mutex::new(None);

/// How the chosen driver was loaded last, for the log (None: the system driver)
pub fn route() -> Option<String> {
    ROUTE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone()
}

/// The chosen driver's entry point: through the system loader (libadrenotools) when it works,
/// else the driver called directly
pub fn load(path: &str) -> Result<ash::Entry, String> {
    // Debugging (env FREY_DRIVER_DIRECT=1): the driver called directly, as before libadrenotools
    let through_loader = if std::env::var_os("FREY_DRIVER_DIRECT").is_some_and(|v| v == "1") {
        Err("FREY_DRIVER_DIRECT=1".to_string())
    } else {
        open_through_loader(path)
    };
    let (entry, route) = match through_loader {
        Ok(entry) => (Ok(entry), "through the system Vulkan loader (libadrenotools)".to_string()),
        Err(why) => (load_direct(path), format!("loaded directly (frames to the window through memory): the system loader route failed: {why}")),
    };
    eprintln!("vulkan driver {path}: {route}");
    *ROUTE.lock().unwrap_or_else(|poison| poison.into_inner()) = Some(route);
    entry
}

/// `adrenotools_open_libvulkan`'s flag: load a custom driver instead of the system's
const ADRENOTOOLS_DRIVER_CUSTOM: c_int = 1;
/// The library libadrenotools is shipped as, in the app's native library folder (gradle
/// `buildAdrenotools`)
const ADRENOTOOLS_LIBRARY: &CStr = c"libadrenotools.so";

/// The system loader with `path` as its driver (libadrenotools: a new instance of
/// `libvulkan.so` whose driver load is redirected). Needs native libraries extracted to the
/// app's library folder (legacy packaging), the hooks there, the driver in private storage.
fn open_through_loader(path: &str) -> Result<ash::Entry, String> {
    type OpenLibvulkan = unsafe extern "C" fn(
        c_int,
        c_int,
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
        *mut *mut c_void,
    ) -> *mut c_void;
    let driver = std::path::Path::new(path);
    let hooks = library_folder().ok_or("the app's library folder is unknown")?;
    let folder = driver.parent().ok_or("the driver has no folder")?;
    let name = driver.file_name().ok_or("the driver has no file name")?;
    // libadrenotools joins folder and name as given: folders end with a slash
    let text = |s: String| CString::new(s).map_err(|_| "a path with a zero byte".to_string());
    let hooks = text(format!("{}/", hooks.display()))?;
    let folder = text(format!("{}/", folder.display()))?;
    let name = text(name.to_string_lossy().into_owned())?;
    // SAFETY: libadrenotools' entry point has this signature (include/adrenotools/driver.h);
    // the strings live through the call; the loader instance stays open for the process
    unsafe {
        let library = libc::dlopen(ADRENOTOOLS_LIBRARY.as_ptr(), libc::RTLD_NOW);
        if library.is_null() {
            return Err(format!("libadrenotools.so: {}", last_error()));
        }
        let open = libc::dlsym(library, c"adrenotools_open_libvulkan".as_ptr());
        if open.is_null() {
            return Err(format!("libadrenotools.so: {}", last_error()));
        }
        let open: OpenLibvulkan = std::mem::transmute(open);
        let handle = open(
            libc::RTLD_NOW,
            ADRENOTOOLS_DRIVER_CUSTOM,
            std::ptr::null(),
            hooks.as_ptr(),
            folder.as_ptr(),
            name.as_ptr(),
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        if handle.is_null() {
            return Err("libadrenotools could not open the system loader with this driver".into());
        }
        let symbol = libc::dlsym(handle, c"vkGetInstanceProcAddr".as_ptr());
        if symbol.is_null() {
            return Err("the loader instance has no vkGetInstanceProcAddr".into());
        }
        let get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr = std::mem::transmute(symbol);
        Ok(ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr,
        }))
    }
}

/// The folder our own library was loaded from: the app's native library folder
/// (`ApplicationInfo.nativeLibraryDir`) when libraries are extracted, where the hooks lie
fn library_folder() -> Option<std::path::PathBuf> {
    // SAFETY: an address inside this library; dladdr fills `info` with static strings
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(library_folder as *const c_void, &mut info) == 0 || info.dli_fname.is_null()
        {
            return None;
        }
        let path = CStr::from_ptr(info.dli_fname).to_str().ok()?;
        std::path::Path::new(path)
            .parent()
            .map(std::path::Path::to_path_buf)
    }
}

/// The chosen driver's entry point: its library loaded and its Vulkan device opened, called
/// directly. The library stays loaded for the life of the process (the renderer may be made
/// again).
fn load_direct(path: &str) -> Result<ash::Entry, String> {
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
            return Err(format!(
                "driver {path}: opening its Vulkan device failed ({status})"
            ));
        }
        let device = device as *const VulkanDevice;
        Ok(ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: (*device).get_instance_proc_addr,
        }))
    }
}
