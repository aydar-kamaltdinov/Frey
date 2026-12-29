// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Frames straight into the app's window through a Vulkan swapchain: the front buffer image is
//! blitted into the next swapchain image on the GPU and presented, with no readback and no
//! copy through the CPU (the window path copied each frame twice: into a host buffer, then
//! row by row into the window's buffer).
//!
//! The host hands over the window (`set_window`, an `ANativeWindow*`); the renderer, on the
//! GPU thread, notices the change at its next frame end and (re)makes the surface and
//! swapchain. A surface holds its own reference to the window, so the host may release
//! its own. When no swapchain can be made the host's copying path stays in use
//! (`active` false).
//!
//! Acquiring never waits: with no swapchain image free the frame is not presented (the GPU
//! thread keeps emulating instead of waiting for the display).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use crate::device::Device;

mod trace;
pub use trace::pm4_observer;

/// Told the swapchain's nominal refresh duration (nanoseconds, 0: presenting stopped) and the
/// `VK_GOOGLE_display_timing` `actualPresentTime` (CLOCK_MONOTONIC nanoseconds) of each
/// presented frame that reached the screen.
pub type NominalListener = fn(nanos: u64);
pub type DisplayedListener = fn(displayed_nanos: u64);
static LISTENERS: OnceLock<(NominalListener, DisplayedListener)> = OnceLock::new();

/// The host's listeners for the refresh and frames reaching the screen (set once)
pub fn set_display_listeners(nominal: NominalListener, displayed: DisplayedListener) {
    let _ = LISTENERS.set((nominal, displayed));
}

/// An owned Android window reference. The recorder may process a queued window
/// change after the host has already detached the corresponding SurfaceView.
///
/// # Safety
/// Implementors must keep the returned ANativeWindow alive and usable from the
/// recording thread until the last reference is dropped.
pub unsafe trait NativeWindow: Send + Sync {
    fn raw(&self) -> *mut c_void;
}

pub type WindowRef = Arc<dyn NativeWindow>;

static WINDOW: Mutex<Option<WindowRef>> = Mutex::new(None);
static WINDOW_CHANGES: AtomicU64 = AtomicU64::new(0);
/// Whether direct presentation is wanted at all (the host's switch)
static WANTED: AtomicBool = AtomicBool::new(true);
/// A renderer presents into the window now: the host leaves its copying path alone
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The window change count the renderer last tried to present for (`cpu_path_allowed`)
static TRIED: AtomicU64 = AtomicU64::new(u64::MAX);

/// Publish the window and its generation together. Drop the old owner outside the lock.
pub fn set_window(window: Option<WindowRef>) {
    let mut slot = WINDOW.lock().unwrap_or_else(|p| p.into_inner());
    let old = std::mem::replace(&mut *slot, window);
    WINDOW_CHANGES.fetch_add(1, Ordering::Release);
    drop(slot);
    drop(old);
}

/// Turns direct presentation on or off (off: the host shows frames it reads back).
pub fn set_wanted(wanted: bool) {
    WANTED.store(wanted, Ordering::Release);
    WINDOW_CHANGES.fetch_add(1, Ordering::AcqRel);
}

/// Whether a renderer presents into the window itself.
pub fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Whether the host may show frames by copying them into the window: a window takes one
/// producer, so the copy path waits until the renderer tried the current window and could
/// not make a swapchain on it (or direct presentation is off).
pub fn cpu_path_allowed() -> bool {
    if !WANTED.load(Ordering::Acquire) {
        return true;
    }
    !active() && TRIED.load(Ordering::Acquire) == WINDOW_CHANGES.load(Ordering::Acquire)
}

/// The common case needs only a generation check, with no lock or Arc traffic.
pub(crate) fn changed_window(seen: u64) -> Option<(u64, Option<WindowRef>)> {
    if seen == WINDOW_CHANGES.load(Ordering::Acquire) {
        return None;
    }
    let slot = WINDOW.lock().unwrap_or_else(|p| p.into_inner());
    let generation = WINDOW_CHANGES.load(Ordering::Acquire);
    let window = if WANTED.load(Ordering::Acquire) {
        slot.clone()
    } else {
        None
    };
    Some((generation, window))
}

/// A render-finished semaphore belongs to one image of one swapchain.
struct PresentImage {
    target: vk::Image,
    rendered: vk::Semaphore,
}

/// Build the entire image set before allowing the recorder to acquire an image.
fn prepare_images(
    images: Result<Vec<vk::Image>, vk::Result>,
    mut create: impl FnMut() -> Result<vk::Semaphore, vk::Result>,
    mut destroy: impl FnMut(vk::Semaphore),
) -> Result<Vec<PresentImage>, vk::Result> {
    let images = images?;
    if images.is_empty() {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    let mut ready: Vec<PresentImage> = Vec::with_capacity(images.len());
    for target in images {
        let rendered = create().inspect_err(|_| {
            for image in &ready {
                destroy(image.rendered);
            }
        })?;
        ready.push(PresentImage { target, rendered });
    }
    Ok(ready)
}

/// The acquire semaphore returns to the pool once the submission retires.
pub(crate) struct Pending {
    index: u32,
    pub target: vk::Image,
    pub acquired: vk::Semaphore,
    pub rendered: vk::Semaphore,
}

pub(crate) struct Presenter {
    surfaces: ash::khr::surface::Instance,
    swapchains: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<PresentImage>,
    pub extent: vk::Extent2D,
    /// Acquire semaphores not in use
    spare: Vec<vk::Semaphore>,
    /// The swapchain no longer matches the window (resized, rotated): made again next frame
    pub stale: bool,
    /// The swapchain keeps images upright while the display is rotated: the system reports
    /// it suboptimal on every frame, which making it again would not change (it did, every
    /// frame, with the queue idle each time: 5 % of the GPU thread in an NFS race)
    rotated: bool,
    /// `MAILBOX` when the surface has it, else `FIFO` (`present_mode_name`)
    pub mode: vk::PresentModeKHR,
    /// `VK_GOOGLE_display_timing` when the device has it. Used to read the panel's refresh
    /// and `actualPresentTime` for the guest vblank. Presents are not scheduled: a future
    /// `desiredPresentTime` is "not before", and Android's loader writes that timestamp
    /// only when it is non-zero, after which it sticks (`SetSwapchainFrameTimestamp`).
    timing: Option<ash::google::display_timing::Device>,
    /// Next present id (display timing reports frames by it)
    present_id: u32,
    trace: Option<trace::Trace>,
}

impl Presenter {
    /// A surface and swapchain on `window`; None when the device cannot present there.
    pub fn new(device: &Device, window: &dyn NativeWindow) -> Option<Self> {
        if !device.presentable {
            return None;
        }
        let surfaces = ash::khr::surface::Instance::new(&device.entry, &device.instance);
        let android = ash::khr::android_surface::Instance::new(&device.entry, &device.instance);
        // SAFETY: the host passed a live ANativeWindow; the surface takes a reference to it
        let surface = unsafe {
            android.create_android_surface(
                &vk::AndroidSurfaceCreateInfoKHR::default().window(window.raw()),
                None,
            )
        }
        .ok()?;
        // SAFETY: our queue family and new surface
        let supported = unsafe {
            surfaces.get_physical_device_surface_support(
                device.physical,
                device.queue_family,
                surface,
            )
        };
        if supported != Ok(true) {
            // SAFETY: nothing uses it yet
            unsafe { surfaces.destroy_surface(surface, None) };
            return None;
        }
        let mut presenter = Self {
            swapchains: ash::khr::swapchain::Device::new(&device.instance, &device.device),
            surfaces,
            surface,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            extent: vk::Extent2D::default(),
            spare: Vec::new(),
            stale: true,
            rotated: false,
            mode: vk::PresentModeKHR::FIFO,
            timing: device.display_timing.then(|| {
                ash::google::display_timing::Device::new(&device.instance, &device.device)
            }),
            present_id: 1,
            trace: None,
        };
        let fallback = vk::Extent2D {
            width: 1280,
            height: 720,
        };
        if presenter.make(device, fallback).is_err() {
            presenter.destroy(device);
            return None;
        }
        Some(presenter)
    }

    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    /// A lost surface requires the window to be attached again. The normal
    /// attachment path falls back to the host copy path if that fails.
    fn invalidate(&mut self, error: vk::Result) {
        self.stale = true;
        if error == vk::Result::ERROR_SURFACE_LOST_KHR {
            WINDOW_CHANGES.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub fn remake(&mut self, device: &Device, fallback: vk::Extent2D) -> bool {
        if let Err(error) = self.make(device, fallback) {
            self.invalidate(error);
            return false;
        }
        true
    }

    /// (Re)makes the swapchain for the window's current size (`fallback`: when it has none).
    fn make(&mut self, device: &Device, fallback: vk::Extent2D) -> Result<(), vk::Result> {
        self.stale = true;
        // SAFETY: plain queries on our surface; the old swapchain is retired through
        // old_swapchain and destroyed once the queue is idle
        unsafe {
            let capabilities = self
                .surfaces
                .get_physical_device_surface_capabilities(device.physical, self.surface)?;
            let formats = self
                .surfaces
                .get_physical_device_surface_formats(device.physical, self.surface)?;
            let format = [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM]
                .into_iter()
                .find_map(|wanted| formats.iter().find(|f| f.format == wanted))
                .or(formats.first())
                .copied()
                .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
            let modes = self
                .surfaces
                .get_physical_device_surface_present_modes(device.physical, self.surface)?;
            // The panel latches on vblank either way. Android's loader rejects IMMEDIATE
            // and FIFO_RELAXED, and maps MAILBOX to setSwapInterval(0), FIFO to
            // setSwapInterval(1) (swapchain.cpp). Interval 1 holds every queued image for
            // its own vblank, so a frame that is already late keeps the newer one behind
            // it. Interval 0 keeps a single pending image and a newer present replaces it.
            // FIFO remains the fallback the spec requires every surface to support.
            let mode = if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                vk::PresentModeKHR::MAILBOX
            } else {
                vk::PresentModeKHR::FIFO
            };
            let extent = if capabilities.current_extent.width == u32::MAX {
                fallback
            } else {
                capabilities.current_extent
            };
            if extent.width == 0 || extent.height == 0 {
                return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
            }
            // Triple buffering keeps input latency low while giving FIFO a free image.
            let mut count = capabilities.min_image_count.max(3);
            if capabilities.max_image_count > 0 {
                count = count.min(capabilities.max_image_count);
            }
            // The compositor rotates: images stay upright (identity when allowed)
            let transform = if capabilities
                .supported_transforms
                .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
            {
                vk::SurfaceTransformFlagsKHR::IDENTITY
            } else {
                capabilities.current_transform
            };
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::INHERIT,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            ]
            .into_iter()
            .find(|alpha| capabilities.supported_composite_alpha.contains(*alpha))
            .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
            let replacement = self.swapchains.create_swapchain(
                &vk::SwapchainCreateInfoKHR::default()
                    .surface(self.surface)
                    .min_image_count(count)
                    .image_format(format.format)
                    .image_color_space(format.color_space)
                    .image_extent(extent)
                    .image_array_layers(1)
                    .image_usage(
                        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    )
                    .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .pre_transform(transform)
                    .composite_alpha(alpha)
                    .present_mode(mode)
                    .clipped(true)
                    .old_swapchain(self.swapchain),
                None,
            );
            // VkSwapchainCreateInfoKHR: calling vkCreateSwapchainKHR retires
            // oldSwapchain even on failure. A retry must never pass it again.
            self.release_swapchain(device);
            let swapchain = replacement?;
            let images = prepare_images(
                self.swapchains.get_swapchain_images(swapchain),
                || {
                    device
                        .device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                },
                |semaphore| device.device.destroy_semaphore(semaphore, None),
            )
            .inspect_err(|_| self.swapchains.destroy_swapchain(swapchain, None))?;
            self.swapchain = swapchain;
            self.images = images;
            self.extent = extent;
            self.trace = trace::Trace::start(self.timing.is_some());
            self.mode = mode;
            if let Some(timing) = &self.timing {
                let nominal = timing
                    .get_refresh_cycle_duration(swapchain)
                    .map_or(0, |cycle| cycle.refresh_duration);
                eprintln!(
                    "display refresh: nominal {:.3} Hz",
                    1e9 / nominal.max(1) as f64
                );
                if let Some((on_nominal, _)) = LISTENERS.get() {
                    on_nominal(nominal);
                }
            }
            self.stale = false;
            self.rotated = transform != capabilities.current_transform;
            Ok(())
        }
    }

    /// The next swapchain image and the semaphore signalled when it is ready.
    pub fn acquire(&mut self, device: &Device) -> Result<Pending, vk::Result> {
        if self.stale {
            return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
        }
        let acquired = match self.spare.pop() {
            Some(semaphore) => semaphore,
            // SAFETY: object creation with a valid info
            None => unsafe {
                device
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }?,
        };
        // SAFETY: our swapchain; timeout 0 never waits
        let result = unsafe {
            self.swapchains
                .acquire_next_image(self.swapchain, 0, acquired, vk::Fence::null())
        };
        match result {
            Ok((index, suboptimal)) => {
                self.stale |= suboptimal && !self.rotated;
                let image = &self.images[index as usize];
                Ok(Pending {
                    index,
                    target: image.target,
                    acquired,
                    rendered: image.rendered,
                })
            }
            Err(error) => {
                self.spare.push(acquired);
                if !matches!(error, vk::Result::NOT_READY | vk::Result::TIMEOUT) {
                    self.invalidate(error);
                }
                Err(error)
            }
        }
    }

    /// Queues the image whose blit signals `pending.rendered` and reports acceptance.
    pub fn present(
        &mut self,
        device: &Device,
        pending: &Pending,
        frame: u64,
        submission: u64,
    ) -> bool {
        let (swapchains, indices, waits) = ([self.swapchain], [pending.index], [pending.rendered]);
        // Zero keeps the window on an automatic timestamp. A future time would hold the
        // image, and Android does not clear a timestamp that was set earlier.
        let times = [vk::PresentTimeGOOGLE {
            present_id: self.present_id,
            desired_present_time: 0,
        }];
        let mut times_info = vk::PresentTimesInfoGOOGLE::default().times(&times);
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if self.timing.is_some() {
            info = info.push_next(&mut times_info);
        }
        let request = self
            .trace
            .as_mut()
            .and_then(|trace| trace.request(self.present_id, frame, submission));
        // SAFETY: an image acquired from our swapchain, its blit submitted with the semaphore
        let result = unsafe {
            self.swapchains
                .queue_present(device.queue.lock().handle, &info)
        };
        if let (Some(trace), Some(request)) = (&mut self.trace, request) {
            trace.result(request, result);
        }
        if self.timing.is_some() {
            self.present_id = self.present_id.wrapping_add(1);
            self.report_displayed();
        }
        match result {
            Ok(suboptimal) => {
                self.stale |= suboptimal && !self.rotated;
                true
            }
            Err(error) => {
                self.invalidate(error);
                false
            }
        }
    }

    /// Frames that reached the screen since the last call, to the listener (raw
    /// `actualPresentTime` in CLOCK_MONOTONIC nanoseconds, skipping unavailable 0 entries).
    fn report_displayed(&mut self) {
        let Some(timing) = &self.timing else { return };
        // SAFETY: our swapchain; the call only reads timings already collected
        let Ok(past) = (unsafe { timing.get_past_presentation_timing(self.swapchain) }) else {
            return;
        };
        let listener = LISTENERS.get().map(|(_, on_displayed)| *on_displayed);
        for frame in past {
            if let Some(trace) = &self.trace {
                trace.timing(frame);
            }
            if frame.actual_present_time > 0 {
                if let Some(on_displayed) = listener {
                    on_displayed(frame.actual_present_time);
                }
            }
        }
    }

    /// An acquire semaphore whose submission finished, for reuse
    pub fn give_back(&mut self, acquired: vk::Semaphore) {
        self.spare.push(acquired);
    }

    /// Retire just this generation. The surface and the free acquire semaphores
    /// live across remakes, including retries after a failed creation.
    fn release_swapchain(&mut self, device: &Device) {
        if self.swapchain == vk::SwapchainKHR::null() {
            return;
        }
        self.trace = None;
        if let (Some(_), Some((on_nominal, _))) = (&self.timing, LISTENERS.get()) {
            on_nominal(0);
        }
        // SAFETY: after the queue is idle nothing uses them
        unsafe {
            let _ = device.device.queue_wait_idle(device.queue.lock().handle);
            for image in self.images.drain(..) {
                device.device.destroy_semaphore(image.rendered, None);
            }
            self.swapchains.destroy_swapchain(self.swapchain, None);
            self.swapchain = vk::SwapchainKHR::null();
        }
    }

    pub fn destroy(mut self, device: &Device) {
        self.release_swapchain(device);
        // SAFETY: the swapchain is gone and the spare semaphores are idle.
        unsafe {
            for semaphore in self.spare {
                device.device.destroy_semaphore(semaphore, None);
            }
            self.surfaces.destroy_surface(self.surface, None);
        }
    }
}

/// Short name of the swapchain's present mode, for the log line
pub(crate) fn present_mode_name(mode: vk::PresentModeKHR) -> &'static str {
    match mode {
        vk::PresentModeKHR::MAILBOX => "mailbox",
        vk::PresentModeKHR::FIFO => "fifo",
        _ => "other",
    }
}

/// Records that the renderer tried window change `changes` and whether it presents there
/// now (the host's copying path stays off while it does).
pub(crate) fn set_active(changes: u64, active: bool) {
    ACTIVE.store(active, Ordering::Release);
    TRIED.store(changes, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn missing_swapchain_images_never_allocate_semaphores() {
        for (images, error) in [
            (
                Err(vk::Result::ERROR_SURFACE_LOST_KHR),
                vk::Result::ERROR_SURFACE_LOST_KHR,
            ),
            (Ok(Vec::new()), vk::Result::ERROR_INITIALIZATION_FAILED),
        ] {
            let result = prepare_images(images, || unreachable!(), |_| unreachable!());
            assert_eq!(result.err(), Some(error));
        }
    }

    #[test]
    fn failed_image_setup_releases_the_partial_set_before_retry() {
        let images = [vk::Image::from_raw(1), vk::Image::from_raw(2)];
        let first = vk::Semaphore::from_raw(10);
        let mut attempts = [Ok(first), Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)].into_iter();
        let mut released = Vec::new();
        let failed = prepare_images(
            Ok(images.to_vec()),
            || attempts.next().unwrap(),
            |semaphore| released.push(semaphore),
        );
        assert_eq!(failed.err(), Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(released, [first]);

        let mut ids = 20..;
        let ready = prepare_images(
            Ok(images.to_vec()),
            || Ok(vk::Semaphore::from_raw(ids.next().unwrap())),
            |_| unreachable!(),
        )
        .unwrap();
        assert_eq!(ready.len(), images.len());
        for (i, image) in ready.iter().enumerate() {
            assert_eq!(image.target, images[i]);
            assert_eq!(image.rendered.as_raw(), 20 + i as u64);
        }
    }
}
