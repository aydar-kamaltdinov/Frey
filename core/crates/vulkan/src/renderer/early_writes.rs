// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Texture uploads recorded into the early command buffer while a rendering pass stays open.
//!
//! The early command buffer runs before everything the submission's main one holds
//! (`Recorder::early_commands`). An upload into a new image always may go there; an upload
//! into an image the submission already has only when nothing recorded in its main buffer so
//! far reads or writes that image: no draw of the submission sampled it, no upload wrote it.
//! Else the upload ends the open pass and goes in order (`PassEnd::TextureUpload`). Both
//! sets hold raw image view handles and are emptied at each submission (`submit`).

use ash::vk;
use ash::vk::Handle;

use super::VulkanRenderer;
use crate::context::Image;

impl VulkanRenderer {
    /// Whether an upload into the texture under `key` may go into the early command buffer:
    /// none is kept under it (the upload makes a new image), or this submission neither
    /// sampled nor wrote the one kept
    pub(super) fn texture_writable_early(&self, key: &crate::texture_cache_log::Key) -> bool {
        self.textures
            .get(key)
            .is_none_or(|texture| self.image_untouched_in_submission(&texture.image))
    }

    /// Whether no draw of this submission sampled `image` through any of its views and no
    /// upload of it wrote it
    fn image_untouched_in_submission(&self, image: &Image) -> bool {
        std::iter::once(image.view)
            .chain(image.srgb_view)
            .all(|view| {
                let raw = view.as_raw();
                !self.sampled_views_in_submission.contains(&raw)
                    && !self.written_views_in_submission.contains(&raw)
            })
    }

    /// An upload into the texture under `key` was recorded (early or in order): a later
    /// upload of it in this submission goes in order after it
    pub(super) fn note_texture_written(&mut self, key: &crate::texture_cache_log::Key) {
        let Some(texture) = self.textures.get(key) else {
            return;
        };
        let image = &texture.image;
        for view in std::iter::once(image.view).chain(image.srgb_view) {
            self.written_views_in_submission.insert(view.as_raw());
        }
    }

    /// A draw samples `views`: an upload into one of them later in this submission must
    /// not run before the draw
    pub(super) fn note_sampled_views(&mut self, views: &[(vk::ImageView, vk::Sampler)]) {
        for &(view, _) in views {
            if view != vk::ImageView::null() {
                self.sampled_views_in_submission.insert(view.as_raw());
            }
        }
    }
}
