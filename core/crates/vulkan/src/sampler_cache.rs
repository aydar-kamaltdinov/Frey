// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vulkan sampler ownership and decoding of Xenos SQ_TEX sampling fields. Field sources are
//! the existing a2xx references below. Image addresses and dimensions do not participate in
//! sampler identity. The cache is tied to one device and lives until its GPU work is done.

use ash::vk;
use frey_gpu::fast_hash::FastMap;
use frey_gpu::shader::ucode::Fetch;

use crate::device::Device;

pub(crate) const MIP_FILTER_SHIFT: u32 = 23;
pub(crate) const BASE_MIP_ONLY: u32 = 2;
const SAMPLER_FILTER_SHIFT: u32 = 19;
const SAMPLER_FILTER_MASK: u32 = 0x1ff << SAMPLER_FILTER_SHIFT;
const MIP_FILTER_MASK: u32 = 3 << MIP_FILTER_SHIFT;

/// Static TEX instruction fields, positioned relative to SQ_TEX_3's four filter fields.
/// An unset mask bit inherits the live fetch constant's setting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct SamplerOverride {
    mask: u16,
    bits: u16,
}

impl SamplerOverride {
    pub(crate) fn from_fetch(fetch: Fetch) -> Self {
        let [mag, min, mip] = fetch.texture_filters();
        let anisotropy = fetch.texture_anisotropy();
        let mut sampler = Self::default();
        for (value, shift, field, last_supported) in [
            (mag, 0, 3, 1),
            (min, 2, 3, 1),
            (mip, 4, 3, 2),
            (anisotropy, 6, 7, 5),
        ] {
            if value <= last_supported {
                sampler.mask |= (field << shift) as u16;
                sampler.bits |= (value << shift) as u16;
            }
        }
        sampler
    }

    pub(crate) fn effective_word(self, word: u32) -> u32 {
        let mask = u32::from(self.mask) << SAMPLER_FILTER_SHIFT;
        (word & !mask) | (u32::from(self.bits) << SAMPLER_FILTER_SHIFT)
    }

    /// A static request for mipmaps can require a longer image than the live descriptor's
    /// base-only filter. A base-only sampler can use the whole existing view.
    pub(crate) fn image_word(self, word: u32) -> u32 {
        let effective = self.effective_word(word);
        if mip_filter(word) == BASE_MIP_ONLY && mip_filter(effective) != BASE_MIP_ONLY {
            (word & !MIP_FILTER_MASK) | (effective & MIP_FILTER_MASK)
        } else {
            word
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TextureBinding {
    pub constant: u32,
    pub sampler: SamplerOverride,
}

pub(crate) fn mip_filter(word: u32) -> u32 {
    (word >> MIP_FILTER_SHIFT) & 3
}

/// Only the choice of base-only versus a mip chain can affect the sampled image.
pub(crate) fn texture_filter_key(word: u32) -> u32 {
    let base_only = if mip_filter(word) == BASE_MIP_ONLY {
        BASE_MIP_ONLY << MIP_FILTER_SHIFT
    } else {
        0
    };
    (word & !SAMPLER_FILTER_MASK) | base_only
}

pub(crate) const LOD_BIAS_BITS: u32 = 10;
pub(crate) const LOD_BIAS_FRACTION_BITS: u32 = 5;
pub(crate) const LOD_BIAS_GAIN_BITS: u32 = LOD_BIAS_BITS / 2;
pub(crate) const LOD_BIAS_GAIN_MASK: u32 = (1 << LOD_BIAS_GAIN_BITS) - 1;

/// SQ_TEX_4 LOD_BIAS (bits 12-21, a2xx rnndb).
fn sampler_lod_bias_bits(word4: u32) -> u32 {
    (word4 >> 12) & ((1 << LOD_BIAS_BITS) - 1)
}

/// Signed fixed point in levels, with five fraction bits.
fn sampler_lod_bias(bits: u32) -> f32 {
    let shift = u32::BITS - LOD_BIAS_BITS;
    let signed = ((bits << shift) as i32) >> shift;
    signed as f32 / (1 << LOD_BIAS_FRACTION_BITS) as f32
}

/// Reuse spare mantissa bits in the first two per-fetch gains. These gains are an
/// unsigned integer of at most 16 bits (including 1 for a constant channel), scaled
/// by a finite normal power of two. Each leaves at least eight low mantissa bits free.
pub(crate) fn pack_sampler_lod_bias(gains: &mut [u32; 4], word4: u32) {
    debug_assert_eq!((gains[0] | gains[1]) & LOD_BIAS_GAIN_MASK, 0);
    let bits = sampler_lod_bias_bits(word4);
    gains[0] |= bits & LOD_BIAS_GAIN_MASK;
    gains[1] |= bits >> LOD_BIAS_GAIN_BITS;
}

/// SQ_TEX_4 MIP_MIN_LEVEL (bits 2-5): the most detailed level sampling may use
fn sampler_min_level(word4: u32) -> f32 {
    ((word4 >> 2) & 0xF) as f32
}

/// The largest anisotropy a sampler asks for: SQ_TEX_3 ANISO_FILTER (bits 25-27; a2xx rnndb,
/// sq_tex_aniso_filter: 0 disabled, 1..5 = 1:1, 2:1, 4:1, 8:1, 16:1). 6 is not named there and
/// 7 takes the value from the fetch instruction, which is not read here: both filter without
/// anisotropy.
fn sampler_anisotropy(word3: u32) -> f32 {
    match (word3 >> 25) & 7 {
        level @ 2..=5 => (1 << (level - 1)) as f32,
        _ => 1.0,
    }
}

fn mip_sampling(mip: u32, word4: u32) -> (vk::SamplerMipmapMode, f32, f32) {
    if mip == BASE_MIP_ONLY {
        return (vk::SamplerMipmapMode::NEAREST, 0.0, 0.25);
    }
    let mode = if mip == 0 {
        vk::SamplerMipmapMode::NEAREST
    } else {
        vk::SamplerMipmapMode::LINEAR
    };
    (mode, sampler_min_level(word4), vk::LOD_CLAMP_NONE)
}

fn needs_linear_filter(word: u32) -> bool {
    let mag_or_min_linear = (word >> SAMPLER_FILTER_SHIFT) & 0xf != 0;
    let mip_linear = matches!(mip_filter(word), 1 | 3);
    mag_or_min_linear || mip_linear || sampler_anisotropy(word) > 1.0
}

/// Keep the original filter settings when the view can use them. An inherited linear
/// sampler on a nonfilterable view still has to use nearest to obey Vulkan's format rules.
fn filter_fallback(inherited: u32) -> u32 {
    if needs_linear_filter(inherited) {
        texture_filter_key(inherited)
    } else {
        inherited
    }
}

#[derive(Default)]
pub(crate) struct SamplerCache {
    entries: FastMap<u64, vk::Sampler>,
    linear_views: FastMap<vk::Format, bool>,
    linear_blits: FastMap<vk::Format, bool>,
}

impl SamplerCache {
    pub(crate) fn supports_linear_blit(&mut self, device: &Device, format: vk::Format) -> bool {
        *self.linear_blits.entry(format).or_insert_with(|| {
            // SAFETY: a format property query on this renderer's physical device.
            let properties = unsafe {
                device
                    .instance
                    .get_physical_device_format_properties(device.physical, format)
            };
            properties.optimal_tiling_features.contains(
                vk::FormatFeatureFlags::BLIT_SRC
                    | vk::FormatFeatureFlags::BLIT_DST
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            )
        })
    }

    pub(crate) fn compatible_filter_word(
        &mut self,
        device: &Device,
        format: vk::Format,
        inherited: u32,
        effective: u32,
    ) -> u32 {
        if inherited == effective || !needs_linear_filter(effective) {
            return effective;
        }
        let supports_linear = *self.linear_views.entry(format).or_insert_with(|| {
            // SAFETY: a format property query on this renderer's physical device. All
            // texture, resolve, crop and fallback views use optimally tiled images.
            let properties = unsafe {
                device
                    .instance
                    .get_physical_device_format_properties(device.physical, format)
            };
            let supports_linear = properties
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
            if !supports_linear {
                eprintln!("texture sampler override: {format:?} lacks linear filtering");
            }
            supports_linear
        });
        if supports_linear {
            effective
        } else {
            filter_fallback(inherited)
        }
    }

    /// The sampler of fetch constant `words`: addressing (SQ_TEX_0 CLAMP_X/Y/Z), filters
    /// (SQ_TEX_3 XY_MAG/MIN, MIP), anisotropy (SQ_TEX_3 ANISO_FILTER), the most detailed level
    /// allowed and the LOD bias (SQ_TEX_4 MIP_MIN_LEVEL, LOD_BIAS), border color (SQ_TEX_5);
    /// made once per combination.
    pub(crate) fn get(&mut self, device: &Device, words: &[u32; 6]) -> Result<vk::Sampler, String> {
        let bias = if device.sampler_lod_bias_in_shader.is_some() {
            0
        } else {
            sampler_lod_bias_bits(words[4])
        };
        let key = ((words[0] >> 10) & 0x1FF) as u64
            | (((words[3] >> 19) & 0x1FF) as u64) << 9
            | ((words[5] & 3) as u64) << 18
            | (((words[4] >> 2) & 0xF) as u64) << 20
            | u64::from(bias) << 24;
        if let Some(&sampler) = self.entries.get(&key) {
            return Ok(sampler);
        }
        let address = |clamp: u32| match clamp {
            0 => vk::SamplerAddressMode::REPEAT,
            1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            // Mirror once: mirrored then clamped (MIRROR_CLAMP_TO_EDGE needs an extension)
            3 | 5 | 7 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            6 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        };
        let filter = |bits: u32| match bits {
            0 => vk::Filter::NEAREST,
            _ => vk::Filter::LINEAR,
        };
        let (mag, min, mip) = (
            (words[3] >> 19) & 3,
            (words[3] >> 21) & 3,
            mip_filter(words[3]),
        );
        let border = match words[5] & 3 {
            1 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            2 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        };
        let limit = device.max_lod_bias;
        // A nearest mip selector with LOD <= 0.25 uses level zero while retaining
        // the minification filter on minified samples (VkSamplerCreateInfo description).
        let (mipmap_mode, min_lod, max_lod) = mip_sampling(mip, words[4]);
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter(mag))
            .min_filter(filter(min))
            .mipmap_mode(mipmap_mode)
            .address_mode_u(address((words[0] >> 10) & 7))
            .address_mode_v(address((words[0] >> 13) & 7))
            .address_mode_w(address((words[0] >> 16) & 7))
            .border_color(border)
            .min_lod(min_lod)
            .mip_lod_bias(sampler_lod_bias(bias).clamp(-limit, limit))
            .max_lod(max_lod);
        let anisotropy = sampler_anisotropy(words[3]).min(device.max_anisotropy);
        let info = match anisotropy > 1.0 {
            true => info.anisotropy_enable(true).max_anisotropy(anisotropy),
            false => info,
        };
        // SAFETY: object creation with a valid info; destroyed in Drop
        let sampler =
            unsafe { device.device.create_sampler(&info, None) }.map_err(|e| e.to_string())?;
        self.entries.insert(key, sampler);
        Ok(sampler)
    }

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        for (_, sampler) in self.entries.drain() {
            // SAFETY: the renderer waits for every submission before destroying the cache.
            unsafe { device.destroy_sampler(sampler, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::shader::ucode::Slot;

    fn instruction([mag, min, mip]: [u16; 3], anisotropy: u16) -> Fetch {
        Fetch(Slot(
            u128::from(mag | min << 2 | mip << 4 | anisotropy << 6) << 44,
        ))
    }

    #[test]
    fn sampler_bias_uniform_preserves_all_current_gain_precisions() {
        // 65535 uses all 16 possible significant bits. Test its scaling across the
        // exponent range, along with smaller integers and descriptor-injected ones.
        for exponent in -32..=31 {
            let gain = |range: f32| (range * 2.0f32.powi(exponent)).to_bits();
            let original = [gain(65535.0), gain(32767.0), gain(255.0), 1.0f32.to_bits()];
            for signed in -512i32..=511 {
                let raw_bits = signed as u32 & ((1 << LOD_BIAS_BITS) - 1);
                let mut packed = original;
                pack_sampler_lod_bias(&mut packed, raw_bits << 12 | 0xfff | 0xffc0_0000);
                let restored_bits = (packed[0] & LOD_BIAS_GAIN_MASK)
                    | (packed[1] & LOD_BIAS_GAIN_MASK) << LOD_BIAS_GAIN_BITS;
                assert_eq!(sampler_lod_bias(restored_bits), signed as f32 / 32.0);
                packed[0] &= !LOD_BIAS_GAIN_MASK;
                packed[1] &= !LOD_BIAS_GAIN_MASK;
                assert_eq!(packed, original);
            }
        }
    }

    #[test]
    fn replaces_only_explicit_supported_filters() {
        let original = 0x9803_0d10 | (4 << 25) | (1 << 23) | (1 << 21);
        let sampler = SamplerOverride::from_fetch(instruction([1, 3, 0], 0));
        let actual = sampler.effective_word(original);
        assert_eq!((actual >> 19) & 3, 1);
        assert_eq!((actual >> 21) & 3, (original >> 21) & 3);
        assert_eq!(mip_filter(actual), 0);
        assert_eq!((actual >> 25) & 7, 0);
        assert_eq!(
            actual & !SAMPLER_FILTER_MASK,
            original & !SAMPLER_FILTER_MASK
        );
        assert_eq!(
            SamplerOverride::from_fetch(instruction([2, 3, 3], 6)).effective_word(original),
            original
        );
    }

    #[test]
    fn unsupported_linear_fallback_is_explicit() {
        let base = (BASE_MIP_ONLY << MIP_FILTER_SHIFT) | 0xd10;
        let linear_base = base | (1 << 19) | (1 << 21) | (3 << 25);
        let linear_mips = 0xd10 | (1 << 23);
        assert_eq!(filter_fallback(base), base);
        assert_eq!(filter_fallback(linear_base), base);
        assert_eq!(filter_fallback(linear_mips), 0xd10);
    }

    #[test]
    fn sampler_state_shares_views_except_when_a_mip_chain_is_required() {
        let base = BASE_MIP_ONLY << MIP_FILTER_SHIFT | 0x0d10;
        let point = SamplerOverride::from_fetch(instruction([0, 0, 0], 7));
        let linear = SamplerOverride::from_fetch(instruction([1, 1, 1], 7));
        let base_only = SamplerOverride::from_fetch(instruction([3, 3, 2], 7));
        assert_ne!(
            texture_filter_key(base),
            texture_filter_key(point.image_word(base))
        );
        assert_eq!(
            texture_filter_key(point.image_word(base)),
            texture_filter_key(linear.image_word(base))
        );
        assert_eq!(
            base_only.image_word(point.image_word(base)),
            point.image_word(base)
        );
        assert_eq!(
            mip_filter(base_only.effective_word(point.image_word(base))),
            BASE_MIP_ONLY
        );
        assert_eq!(
            mip_sampling(BASE_MIP_ONLY, 4 << 2),
            (vk::SamplerMipmapMode::NEAREST, 0.0, 0.25)
        );
    }
}
