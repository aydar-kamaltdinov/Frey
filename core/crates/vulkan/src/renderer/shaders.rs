// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest shader translation, the cache of compiled variants, and which shaders one draw runs.

use super::*;

impl VulkanRenderer {
    /// `stage_state`: `clip_disabled` for `Stage::Vertex`, `alpha_to_coverage` for `Stage::Pixel`.
    pub(super) fn shader(
        &mut self,
        words: &[u32],
        words_hash: u64,
        stage: Stage,
        interpolants: u32,
        (volumes, cubes): (u32, u32),
        stage_state: bool,
        control: shader::ControlConstants,
    ) -> Result<u64, String> {
        let (key, control) = self.shader_variant_key(
            words,
            words_hash,
            stage,
            interpolants,
            (volumes, cubes),
            control,
        );
        if !self.shaders.contains_key(&key) {
            let show = env_once!("FREY_PS_SHOW_HASH")
                .is_some_and(|prefix| format!("{words_hash:016x}").starts_with(prefix));
            // FREY_VS_CAPTURE=<hash prefix>[,<prefix>...]
            let capture = env_once!("FREY_VS_CAPTURE").is_some_and(|prefixes| {
                prefixes
                    .split(',')
                    .any(|prefix| format!("{words_hash:016x}").starts_with(prefix))
            });
            let can_defer = interpreter_mode() == InterpreterMode::Off
                && !show
                && !(capture && stage == Stage::Vertex)
                && env_once!("FREY_SPIRV_REPLACE").is_none();
            let keep_vertex_spirv = stage == Stage::Vertex && self.libraries.is_some();
            let began = std::time::Instant::now();
            let deferred = if can_defer {
                Some(shader::inspect_interface(
                    words, stage, &control, volumes, cubes,
                ))
            } else {
                None
            };
            match &deferred {
                Some(Ok(Some(_))) => self.shader_paths.deferred += 1,
                Some(Ok(None)) => self.shader_paths.not_inspectable += 1,
                Some(Err(reason)) => {
                    self.shader_paths.inspection_failed += 1;
                    self.ignored_note(&format!(
                        "shader interface inspection failed, translated on the GPU thread: {reason}"
                    ));
                }
                None => self.shader_paths.debugging += 1,
            }
            let result = match deferred {
                Some(Ok(Some(translated))) => {
                    let module = crate::shader_module::LazyShaderModule::deferred(
                        self.context.vk().clone(),
                        crate::shader_module::ModuleRecipe {
                            key,
                            words: std::sync::Arc::from(words),
                            stage,
                            interpolants,
                            volumes,
                            cubes,
                            control,
                            device: self.context.device.shader_options(),
                            dump_spirv: debug().dump_spirv.clone(),
                            keep_vertex_spirv,
                            interface: translated.clone(),
                        },
                        self.shader_compile_stats.clone(),
                    );
                    Ok(Shader {
                        translated,
                        module,
                        program: Err("not prepared".to_string()),
                    })
                }
                Some(Err(_)) | Some(Ok(None)) | None => {
                    shader::SHOW_THIS.with(|this| this.set(show));
                    shader::CAPTURE_THIS.with(|this| this.set(capture && stage == Stage::Vertex));
                    shader::translate_for_device(
                        words,
                        stage,
                        interpolants,
                        volumes,
                        cubes,
                        &control,
                        self.context.device.shader_options(),
                    )
                    .and_then(|mut translated| {
                        // Measurement (env FREY_SPIRV_REPLACE=<dir>): a module from <key>-<stage>.spv
                        // there (made by spirv-opt from a FREY_DUMP_SPIRV dump) instead of ours
                        if let Some(spirv) = crate::shader_dump::replacement(key, stage) {
                            translated.spirv = spirv;
                        }
                        // Debugging (env FREY_DUMP_SPIRV=<dir>): every module as <key>-<stage>.spv
                        if let Some(directory) = &debug().dump_spirv {
                            let input = crate::shader_dump::ShaderInput {
                                words: words.to_vec(),
                                stage,
                                interpolants,
                                volumes,
                                cubes,
                                control,
                                device: self.context.device.shader_options(),
                            };
                            crate::shader_dump::write(directory, key, &translated.spirv, &input);
                        }
                        // SAFETY: valid SPIR-V (the translator's output)
                        let raw_module = unsafe {
                            self.context.vk().create_shader_module(
                                &vk::ShaderModuleCreateInfo::default().code(&translated.spirv),
                                None,
                            )
                        }
                        .map_err(|e| e.to_string())?;
                        let module = crate::shader_module::LazyShaderModule::ready(
                            self.context.vk().clone(),
                            raw_module,
                            Some(&translated.spirv),
                            keep_vertex_spirv,
                        );
                        translated.spirv = Vec::new();
                        let mut shader = Shader {
                            translated,
                            module,
                            program: Err("not prepared".to_string()),
                        };
                        let wanted = interpreter_mode() != InterpreterMode::Off;
                        if self.interpreter.is_some() && wanted {
                            shader.program = self.prepare_program(
                                words,
                                stage,
                                &shader.translated,
                                (volumes, cubes),
                                &control,
                            );
                        }
                        Ok(shader)
                    })
                }
            };
            // What the translation left out, per shader translated
            let notes = result
                .as_ref()
                .map(|shader| shader.translated.notes.clone())
                .unwrap_or_default();
            for what in notes {
                self.ignored_note(&format!("shader: {what}"));
            }
            let nanos = began.elapsed().as_nanos() as u64;
            self.shader_nanos = (self.shader_nanos.0 + nanos, self.shader_nanos.1.max(nanos));
            if self.shader_words_seen.insert(words_hash) {
                self.shader_translations.0 += 1;
            } else {
                self.shader_translations.1 += 1;
            }
            // With pipeline libraries the shader's part is built now, on a pipeline thread, long
            // before a draw pairs it (`pipeline_library`)
            if let (Some(libraries), Ok(shader)) = (&self.libraries, &result) {
                let (module, tessellated) = (shader.module.clone(), shader.translated.tessellated);
                if stage == Stage::Pixel {
                    let samples = self.current_samples.max(1);
                    let _ = libraries.prebuild_fragment_shader(
                        &self.pipeline_pool,
                        key,
                        module,
                        stage_state,
                        samples,
                    );
                } else {
                    let _ = libraries.prebuild_vertex_shader(
                        &self.pipeline_pool,
                        key,
                        module,
                        stage_state,
                        tessellated,
                    );
                }
            }
            self.shaders.insert(key, result);
        }
        match &self.shaders[&key] {
            Ok(_) => Ok(key),
            Err(reason) => Err(format!("{stage:?} shader: {reason}")),
        }
    }
    pub(super) fn shader_variant_key(
        &mut self,
        words: &[u32],
        words_hash: u64,
        stage: Stage,
        interpolants: u32,
        (volumes, cubes): (u32, u32),
        mut control: shader::ControlConstants,
    ) -> (u64, shader::ControlConstants) {
        let variant = (stage == Stage::Pixel) as u64 | (interpolants as u64) << 1;
        // The bool and loop constants the control flow reads are baked in: they key it too
        let (bools, loops) = self
            .control_used
            .entry(words_hash)
            .or_insert_with(|| shader::control_constants_used(words));
        let mut control_key = 0u64;
        for index in bools.iter() {
            control_key = control_key.rotate_left(5)
                ^ (*index as u64) << 1
                ^ (control.bools[(*index / 32) as usize % 8] >> (index % 32) & 1) as u64;
        }
        for id in loops.iter() {
            control_key = control_key.rotate_left(7)
                ^ (*id as u64) << 32
                ^ control.loops[*id as usize % 32] as u64;
        }
        // float10_targets / unorm_targets are applied dynamically from PIXEL_ALPHA_TEST_VECTOR.zw
        // so pixel shaders share one SPIR-V / GPL part across all render target formats.
        control.float10_targets = 0;
        control.unorm_targets = 0;
        if stage == Stage::Pixel {
            control_key ^= (control.param_gen as u64) << 20;
            control_key ^= (control.depth_export as u64) << 61;
            control_key ^= (control.skip_fixed_alpha_test as u64) << 63;
            control.patch = 0;
            control.capture_position = false;
            control.clip_unbiased_depth = false;
        } else {
            control_key ^= (control.patch as u64) << 40;
            // The captured variant is its own shader (and pipeline): a position written to
            // transform feedback costs every draw of it Turnip's position-only binning shader
            // (the whole shader runs in the binning pass), so only captured draws have it
            control_key ^= (control.capture_position as u64) << 62;
            control_key ^= (control.clip_unbiased_depth as u64) << 60;
            control.param_gen = 0;
            control.depth_export = false;
            control.skip_fixed_alpha_test = false;
        }
        let mut key = words_hash
            ^ variant.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ (volumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cubes as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ control_key.wrapping_mul(0x1656_67B1_9E37_79F9);
        // The folded key only finds the entry; the state decides it is this one
        let mut values = std::mem::take(&mut self.shader_control_values);
        values.clear();
        values.extend(
            bools
                .iter()
                .map(|index| control.bools[(*index / 32) as usize % 8] >> (index % 32) & 1),
        );
        values.extend(loops.iter().map(|id| control.loops[*id as usize % 32]));
        let flags = [
            control.patch,
            control.capture_position as u32,
            control.depth_export as u32,
            control.param_gen,
            control.skip_fixed_alpha_test as u32,
            control.clip_unbiased_depth as u32,
        ];
        loop {
            match self.shader_identity.get(&key) {
                Some(identity)
                    if identity.words_hash == words_hash
                        && identity.variant == variant
                        && identity.kinds == (volumes, cubes)
                        && identity.flags == flags
                        && identity.control == values =>
                {
                    break
                }
                Some(_) => {
                    self.ignored_note("shader cache key collision (resolved by probing)");
                    key = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
                }
                None => {
                    if frey_gpu::renderer::pipeline_trace_enabled() {
                        let at_s = frey_gpu::freeze_journal::seconds();
                        let label = if stage == Stage::Pixel { "ps" } else { "vs" };
                        eprintln!(
                            "pipeline trace shader variant at_s={at_s:.6} renderer_frame={} stage={label} raw={words_hash:016x} key={key:016x}",
                            self.frames,
                        );
                    }
                    // Debugging (env FREY_LOG_SHADER_KEYS=1): what each new shader variant differs by
                    if env_once!("FREY_LOG_SHADER_KEYS").is_some() {
                        eprintln!(
                            "shader key {words_hash:016x} {} interpolants {interpolants} volumes {volumes:x} cubes {cubes:x} flags {flags:?} control {values:?}",
                            if stage == Stage::Pixel { "ps" } else { "vs" }
                        );
                    }
                    self.shader_identity.insert(
                        key,
                        ShaderIdentity {
                            words_hash,
                            variant,
                            kinds: (volumes, cubes),
                            flags,
                            control: values.clone(),
                        },
                    );
                    break;
                }
            }
        }
        self.shader_control_values = values;
        (key, control)
    }

    /// Chooses the vertex and pixel shaders for one draw.
    ///
    /// A tessellated shader that also exports memory is translated again as the CPU grid.
    /// A depth-only draw whose pixel shader exports nothing runs the null pixel shader, so a
    /// leftover alpha-test kill cannot discard the depth, stencil, or occlusion fragment.
    /// Which fetches are volumes or square cubes, read before the pixel shader is translated.
    fn pixel_texture_kinds(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> (u32, u32) {
        let mut kinds = (0u32, 0u32);
        let control = self.control;
        let registers = bus.registers();
        let textures_used = self
            .textures_used
            .entry(draw.pixel_hash)
            .or_insert_with(|| shader::texture_constants_used(draw.pixel_shader));
        for &(constant, cond) in textures_used.iter() {
            if let Some((addr, expected)) = cond {
                if control.bool(addr) != expected {
                    continue;
                }
            }
            let base = reg::FETCH_CONSTANTS + 6 * constant;
            match (registers.get(base + 5) >> 9) & 3 {
                TEXTURE_DIMENSION_3D => kinds.0 |= 1 << constant,
                // A stacked 2D texture of a resolve output is sampled as a volume of its slices
                // (`texture_stacked`); one in memory stays a 2D texture as before
                TEXTURE_DIMENSION_2D
                    if registers.get(base + 1) & TEXTURE_STACKED != 0
                        && self.resolved.contains_key(&frey_gpu::bus::physical_address(
                            registers.get(base + 1) & !0xFFF,
                        )) =>
                {
                    kinds.0 |= 1 << constant
                }
                TEXTURE_DIMENSION_CUBE => {
                    let words: [u32; 6] = std::array::from_fn(|i| registers.get(base + i as u32));
                    if is_square_cube(&words) {
                        kinds.1 |= 1 << constant;
                    }
                }
                _ => {}
            }
        }
        kinds
    }

    /// Debugging (`FREY_LOG_DRAW_TEXTURES`, `FREY_LOG_FRAME_TEXTURES`): each texture that draw
    /// binds, its fetch words, and whether the image is a resolve output or memory.
    fn log_draw_textures(&self, bus: &mut dyn GpuBus, draw: &Draw, pixel: u64) {
        static LOG_TEXTURES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        static LOG_FRAME: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let log_textures = *LOG_TEXTURES.get_or_init(|| {
            std::env::var("FREY_LOG_DRAW_TEXTURES")
                .ok()
                .and_then(|v| v.parse().ok())
        }) == Some(self.draws)
            || *LOG_FRAME.get_or_init(|| {
                std::env::var("FREY_LOG_FRAME_TEXTURES")
                    .ok()
                    .and_then(|v| v.parse().ok())
            }) == Some(self.frames);
        if !log_textures {
            return;
        }
        let (w0, w1) = (
            bus.registers().get(reg::FETCH_CONSTANTS),
            bus.registers().get(reg::FETCH_CONSTANTS + 1),
        );
        let words = ((w1 & 0xFF_FFFC) >> 2).min(64);
        let floats: Vec<f32> = (0..words)
            .map(|i| {
                f32::from_bits(bus.read_physical(frey_gpu::bus::physical_address(w0 & !3) + 4 * i))
            })
            .collect();
        eprintln!(
            "draw {} vertex constant 0 {w0:08X} {w1:08X}: {floats:?}",
            self.draws
        );
        eprintln!(
            "draw {} vs {:08x} ps {:08x} surface {:08X} color {:08X}",
            self.draws,
            draw.vertex_hash >> 32,
            draw.pixel_hash >> 32,
            bus.registers().get(reg::RB_SURFACE_INFO),
            bus.registers().get(reg::RB_COLOR_INFO)
        );
        let textures: &[u32] = match &self.shaders[&pixel] {
            Ok(shader) => &shader.translated.textures,
            Err(_) => &[],
        };
        for &constant in textures {
            let words: [u32; 6] = std::array::from_fn(|i| {
                bus.registers()
                    .get(reg::FETCH_CONSTANTS + 6 * constant + i as u32)
            });
            let address = words[1] & 0xFFFF_F000;
            let width = (words[2] & 0x1FFF) + 1;
            let height = ((words[2] >> 13) & 0x1FFF) + 1;
            let source = match self.resolved.get(&address) {
                Some(output) => format!(
                    "the resolve output there ({}x{} {:?})",
                    output.image.width, output.image.height, output.image.format
                ),
                None => match self.resolved.iter().find(|(&base, r)| {
                    address > base && address < base + r.image.width * r.image.height * 4
                }) {
                    Some((&base, r)) => format!(
                        "memory, inside the resolve output {base:08X} ({}x{})",
                        r.image.width, r.image.height
                    ),
                    None => "memory (no resolve output there)".to_string(),
                },
            };
            eprintln!(
                "draw {} t{constant}: {address:08X} {width}x{height} format {} words {words:08X?}: from {source}",
                self.draws,
                words[1] & 0x3F
            );
        }
        let mut constant = |index: u32| -> Vec<f32> {
            (0..4)
                .map(|component| {
                    f32::from_bits(bus.registers().get(
                        reg::FLOAT_CONSTANTS + shader::STAGE_CONSTANTS * 4 + index * 4 + component,
                    ))
                })
                .collect()
        };
        let (c0, c31, c255) = (constant(0), constant(31), constant(255));
        eprintln!(
            "draw {} pixel constants c0 {c0:?} c31 {c31:?} c255 {c255:?}",
            self.draws
        );
    }

    pub(super) fn prepare_draw_shaders(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        stages: &mut DrawStages,
        clip_disabled: bool,
        alpha_to_coverage: bool,
    ) -> Result<DrawShaders, String> {
        let vertex = match self.shader(
            draw.vertex_shader,
            draw.vertex_hash,
            Stage::Vertex,
            0,
            (0, 0),
            clip_disabled,
            self.control,
        ) {
            Ok(vertex) => vertex,
            Err(reason) => {
                // Debugging (env FREY_LOG_MEMEXPORT): the raw float constants of memory-export
                // vertex shaders' first draws
                static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if reason.contains("export 32")
                    && debug().log_memexport
                    && SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6
                {
                    let r = bus.registers();
                    let raw = |c: u32| -> Vec<u32> {
                        (0..4)
                            .map(|i| r.get(reg::FLOAT_CONSTANTS + 4 * c + i))
                            .collect()
                    };
                    eprintln!(
                        "memexport vs {:016x} count {} C8 {:08X?} C9 {:08X?} C47 {:08X?}",
                        draw.vertex_hash,
                        draw.count(),
                        raw(8),
                        raw(9),
                        raw(47)
                    );
                }
                return Err(reason);
            }
        };
        stages.mark(DrawStage::VertexShader);
        let translated = |renderer: &Self, vertex: u64| {
            renderer.shaders[&vertex]
                .as_ref()
                .ok()
                .map(|shader| (shader.translated.memexport, shader.translated.tessellated))
        };
        // A tessellated patch shader exporting memory has no vertex index to export by: it
        // is translated as the CPU-grid vertex shader instead
        let vertex = if translated(self, vertex) == Some((true, true)) {
            self.control.patch &= !shader::PATCH_HARDWARE;
            self.shader(
                draw.vertex_shader,
                draw.vertex_hash,
                Stage::Vertex,
                0,
                (0, 0),
                clip_disabled,
                self.control,
            )?
        } else {
            vertex
        };
        let tessellated = translated(self, vertex).is_some_and(|(_, tessellated)| tessellated);
        let exporting = self.shaders[&vertex]
            .as_ref()
            .is_ok_and(|shader| shader.translated.memexport);
        stages.mark(DrawStage::Exporting);
        let interpolants = self.shaders[&vertex]
            .as_ref()
            .expect("ok")
            .translated
            .interpolants;
        // Depth-only draws with PS_EXPORT_MODE == 0 correspond to D3D9 SetPixelShader(NULL):
        // the command stream leaves the previous draw's pixel shader loaded, which may contain
        // alpha-test KILL instructions that would otherwise discard opaque depth/stencil/occlusion
        // fragments (e.g. Gears of War 3 shadow-map, stencil-mask, and Z-prepass draws).
        let null_pixel = self.depth_only
            && bus.registers().get(frey_gpu::registers::SQ_PROGRAM_CNTL) & PS_EXPORT_MODE_MASK == 0;
        let pixel = if null_pixel {
            self.control.param_gen = 0;
            self.shader(
                &shader::NULL_PIXEL_SHADER,
                self.null_pixel_hash,
                Stage::Pixel,
                0,
                (0, 0),
                alpha_to_coverage,
                self.control,
            )?
        } else {
            // Cube and volume fetches are known before translation, so the pixel shader is
            // not compiled once at (0, 0) and thrown away.
            let kinds = self.pixel_texture_kinds(bus, draw);
            self.shader(
                draw.pixel_shader,
                draw.pixel_hash,
                Stage::Pixel,
                interpolants,
                kinds,
                alpha_to_coverage,
                self.control,
            )?
        };
        self.log_draw_textures(bus, draw, pixel);
        stages.mark(DrawStage::PixelShader);
        Ok(DrawShaders {
            vertex,
            pixel,
            tessellated,
            exporting,
            null_pixel,
        })
    }

    /// `FREY_LOG_DRAW_STATE` and `FREY_LOG_THREE_TEXTURE_DRAW`: distinct raster state, and the
    /// first three-texture draw's constants.
    pub(super) fn note_draw_shaders(&mut self, bus: &mut dyn GpuBus, draw: &Draw, pixel: u64) {
        // Debugging (env FREY_LOG_DRAW_STATE): each distinct raster/depth state with its shaders
        if debug().log_draw_state {
            // As the shader dump names
            let dump_hash = |words: &[u32]| {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                words.to_vec().hash(&mut hasher);
                hasher.finish()
            };
            let r = bus.registers();
            let line = format!(
                "draw state: vs {:016x} ps {:016x} const vs {:08X} ps {:08X} colorcontrol {:08X} alpharef {} blend {:08X} color {:08X} rt-regs {:08X?} mask {:08X} mode {:08X} depth {:08X} offset front {} {} back {} {}",
                dump_hash(draw.vertex_shader),
                dump_hash(draw.pixel_shader),
                r.get(reg::SQ_VS_CONST),
                r.get(reg::SQ_PS_CONST),
                r.get(reg::RB_COLORCONTROL),
                f32::from_bits(r.get(reg::RB_ALPHA_REF)),
                r.get(reg::RB_BLEND_CONTROL),
                r.get(reg::RB_COLOR_INFO),
                (0x2000..0x2010).map(|i| r.get(i)).collect::<Vec<_>>(),
                r.get(reg::RB_COLOR_MASK),
                r.get(reg::PA_SU_SC_MODE_CNTL),
                r.get(reg::RB_DEPTHCONTROL),
                f32::from_bits(r.get(reg::PA_SU_POLY_OFFSET_FRONT_SCALE)),
                f32::from_bits(r.get(reg::PA_SU_POLY_OFFSET_FRONT_OFFSET)),
                f32::from_bits(r.get(reg::PA_SU_POLY_OFFSET_BACK_SCALE)),
                f32::from_bits(r.get(reg::PA_SU_POLY_OFFSET_BACK_OFFSET)),
            );
            let mut line = line;
            if let Some(Ok(shader)) = self.shaders.get(&pixel) {
                for &texture in &shader.translated.textures {
                    let words: [u32; 6] = std::array::from_fn(|i| {
                        r.get(reg::FETCH_CONSTANTS + 6 * texture + i as u32)
                    });
                    let f = FetchConstant::decode(&words);
                    line += &format!(
                        " | t{texture} fmt {} {}x{} dim {} {:08X?}",
                        f.format,
                        f.width,
                        f.height,
                        (words[5] >> 9) & 3,
                        words
                    );
                }
            }
            if !self.log.contains(&line) {
                self.log.push(line);
            }
        }
        // Debugging (env FREY_LOG_THREE_TEXTURE_DRAW): the pixel constants C240-C255 and the
        // fetch constants of the first draw whose pixel shader samples three textures
        if debug().log_three_texture_draw
            && !self
                .log
                .iter()
                .any(|line| line.starts_with("three-texture"))
        {
            let textures = self.shaders[&pixel]
                .as_ref()
                .map(|shader| shader.translated.textures.clone())
                .unwrap_or_default();
            if textures.len() == 3 {
                let mut line = format!(
                    "three-texture draw, textures {textures:?}, blend {:08X} colorcontrol {:08X} mask {:X}",
                    bus.registers().get(reg::RB_BLEND_CONTROL),
                    bus.registers().get(reg::RB_COLORCONTROL),
                    bus.registers().get(reg::RB_COLOR_MASK)
                );
                for constant in (0..4u32).chain(240..256) {
                    let base = reg::FLOAT_CONSTANTS + 4 * (256 + constant);
                    let value: Vec<f32> = (0..4)
                        .map(|i| f32::from_bits(bus.registers().get(base + i)))
                        .collect();
                    line += &format!("\n  C{constant} = {value:?}");
                }
                for &texture in &textures {
                    let base = reg::FETCH_CONSTANTS + 6 * texture;
                    let words: Vec<String> = (0..6)
                        .map(|i| format!("{:08X}", bus.registers().get(base + i)))
                        .collect();
                    line += &format!("\n  t{texture} {}", words.join(" "));
                }
                self.log.push(line);
            }
        }
    }
}
