// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest shader translation, the cache of compiled variants, and which shaders one draw runs.

use super::*;
use crate::shader_module::{LazyShaderModule, ModuleRecipe};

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
    ) -> Result<u64, String> {
        let mut control = self.control;
        let (key, collisions) = self.shader_variants.resolve(
            (words, words_hash),
            stage,
            interpolants,
            (volumes, cubes),
            &mut control,
            self.frames,
        );
        for _ in 0..collisions {
            self.ignored_note("shader cache key collision (resolved by probing)");
        }
        let status = |result: &Result<Shader, String>| match result {
            Ok(_) => Ok(key),
            Err(reason) => Err(format!("{stage:?} shader: {reason}")),
        };
        if let Some(cached) = self.shaders.get(&key) {
            return status(cached);
        }
        let keep_vertex_spirv = stage == Stage::Vertex && self.libraries.is_some();
        let began = std::time::Instant::now();

        let recipe = ModuleRecipe {
            key,
            decoded: shader::DecodedShader::new(words),
            stage,
            interpolants,
            volumes,
            cubes,
            control,
            device: self.context.device.shader_options(),
            dump_spirv: debug()
                .dump_spirv
                .as_ref()
                .map(|dir| (dir.clone(), words.to_vec())),
            keep_vertex_spirv,
        };
        let result = self.compile_shader(words, words_hash, recipe);
        // What the translation left out, per shader translated
        if let Ok(shader) = &result {
            for what in &shader.translated.notes {
                self.ignored_note(&format!("shader: {what}"));
            }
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
        let outcome = status(&result);
        self.shaders.insert(key, result);
        outcome
    }

    fn compile_shader(
        &mut self,
        words: &[u32],
        words_hash: u64,
        recipe: ModuleRecipe,
    ) -> Result<Shader, String> {
        let stage = recipe.stage;
        let control = recipe.control;
        let kinds = (recipe.volumes, recipe.cubes);
        let device = self.context.vk().clone();
        let show = env_once!("FREY_PS_SHOW_HASH")
            .is_some_and(|prefix| format!("{words_hash:016x}").starts_with(prefix));
        // FREY_VS_CAPTURE=<hash prefix>[,<prefix>...]
        let capture = stage == Stage::Vertex
            && env_once!("FREY_VS_CAPTURE").is_some_and(|prefixes| {
                prefixes
                    .split(',')
                    .any(|prefix| format!("{words_hash:016x}").starts_with(prefix))
            });
        let can_defer = interpreter_mode() == InterpreterMode::Off
            && !show
            && !capture
            && env_once!("FREY_SPIRV_REPLACE").is_none();
        if can_defer {
            match shader::inspect_interface(&recipe.decoded, stage, &control, kinds.0, kinds.1) {
                Ok(Some(translated)) => {
                    self.shader_paths.deferred += 1;
                    let module = LazyShaderModule::deferred(
                        device,
                        recipe,
                        translated.clone(),
                        self.shader_compile_stats.clone(),
                    );
                    return Ok(Shader {
                        vertex_plan: vertex_upload::VertexPlan::new(&translated),
                        translated,
                        module,
                        program: Err("not prepared".into()),
                    });
                }
                Ok(None) => self.shader_paths.not_inspectable += 1,
                Err(reason) => {
                    self.shader_paths.inspection_failed += 1;
                    self.ignored_note(&format!("shader interface inspection failed, translated on the GPU thread: {reason}"));
                }
            }
        } else {
            self.shader_paths.debugging += 1;
        }
        shader::SHOW_THIS.with(|this| this.set(show));
        shader::CAPTURE_THIS.with(|this| this.set(capture));
        let (translated, module) = LazyShaderModule::compile(device, recipe)?;
        let program = if self.interpreter.is_some() && interpreter_mode() != InterpreterMode::Off {
            self.prepare_program(words, stage, &translated, kinds, &control)
        } else {
            Err("not prepared".into())
        };
        Ok(Shader {
            vertex_plan: vertex_upload::VertexPlan::new(&translated),
            translated,
            module,
            program,
        })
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
            )?
        } else {
            vertex
        };
        let tessellated = translated(self, vertex).is_some_and(|(_, tessellated)| tessellated);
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
            )?
        };
        self.log_draw_textures(bus, draw, pixel);
        let exporting = self.exported_records(vertex) + self.exported_records(pixel) != 0;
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
