// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Modules (DLLs) the title loads at run time with XexLoadImage: their handles, exports and
//! reference counts. The images stay mapped after XexUnloadImage (titles load them once).

use std::collections::HashMap;

use frey_formats::xex::exports::Exports;

use crate::loader::Import;

pub struct Module {
    /// File name, lowercase (`xmediafacade_default.xex`)
    pub name: String,
    /// The address of the module's LDR_DATA_TABLE_ENTRY in system data
    pub handle: u32,
    pub base: u32,
    pub exports: Exports,
    pub resources: Vec<frey_formats::xex::resources::Resource>,
    pub references: u32,
}

#[derive(Default)]
pub struct Modules {
    pub loaded: Vec<Module>,
    /// Variable imports of the loaded modules and their blocks (shared with later modules)
    pub variables: Vec<(Import, u32)>,
    /// Thunks of modules loaded by the last call, not yet bound to the HLE (`System`)
    pub new_thunks: Vec<(u32, Import)>,
    /// The handle of xam.xex, whose functions the HLE stands for (0 until asked for)
    pub xam_handle: u32,
    /// Explicit XexLoadImage references. The dashboard itself stays resident.
    pub xam_references: u32,
    /// Thunks made for functions of xam.xex a title looked up, by ordinal
    pub xam_thunks: HashMap<u16, u32>,
}

impl Modules {
    pub fn by_name(&self, name: &str) -> Option<&Module> {
        let name = file_name(name);
        self.loaded.iter().find(|module| module.name == name)
    }

    pub fn by_handle(&mut self, handle: u32) -> Option<&mut Module> {
        self.loaded
            .iter_mut()
            .find(|module| module.handle == handle)
    }
}

/// The lowercase file name of a guest path
pub fn file_name(path: &str) -> String {
    path.rsplit(['\\', '/'])
        .next()
        .unwrap_or(path)
        .to_ascii_lowercase()
}
