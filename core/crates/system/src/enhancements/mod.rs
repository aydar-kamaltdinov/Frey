//! Enhancements: where Frey deliberately does better than the console.
//!
//! Everything else in Frey behaves as the console does. An enhancement is a listed, named
//! exception that can be switched off (Android settings, `FREY_ENHANCEMENTS` for the command
//! line) and says in the log whether it was applied. One that changes a game's own code
//! finds the code it changes by its instructions, in whatever game and version has it, and
//! writes nothing when it is not found exactly once.

pub mod powerpc;
mod shader_warmup_retry;

use crate::loader::LoadedImage;
use crate::memory::GuestMemory;
use crate::system_data::SystemData;
use std::sync::Mutex;

/// Env: the enhancements switched on, comma separated ids (`none` or empty: none); without
/// it, and without a host choice, each one's default
const ENV_ENHANCEMENTS: &str = "FREY_ENHANCEMENTS";

/// An enhancement as the settings list it
pub struct Enhancement {
    pub id: &'static str,
    /// The game it applies to (title id); None: every game
    pub title_id: Option<u32>,
    pub name: &'static str,
    pub description: &'static str,
    pub on_by_default: bool,
    /// Applies it to the loaded game: its data block, or why it was not applied
    apply: fn(&LoadedImage, &mut GuestMemory, &mut SystemData) -> Result<u32, String>,
    /// Its counters for the report, from its data block
    summary: fn(&GuestMemory, u32) -> String,
}

/// Every enhancement
pub const ENHANCEMENTS: &[Enhancement] = &[Enhancement {
    id: "shader-warmup-retry",
    title_id: None,
    name: "Complete shader warm-up",
    description: "Shader variants a game failed to prepare because their data was still \
        loading are made once it has loaded, so lighting does not show black squares the \
        first time it is drawn (Far Cry 3; found by the game's code, in any game that has it)",
    on_by_default: true,
    apply: shader_warmup_retry::apply,
    summary: shader_warmup_retry::summary,
}];

/// An enhancement applied to the running game, for its counters in the report
pub struct Applied {
    enhancement: &'static Enhancement,
    /// Its data block in guest memory
    block: u32,
}

impl Applied {
    pub fn summary(&self, memory: &GuestMemory) -> String {
        format!(
            "enhancement {}: {}",
            self.enhancement.id,
            (self.enhancement.summary)(memory, self.block)
        )
    }
}

static CHOSEN: Mutex<Option<Vec<String>>> = Mutex::new(None);

/// The enhancements sessions made from now on apply (ids); None: env FREY_ENHANCEMENTS,
/// else the defaults
pub fn set_enabled(ids: Option<Vec<String>>) {
    *CHOSEN.lock().unwrap_or_else(|p| p.into_inner()) = ids;
}

fn enabled(enhancement: &Enhancement) -> bool {
    let chosen = CHOSEN.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let chosen = chosen.or_else(|| {
        std::env::var(ENV_ENHANCEMENTS).ok().map(|text| {
            text.split(',')
                .map(|id| id.trim().to_string())
                .filter(|id| !id.is_empty())
                .collect()
        })
    });
    match chosen {
        Some(ids) => ids.iter().any(|id| id == enhancement.id),
        None => enhancement.on_by_default,
    }
}

/// Applies the enabled enhancements to the loaded game; log lines say what was done
pub fn apply(
    image: &LoadedImage,
    memory: &mut GuestMemory,
    data: &mut SystemData,
    log: &mut Vec<String>,
) -> Vec<Applied> {
    let mut applied = Vec::new();
    for enhancement in ENHANCEMENTS
        .iter()
        .filter(|e| e.title_id.is_none_or(|title| title == image.title_id))
    {
        if !enabled(enhancement) {
            log.push(format!("enhancement {}: switched off", enhancement.id));
            continue;
        }
        match (enhancement.apply)(image, memory, data) {
            Ok(block) => {
                log.push(format!("enhancement {}: applied", enhancement.id));
                applied.push(Applied { enhancement, block });
            }
            Err(reason) => log.push(format!(
                "enhancement {}: not applied, {reason}",
                enhancement.id
            )),
        }
    }
    applied
}
