//! XMA decoder functions of xboxkrnl.exe (see `kernel::audio`; silent until the audio stage).
//! Signatures are inferred from call sites, each noted.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::audio::{XmaContext, CONTEXT_SIZE};
use crate::memory::map::PHYSICAL_64K_BASE;

/// XMACreateContext(XMA_CONTEXT** out) → NTSTATUS (NFS 825E07E8: r3 = address of the slot)
pub fn xma_create_context(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    let Some(physical) =
        call.memory
            .allocate_physical_range(CONTEXT_SIZE, CONTEXT_SIZE, 0, u32::MAX)
    else {
        return Ok(Outcome::Return(status::NO_MEMORY as u64));
    };
    let context = PHYSICAL_64K_BASE | physical;
    call.kernel
        .audio
        .contexts
        .insert(context, XmaContext::default());
    call.memory.write_u32(out, context)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XMAReleaseContext(XMA_CONTEXT*)
pub fn xma_release_context(call: &mut Call) -> Result<Outcome, Failure> {
    let context = call.argument_u32(0);
    call.kernel.audio.contexts.remove(&context);
    Ok(Outcome::Return(0))
}

fn set_enabled(call: &mut Call, enabled: bool) -> Result<Outcome, Failure> {
    let context = call.argument_u32(0);
    if let Some(state) = call.kernel.audio.contexts.get_mut(&context) {
        state.enabled = enabled;
    }
    Ok(Outcome::Return(0))
}

/// XMAEnableContext(XMA_CONTEXT*)
pub fn xma_enable_context(call: &mut Call) -> Result<Outcome, Failure> {
    set_enabled(call, true)
}

/// XMADisableContext(XMA_CONTEXT*, BOOL wait) (NFS 825E083C: r4 = 1, 825E09A4: r4 = 0).
/// Nothing is in flight while decoding is silent, so waiting returns at once.
pub fn xma_disable_context(call: &mut Call) -> Result<Outcome, Failure> {
    set_enabled(call, false)
}

/// XMABlockWhileInUse(XMA_CONTEXT*): the silent decoder never holds a context
pub fn xma_block_while_in_use(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}
