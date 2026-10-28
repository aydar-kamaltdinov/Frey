//! The network library of xam.xex (NetDll_*), as a console with no network connection.
//!
//! WSA events are plain manual-reset events (the Windows sockets contract).

use frey_cpu::memory::Memory;

use super::super::xboxkrnl::sync;
use super::super::{status, Call, Failure, Outcome};
use crate::kernel::objects::{ObjectType, EVENT_SIZE};

/// WSACreateEvent() → an event handle: manual reset, not signaled
pub fn wsa_create_event(call: &mut Call) -> Result<Outcome, Failure> {
    let (_, handle) = sync::create(call, EVENT_SIZE, ObjectType::NotificationEvent, 0)?;
    Ok(Outcome::Return(handle as u64))
}

/// WSACloseEvent(handle) → TRUE
pub fn wsa_close_event(call: &mut Call) -> Result<Outcome, Failure> {
    let result = sync::nt_close(call)?;
    Ok(Outcome::Return(matches!(result, Outcome::Return(code) if code == status::SUCCESS as u64) as u64))
}

/// WSAResetEvent(handle) → TRUE
pub fn wsa_reset_event(call: &mut Call) -> Result<Outcome, Failure> {
    sync::nt_clear_event(call)?;
    Ok(Outcome::Return(1))
}

/// Windows sockets version 2.2, as WSAStartup reports it
const WINSOCK_VERSION: u16 = 0x0202;
/// WSADATA: version, highest version, then description and status strings and limits
const WSADATA_SIZE: u32 = 0x190;
/// XNET_GET_XNADDR_NONE: no address (no network)
const XNADDR_NONE: u32 = 1;
/// XNADDR: addresses and ids, all zero without a network
const XNADDR_SIZE: u32 = 0x24;

/// NetDll_XNetStartup(caller, XNetStartupParams*) → 0
pub fn xnet_startup(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("network: started with no connection (XNetStartup)");
    Ok(Outcome::Return(0))
}

/// NetDll_XNetCleanup(caller) / NetDll_WSACleanup(caller) → 0
pub fn net_cleanup(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// NetDll_WSAStartup(caller, version, WSADATA*) → 0, version 2.2
pub fn wsa_startup(call: &mut Call) -> Result<Outcome, Failure> {
    let data = call.argument_u32(2);
    if data != 0 {
        call.memory.write_bytes(data, &[0; WSADATA_SIZE as usize])?;
        // Little-endian WORDs in the Windows layout are written as the console's own words
        call.memory.write_u16(data, WINSOCK_VERSION)?;
        call.memory.write_u16(data + 2, WINSOCK_VERSION)?;
    }
    Ok(Outcome::Return(0))
}

/// NetDll_XNetGetTitleXnAddr(caller, XNADDR*) → XNET_GET_XNADDR_NONE, the address zeroed
pub fn xnet_get_title_xn_addr(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(1);
    if address != 0 {
        call.memory.write_bytes(address, &[0; XNADDR_SIZE as usize])?;
    }
    Ok(Outcome::Return(XNADDR_NONE as u64))
}

/// NetDll_WSAGetLastError() → the last error set (none at first)
pub fn wsa_get_last_error(call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(call.kernel.network_error as u64))
}

/// NetDll_WSASetLastError(error)
pub fn wsa_set_last_error(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.network_error = call.argument_u32(0);
    Ok(Outcome::Return(0))
}

/// NetDll_XNetGetEthernetLinkStatus(caller) -> link flags; 0: no cable (no network here)
pub fn xnet_get_ethernet_link_status(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.note_once("XNetGetEthernetLinkStatus: no link");
    Ok(Outcome::Return(0))
}
