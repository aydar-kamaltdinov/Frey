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

/// The machine id this console reports (any fixed value; a title only compares them)
const MACHINE_ID: u64 = 0xFA00_0000_1234_5678;

/// NetDll_XNetXnAddrToMachineId(caller, XNADDR*, ULONGLONG* machine id) → 0 with this
/// console's machine id
pub fn xnet_xn_addr_to_machine_id(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(2);
    if out != 0 {
        call.memory.write_u64(out, MACHINE_ID)?;
    }
    Ok(Outcome::Return(0))
}

/// Winsock: no socket is ever made (no network here)
const INVALID_SOCKET: u64 = 0xFFFF_FFFF;
const SOCKET_ERROR: u64 = 0xFFFF_FFFF;
/// WSAENETDOWN: the network is down
const WSAENETDOWN: u32 = 10050;

/// NetDll_socket(caller, af, type, protocol) → INVALID_SOCKET, WSAENETDOWN
pub fn socket(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.note_once("socket: none made (network down)");
    call.kernel.network_error = WSAENETDOWN;
    Ok(Outcome::Return(INVALID_SOCKET))
}

/// Socket calls on a socket that cannot exist (closesocket, bind, setsockopt, connect,
/// listen, send, recv...) → SOCKET_ERROR, WSAENETDOWN
pub fn socket_call(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.network_error = WSAENETDOWN;
    Ok(Outcome::Return(SOCKET_ERROR))
}

/// XNetLogonGetTitleID(index) → a title id: the running title's (Fable II passes 9 and stores
/// the result with its session data, 82CFAF70; what the argument selects is unknown)
pub fn xnet_logon_get_title_id(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    call.kernel.note_once_keyed(
        crate::kernel::NOTE_LOGON_TITLE_ID | index as u64,
        || format!("XNetLogonGetTitleID({index}): answered the running title's id"),
    );
    Ok(Outcome::Return(call.image.title_id as u64))
}
