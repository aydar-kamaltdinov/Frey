// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The network library of xam.xex (NetDll_*), as a console with no network connection.
//!
//! WSA events are plain manual-reset events (the Windows sockets contract).

use frey_cpu::memory::Memory;

use super::super::xboxkrnl::sync;
use super::super::{status, Call, Failure, Outcome};
use crate::kernel::objects::{ObjectType, EVENT_SIZE};
use crate::kernel::scheduler::WaitKind;
use crate::kernel::timers::TICKS_PER_MILLISECOND;

/// WSACreateEvent() → an event handle: manual reset, not signaled
pub fn wsa_create_event(call: &mut Call) -> Result<Outcome, Failure> {
    let (_, handle) = sync::create(call, EVENT_SIZE, ObjectType::NotificationEvent, 0)?;
    Ok(Outcome::Return(handle as u64))
}

/// WSACloseEvent(handle) → TRUE
pub fn wsa_close_event(call: &mut Call) -> Result<Outcome, Failure> {
    let result = sync::nt_close(call)?;
    Ok(Outcome::Return(
        matches!(result, Outcome::Return(code) if code == status::SUCCESS as u64) as u64,
    ))
}

/// WSA_INFINITE: a wait without a time-out (winsock2.h)
const WSA_INFINITE: u32 = 0xFFFF_FFFF;
/// WSA_WAIT_FAILED (winsock2.h: WAIT_FAILED)
const WSA_WAIT_FAILED: u64 = 0xFFFF_FFFF;
/// WSA_INVALID_HANDLE (winsock2.h: ERROR_INVALID_HANDLE)
const WSA_INVALID_HANDLE: u32 = 6;

/// NetDll_WSAWaitForMultipleEvents(count, WSAEVENT[], wait all, milliseconds, alertable)
/// (xkelib xam/xamNet.h, no caller argument). Its results are the NT wait's: WSA_WAIT_EVENT_0
/// + index, WSA_WAIT_TIMEOUT (0x102), WSA_WAIT_IO_COMPLETION (0xC0, an APC ran) — winsock2.h
/// defines them as WAIT_OBJECT_0, WAIT_TIMEOUT and WAIT_IO_COMPLETION. A bad handle fails with
/// WSA_INVALID_HANDLE as the last error (Windows Sockets documentation)
pub fn wsa_wait_for_multiple_events(call: &mut Call) -> Result<Outcome, Failure> {
    let (count, list) = (call.argument_u32(0), call.argument_u32(1));
    let wait_all = call.argument_u32(2) != 0;
    let (milliseconds, alertable) = (call.argument_u32(3), call.argument_u32(4));
    if let Some(outcome) = sync::deliver_apc(call, alertable)? {
        return Ok(outcome);
    }
    let mut objects = Vec::new();
    for handle in sync::read_list(call, list, count)? {
        match sync::object(call, handle) {
            Some(object) => objects.push(object),
            None => {
                call.kernel.network_error = WSA_INVALID_HANDLE;
                return Ok(Outcome::Return(WSA_WAIT_FAILED));
            }
        }
    }
    let now = call.kernel.clock.deadline_time();
    let deadline = (milliseconds != WSA_INFINITE)
        .then(|| now + u64::from(milliseconds) * TICKS_PER_MILLISECOND);
    let kind = if wait_all {
        WaitKind::All
    } else {
        WaitKind::Any
    };
    sync::wait_until(call, objects, kind, deadline, now)
}

/// WSASetEvent(handle) → TRUE with the event signaled; FALSE for a bad handle, with
/// WSA_INVALID_HANDLE as the last error (Windows Sockets documentation)
pub fn wsa_set_event(call: &mut Call) -> Result<Outcome, Failure> {
    let result = sync::set_event(call)?;
    let set = matches!(result, Outcome::Return(code) if code == status::SUCCESS as u64);
    if !set {
        call.kernel.network_error = WSA_INVALID_HANDLE;
    }
    Ok(Outcome::Return(set as u64))
}

/// WSAResetEvent(handle) → TRUE
pub fn wsa_reset_event(call: &mut Call) -> Result<Outcome, Failure> {
    sync::nt_clear_event(call)?;
    Ok(Outcome::Return(1))
}

/// Highest Windows Sockets version supported (2.2), written to WSADATA::wHighVersion
const WINSOCK_VERSION: u16 = 0x0202;
/// WSAVERNOTSUPPORTED (winsock2.h): major version 0 is invalid
const WSAVERNOTSUPPORTED: u64 = 10092;
/// WSAEINVAL / WSAEMSGSIZE (winsock2.h)
const WSAEINVAL: u64 = 10022;
const WSAEMSGSIZE: u64 = 10040;
/// WSADATA: version, highest version, then description and status strings and limits
const WSADATA_SIZE: u32 = 0x190;
/// XNET_OPTID_STARTUP_PARAMS (XNetGetOpt option 1) and sizeof(XNetStartupParams)
const XNET_OPTID_STARTUP_PARAMS: u32 = 1;
const XNET_STARTUP_PARAMS_SIZE: usize = 0x0D;
/// XNetStartupParams defaults (XDK documentation): size 13, flags 0, max dgram 8, max stream 32,
/// recv 16K, send 16K, key reg max 8, sec reg max 32, QoS data 64, QoS timeout 2s, retries 3,
/// max send pending 64, timewait 15s
const DEFAULT_XNET_STARTUP_PARAMS: [u8; XNET_STARTUP_PARAMS_SIZE] =
    [0x0D, 0, 8, 32, 16, 16, 8, 32, 64, 2, 3, 64, 15];
/// XNET_GET_XNADDR_NONE: no address (no network)
const XNADDR_NONE: u32 = 1;
/// XNADDR: addresses and ids, all zero without a network
pub(crate) const XNADDR_SIZE: u32 = 0x24;

/// NetDll_XNetStartup(caller, XNetStartupParams*) → 0. Non-zero fields override the defaults
/// so XNetGetOpt(XNET_OPTID_STARTUP_PARAMS) reports back what the title configured (Red Dead
/// Redemption sets cfgKeyRegMax = 12 at 8286DD7C and verifies it via XNetGetOpt at 8286DDBC).
pub fn xnet_startup(call: &mut Call) -> Result<Outcome, Failure> {
    let params = call.argument_u32(1);
    let mut effective = DEFAULT_XNET_STARTUP_PARAMS;
    if params != 0 {
        let count = (call.memory.read_u8(params)? as usize).min(XNET_STARTUP_PARAMS_SIZE);
        if count > 1 {
            effective[1] = call.memory.read_u8(params + 1)?;
        }
        for (index, slot) in effective.iter_mut().enumerate().take(count).skip(2) {
            let value = call.memory.read_u8(params + index as u32)?;
            if value != 0 {
                *slot = value;
            }
        }
    }
    call.kernel.xnet_startup_params = Some(effective);
    call.kernel
        .note_once("network: started with no connection (XNetStartup)");
    Ok(Outcome::Return(0))
}

/// NetDll_XNetGetOpt(caller, opt_id, value*, DWORD* size_inout) → 0 for XNET_OPTID_STARTUP_PARAMS
pub fn xnet_get_opt(call: &mut Call) -> Result<Outcome, Failure> {
    let (opt_id, value, size_inout) = (
        call.argument_u32(1),
        call.argument_u32(2),
        call.argument_u32(3),
    );
    if opt_id == XNET_OPTID_STARTUP_PARAMS {
        if size_inout == 0 {
            return Ok(Outcome::Return(WSAEINVAL));
        }
        let room = call.memory.read_u32(size_inout)? as usize;
        call.memory
            .write_u32(size_inout, XNET_STARTUP_PARAMS_SIZE as u32)?;
        if value == 0 || room < XNET_STARTUP_PARAMS_SIZE {
            return Ok(Outcome::Return(WSAEMSGSIZE));
        }
        let params = call
            .kernel
            .xnet_startup_params
            .unwrap_or(DEFAULT_XNET_STARTUP_PARAMS);
        call.memory.write_bytes(value, &params)?;
        return Ok(Outcome::Return(0));
    }
    no_network(call, "NetDll_XNetGetOpt", WSAENETDOWN as u64)
}

/// NetDll_XNetCleanup(caller) / NetDll_WSACleanup(caller) → 0
pub fn net_cleanup(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// Negotiates WSADATA::wVersion against WinSock 2.2 (`MAKEWORD(major, minor)` keeps major in the
/// low byte and minor in the high byte; Red Dead Redemption passes 0x0002 at 8286DDF4 and checks
/// LOBYTE == 2 && HIBYTE == 0 at 8286DE10..8286DE28).
fn negotiate_winsock_version(requested: u16) -> Option<u16> {
    if requested == 0 {
        return Some(WINSOCK_VERSION);
    }
    let (major, minor) = ((requested & 0xFF) as u8, (requested >> 8) as u8);
    match major {
        0 => None,
        1 => Some(u16::from(major) | (u16::from(minor.min(1)) << 8)),
        2 => Some(2 | (u16::from(minor.min(2)) << 8)),
        _ => Some(WINSOCK_VERSION),
    }
}

/// NetDll_WSAStartup(caller, version, WSADATA*) → 0, negotiating wVersion up to 2.2
pub fn wsa_startup(call: &mut Call) -> Result<Outcome, Failure> {
    let requested = call.argument_u32(1) as u16;
    let data = call.argument_u32(2);
    let Some(version) = negotiate_winsock_version(requested) else {
        return Ok(Outcome::Return(WSAVERNOTSUPPORTED));
    };
    if data != 0 {
        call.memory.write_bytes(data, &[0; WSADATA_SIZE as usize])?;
        call.memory.write_u16(data, version)?;
        call.memory.write_u16(data + 2, WINSOCK_VERSION)?;
    }
    Ok(Outcome::Return(0))
}

/// NetDll_XNetGetTitleXnAddr / NetDll_XNetGetDebugXnAddr(caller, XNADDR*) →
/// XNET_GET_XNADDR_NONE, the address zeroed: no network, so neither the title's nor the
/// debug address exists
pub fn xnet_get_title_xn_addr(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(1);
    Ok(Outcome::Return(offline_address(call.memory, address)?))
}

pub(crate) fn offline_address(
    memory: &mut crate::memory::GuestMemory,
    address: u32,
) -> Result<u64, frey_cpu::memory::MemoryFault> {
    if address != 0 {
        memory.write_bytes(address, &[0; XNADDR_SIZE as usize])?;
    }
    Ok(XNADDR_NONE as u64)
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

/// NetDll_XNetGetBroadcastVersionStatus(caller, BOOL reset) -> DWORD
/// (xkelib xam/xamNet.h, ordinal 76). Offline XNet receives no System
/// Link broadcasts, so the set of version flags is empty even before a
/// reset. Neither argument is an output pointer. Preserve WSA last error.
pub fn xnet_get_broadcast_version_status(_call: &mut Call) -> Result<Outcome, Failure> {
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

/// XNetLogonGetMachineID(QWORD* machine id) → S_OK (0) with this console's machine id (xkelib
/// xam/xamNet.h)
pub fn xnet_logon_get_machine_id(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    call.memory.write_u64(out, MACHINE_ID)?;
    Ok(Outcome::Return(0))
}

/// Winsock as on a console whose cable is out: the network stack works (sockets are made,
/// bound and set up), but nothing goes out or comes in. Forza Horizon 2 makes a UDP socket
/// while setting up its online objects (8322D3B4); refused, it took an error path that closes
/// one object twice and faults
const SOCKET_ERROR: u64 = 0xFFFF_FFFF;
/// WSAENETDOWN: the network is down
const WSAENETDOWN: u32 = 10050;
/// WSAENOTSOCK: not a socket
const WSAENOTSOCK: u32 = 10038;
/// Socket handles start here (as small values like the console's)
const FIRST_SOCKET: u32 = 0x100;

/// NetDll_socket(caller, af, type, protocol) → a socket handle
pub fn socket(call: &mut Call) -> Result<Outcome, Failure> {
    let kernel = &mut call.kernel;
    let handle = kernel.next_socket.max(FIRST_SOCKET);
    kernel.next_socket = handle + 1;
    kernel.sockets.insert(handle);
    kernel.note_once("socket: made, but the network is down (nothing goes out or comes in)");
    Ok(Outcome::Return(handle as u64))
}

/// Socket setup that needs no network (bind, listen, setsockopt, getsockopt, ioctlsocket,
/// getsockname, shutdown) → 0 on a socket. Fight Night Round 4 listens on a TCP socket at
/// start; refused, it removed an object from a list it was never in and faulted (824EA638)
pub fn socket_setup(call: &mut Call) -> Result<Outcome, Failure> {
    let socket = call.argument_u32(1);
    if !call.kernel.sockets.contains(&socket) {
        call.kernel.network_error = WSAENOTSOCK;
        return Ok(Outcome::Return(SOCKET_ERROR));
    }
    Ok(Outcome::Return(0))
}

/// NetDll_closesocket(caller, socket)
pub fn closesocket(call: &mut Call) -> Result<Outcome, Failure> {
    let socket = call.argument_u32(1);
    if !call.kernel.sockets.remove(&socket) {
        call.kernel.network_error = WSAENOTSOCK;
        return Ok(Outcome::Return(SOCKET_ERROR));
    }
    Ok(Outcome::Return(0))
}

/// Winsock select (Microsoft Learn, nf-winsock2-select). No offline
/// socket becomes ready. Only the calling guest waits, in guest time.
pub fn select(call: &mut Call) -> Result<Outcome, Failure> {
    use crate::kernel::scheduler::Wait;
    let sets = [
        call.argument_u32(2),
        call.argument_u32(3),
        call.argument_u32(4),
    ];
    let timeout = call.argument_u32(5);
    let mut any = false;
    for set in sets.into_iter().filter(|&set| set != 0) {
        let count = call.memory.read_u32(set)?;
        if count > 64 {
            call.kernel.network_error = WSAEINVAL as u32;
            return Ok(Outcome::Return(SOCKET_ERROR));
        }
        for i in 1..=count {
            let socket = call.memory.read_u32(set.wrapping_add(i * 4))?;
            if !call.kernel.sockets.contains(&socket) {
                call.kernel.network_error = WSAENOTSOCK;
                return Ok(Outcome::Return(SOCKET_ERROR));
            }
            any = true;
        }
    }
    if !any {
        call.kernel.network_error = WSAEINVAL as u32;
        return Ok(Outcome::Return(SOCKET_ERROR));
    }
    let deadline = if timeout == 0 {
        None
    } else {
        let seconds = call.memory.read_u32(timeout)? as i32;
        let micros = call.memory.read_u32(timeout.wrapping_add(4))?;
        if seconds < 0 || micros >= 1_000_000 {
            call.kernel.network_error = WSAEINVAL as u32;
            return Ok(Outcome::Return(SOCKET_ERROR));
        }
        let ticks = (seconds as u64 * 1_000_000 + micros as u64) * 10;
        if ticks == 0 {
            for set in sets.into_iter().filter(|&set| set != 0) {
                call.memory.write_u32(set, 0)?;
            }
            return Ok(Outcome::Return(0));
        }
        Some(call.kernel.clock.deadline_time().saturating_add(ticks))
    };
    Ok(Outcome::Wait(Wait {
        objects: Vec::new(),
        kind: WaitKind::Select(sets),
        deadline,
    }))
}

/// Socket traffic (connect, accept, send, recv, and the WSA forms with overlapped
/// I/O: WSARecvFrom from Fable II, 82CFAB84) → SOCKET_ERROR, WSAENETDOWN: no network, and
/// nothing pending, so no overlapped completion is owed
pub fn socket_call(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.network_error = WSAENETDOWN;
    Ok(Outcome::Return(SOCKET_ERROR))
}

/// XNetLogonGetTitleID(index) → a title id: the running title's (Fable II passes 9 and stores
/// the result with its session data, 82CFAF70; what the argument selects is unknown)
pub fn xnet_logon_get_title_id(call: &mut Call) -> Result<Outcome, Failure> {
    let index = call.argument_u32(0);
    call.kernel
        .note_once_keyed(crate::kernel::NOTE_LOGON_TITLE_ID | index as u64, || {
            format!("XNetLogonGetTitleID({index}): answered the running title's id")
        });
    Ok(Outcome::Return(call.image.title_id as u64))
}

/// XamLrcLogError(level, ?, HRESULT, text, ...): an error report of the title's online code
/// (Forza Horizon 2 logs its "XTS Transport" failing offline, 82B37CA0); noted per HRESULT
pub fn xam_lrc_log_error(call: &mut Call) -> Result<Outcome, Failure> {
    let result = call.argument_u32(2);
    call.kernel
        .note_once(&format!("XamLrcLogError: HRESULT {result:08X}"));
    Ok(Outcome::Return(0))
}

/// NetDll_XNetRandom(caller, buffer, length) → 0: random bytes (xorshift64 seeded from the
/// clock; titles use them for nonces and ids, nothing secret here)
pub fn xnet_random(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, length) = (call.argument_u32(1), call.argument_u32(2));
    let mut state = call.kernel.clock.system_time() | 1;
    for offset in 0..length {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        call.memory.write_u8(buffer + offset, state as u8)?;
    }
    Ok(Outcome::Return(0))
}

// Secure network (XNet) and the rest of WinSock with no network: titles that made a socket
// (`socket` answers with a handle since Forza Horizon 2) go on to these. Each answer is the
// "network down" one and is noted once as an approximation.

/// XNET_CONNECT_STATUS_LOST (XNetGetConnectStatus): the connection is gone
pub(crate) const XNET_CONNECT_STATUS_LOST: u64 = 3;
/// INADDR_NONE (inet_addr of no address)
const INADDR_NONE: u64 = 0xFFFF_FFFF;

fn no_network(call: &mut Call, name: &str, answer: u64) -> Result<Outcome, Failure> {
    call.kernel
        .note_once(&format!("{name}: no network, answered {answer:#x}"));
    Ok(Outcome::Return(answer))
}

/// NetDll_WSAGetOverlappedResult(caller, socket, overlapped, bytes, wait, flags) → FALSE:
/// nothing was pending (every transfer failed at once)
pub fn wsa_get_overlapped_result(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.network_error = WSAENETDOWN;
    no_network(call, "NetDll_WSAGetOverlappedResult", 0)
}

/// NetDll___WSAFDIsSet(socket, set) → 0: no socket is ever ready (`select` answers 0)
pub fn wsa_fd_is_set(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll___WSAFDIsSet", 0)
}

/// Winsock inet_addr (Microsoft Learn, winsock2.h). Each leading field
/// supplies one octet. The last field occupies all remaining bits.
fn ipv4_number(text: &[u8]) -> Option<u32> {
    if text == b" " {
        return Some(0);
    }
    let text = std::str::from_utf8(text).ok()?;
    let mut fields = text.split('.').peekable();
    let mut address = 0;
    let mut remaining = 32;
    while let Some(field) = fields.next() {
        let (digits, radix) = match field.as_bytes() {
            [b'0', b'x' | b'X', ..] => (&field[2..], 16),
            [b'0', ..] => (field, 8),
            _ => (field, 10),
        };
        if digits.starts_with('+') {
            return None;
        }
        let value = u32::from_str_radix(digits, radix).ok()?;
        if fields.peek().is_none() {
            return (value <= u32::MAX >> (32 - remaining)).then_some(address | value);
        }
        if remaining == 8 || value > 255 {
            return None;
        }
        remaining -= 8;
        address |= value << remaining;
    }
    None
}

/// NetDll_inet_addr(text) takes the string directly in r3, without a
/// caller ID. Parsing is local even on an offline console. Guest words are big-endian.
pub fn inet_addr(call: &mut Call) -> Result<Outcome, Failure> {
    const TEXT_LIMIT: usize = 64;
    let text = call.argument_u32(0);
    if text == 0 {
        return Ok(Outcome::Return(INADDR_NONE));
    }
    let bytes = call.memory.read_c_string(text, TEXT_LIMIT)?;
    if bytes.len() == TEXT_LIMIT {
        return Ok(Outcome::Return(INADDR_NONE));
    }
    let address = ipv4_number(&bytes).map_or(INADDR_NONE, u64::from);
    Ok(Outcome::Return(address))
}

/// NetDll_XNetInAddrToString(caller, IN_ADDR, char* buffer, int length) → 0 (Shadow of Mordor
/// 82C43290): formats the 4-byte IPv4 address in r4 as a NUL-terminated dotted-quad string.
pub fn xnet_in_addr_to_string(call: &mut Call) -> Result<Outcome, Failure> {
    let (addr, buffer, length) = (
        call.argument_u32(1),
        call.argument_u32(2),
        call.argument_u32(3) as usize,
    );
    if buffer != 0 && length != 0 {
        let [a, b, c, d] = addr.to_be_bytes();
        let text = format!("{a}.{b}.{c}.{d}");
        let mut bytes: Vec<u8> = text.bytes().take(length - 1).collect();
        bytes.push(0);
        call.memory.write_bytes(buffer, &bytes)?;
    }
    Ok(Outcome::Return(0))
}

/// XNet calls that set something up (create or register a key, read an option, translate
/// addresses, look up DNS names, connect, QoS lookups of hosts or of a service, statistics)
/// → WSAENETDOWN
pub fn xnet_refused(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(
        call,
        "NetDll_XNet (register, translate, DNS, connect, QoS)",
        WSAENETDOWN as u64,
    )
}

/// XNet calls that undo something (unregister a key or an address, release a DNS lookup) → 0:
/// nothing to undo
pub fn xnet_undone(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll_XNet (unregister)", 0)
}

/// NetDll_XNetSetSystemLinkPort(caller, port) → 0: the port system link games talk on is
/// recorded (Gears of War 3 sets 14000 at start); with no network nothing uses it
pub fn xnet_set_system_link_port(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll_XNetSetSystemLinkPort", 0)
}

/// NetDll_XNetGetConnectStatus(caller, address) → XNET_CONNECT_STATUS_LOST
pub fn xnet_get_connect_status(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(
        call,
        "NetDll_XNetGetConnectStatus",
        XNET_CONNECT_STATUS_LOST,
    )
}

/// XamSessionRefObjByHandle(handle, object*): no sessions exist without the network →
/// STATUS_INVALID_HANDLE, nothing written
pub fn xam_session_ref_obj_by_handle(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(
        call,
        "XamSessionRefObjByHandle",
        crate::hle::status::INVALID_HANDLE as u64,
    )
}

/// NetDll_XnpLogonGetStatus(caller, status_out, flags): NHL Legacy passes a 16-byte buffer in
/// r4 (830DABE8 <- 830D9AA8) and reads a 32-bit status at +4 and 64-bit id at +8; zeroed
/// without an Xbox Live connection
pub(crate) const XNP_LOGON_STATUS_BYTES: usize = 0x10;

pub fn xnp_logon_get_status(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(1);
    clear_logon_status(call.memory, out)?;
    no_network(call, "NetDll_XnpLogonGetStatus", 0)
}

pub(crate) fn clear_logon_status(
    memory: &mut crate::memory::GuestMemory,
    out: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    if out != 0 {
        memory.write_bytes(out, &[0; XNP_LOGON_STATUS_BYTES])?;
    }
    Ok(())
}

// XHttp (xhttp.h, the NetDll_ forms take the caller first) with no network: the library does
// not start, so a title goes on without HTTP. Each answer is noted once as an approximation.

/// NetDll_XHttpStartup(caller, reserved, params) → FALSE: no network to start the library on
pub fn xhttp_startup(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.network_error = WSAENETDOWN;
    no_network(call, "NetDll_XHttpStartup", 0)
}

/// NetDll_XHttpShutdown(caller) → TRUE: nothing was started, nothing is left to stop
pub fn xhttp_shutdown(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll_XHttpShutdown", 1)
}

/// NetDll_XHttpOpen(caller, user agent, access type, proxy, bypass, flags) → NULL: no session
/// without a network
pub fn xhttp_open(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.network_error = WSAENETDOWN;
    no_network(call, "NetDll_XHttpOpen", 0)
}

/// NetDll_XHttpCloseHandle(caller, handle) → FALSE: no XHttp handle is ever made
pub fn xhttp_close_handle(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll_XHttpCloseHandle", 0)
}

// The calls below take a session, connection or request handle, which never exists here
// (XHttpOpen gives none): each fails as its WinHTTP counterpart does on a bad handle, with
// NULL for a handle and FALSE for a BOOL (Windows documentation, WinHttpConnect … WinHttpSetOption)

/// WINHTTP_INVALID_STATUS_CALLBACK (winhttp.h): the callback could not be installed
const XHTTP_INVALID_STATUS_CALLBACK: u64 = 0xFFFF_FFFF;

/// NetDll_XHttpConnect(caller, session, host, port, flags) → NULL
pub fn xhttp_connect(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll_XHttpConnect", 0)
}

/// NetDll_XHttpOpenRequest(caller, connection, verb, object, version, referrer, accept
/// types, flags) → NULL
pub fn xhttp_open_request(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll_XHttpOpenRequest", 0)
}

/// NetDll_XHttpSetStatusCallback(caller, handle, callback, flags, reserved) →
/// WINHTTP_INVALID_STATUS_CALLBACK
pub fn xhttp_set_status_callback(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(
        call,
        "NetDll_XHttpSetStatusCallback",
        XHTTP_INVALID_STATUS_CALLBACK,
    )
}

/// NetDll_XHttpSendRequest, ReceiveResponse, QueryHeaders, ReadData, WriteData, SetOption
/// (caller, handle, …) → FALSE; DoWork too, whose prototype no public source gives (its
/// arguments are not read)
pub fn xhttp_request_call(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll_XHttp request calls", 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::layout::pcr;
    use crate::kernel::objects;
    use crate::kernel::Kernel;
    use crate::memory::GuestMemory;
    use frey_cpu::state::ThreadState;

    const PCR: u32 = 0x4000_0000;
    const THREAD: u32 = 0x4000_1000;
    const EVENTS: u32 = 0x4000_2000;
    const LIST: u32 = 0x4000_3000;

    struct Setup {
        memory: GuestMemory,
        kernel: Kernel,
        handles: Vec<u32>,
    }

    /// Two WSA events (manual-reset), their handles listed at LIST
    fn setup() -> Setup {
        let mut memory = GuestMemory::new();
        memory.map(PCR, 0x10000).unwrap();
        memory.write_u32(PCR + pcr::CURRENT_THREAD, THREAD).unwrap();
        let mut kernel = Kernel::default();
        let mut handles = Vec::new();
        for index in 0..2 {
            let event = EVENTS + index * EVENT_SIZE;
            objects::initialize(&mut memory, event, ObjectType::NotificationEvent, 0).unwrap();
            let handle = kernel.handles.insert(event);
            memory.write_u32(LIST + 4 * index, handle).unwrap();
            handles.push(handle);
        }
        Setup {
            memory,
            kernel,
            handles,
        }
    }

    fn wait(setup: &mut Setup, count: u32, all: u32, milliseconds: u32) -> Outcome {
        let mut state = ThreadState::default();
        state.gpr[13] = PCR.into();
        for (index, value) in [count, LIST, all, milliseconds, 0].into_iter().enumerate() {
            state.gpr[3 + index] = value.into();
        }
        let (mut data, image) = (Default::default(), Default::default());
        wsa_wait_for_multiple_events(&mut Call {
            state: &mut state,
            memory: &mut setup.memory,
            data: &mut data,
            kernel: &mut setup.kernel,
            image: &image,
        })
        .unwrap()
    }

    fn set(setup: &mut Setup, handle: u32) -> Outcome {
        let mut state = ThreadState::default();
        state.gpr[13] = PCR.into();
        state.gpr[3] = handle.into();
        // What a title leaves in the next argument register is not an address to write to
        state.gpr[4] = 0x1234_5678u32.into();
        let (mut data, image) = (Default::default(), Default::default());
        wsa_set_event(&mut Call {
            state: &mut state,
            memory: &mut setup.memory,
            data: &mut data,
            kernel: &mut setup.kernel,
            image: &image,
        })
        .unwrap()
    }

    #[test]
    fn select_obeys_guest_timeval_and_validates_sockets() {
        let mut setup = setup();
        setup.kernel.sockets.insert(FIRST_SOCKET);
        let mut state = ThreadState::default();
        let (mut data, image) = (Default::default(), Default::default());
        let mut call = Call {
            state: &mut state,
            memory: &mut setup.memory,
            data: &mut data,
            kernel: &mut setup.kernel,
            image: &image,
        };
        call.state.gpr[5] = LIST.into();
        call.memory.write_u32(LIST, 1).unwrap();
        call.memory.write_u32(LIST + 4, FIRST_SOCKET).unwrap();
        assert!(matches!(select(&mut call),Ok(Outcome::Wait(w)) if w.deadline.is_none()));
        call.state.gpr[8] = (LIST + 8).into();
        call.memory.write_u32(LIST + 8, 1).unwrap();
        call.memory.write_u32(LIST + 12, 23).unwrap();
        call.kernel.clock.pause();
        let now = call.kernel.clock.system_time();
        assert!(
            matches!(select(&mut call),Ok(Outcome::Wait(w)) if w.deadline==Some(now+10_000_230))
        );
        assert_eq!(call.memory.read_u32(LIST).unwrap(), 1);
        call.memory.write_u32(LIST + 12, 1_000_000).unwrap();
        assert!(matches!(
            select(&mut call),
            Ok(Outcome::Return(SOCKET_ERROR))
        ));
        call.memory.write_u64(LIST + 8, 0).unwrap();
        assert!(matches!(select(&mut call), Ok(Outcome::Return(0))));
        assert_eq!(call.memory.read_u32(LIST).unwrap(), 0);
        call.memory.write_u32(LIST, 1).unwrap();
        call.kernel.sockets.clear();
        assert!(matches!(
            select(&mut call),
            Ok(Outcome::Return(SOCKET_ERROR))
        ));
        assert_eq!(call.kernel.network_error, WSAENOTSOCK);
    }

    #[test]
    fn setting_an_event_ends_the_wait_for_it_and_a_bad_handle_fails() {
        let mut setup = setup();
        let handle = setup.handles[1];
        assert!(matches!(set(&mut setup, handle), Outcome::Return(1)));
        assert!(matches!(wait(&mut setup, 2, 0, 0), Outcome::Return(1)));
        assert!(matches!(set(&mut setup, 0x7777_0000), Outcome::Return(0)));
        assert_eq!(setup.kernel.network_error, WSA_INVALID_HANDLE);
    }

    #[test]
    fn a_wait_for_events_returns_the_index_of_a_signalled_one() {
        let mut setup = setup();
        objects::set_signal_state(&mut setup.memory, EVENTS + EVENT_SIZE, 1).unwrap();
        assert!(matches!(wait(&mut setup, 2, 0, 0), Outcome::Return(1)));
        // Waiting for all: the first event is still clear
        assert!(matches!(
            wait(&mut setup, 2, 1, 0),
            Outcome::Return(code) if code == status::TIMEOUT as u64
        ));
        // Five milliseconds: parked until then
        let before = setup.kernel.clock.deadline_time();
        match wait(&mut setup, 2, 1, 5) {
            Outcome::Wait(wait) => {
                assert!(matches!(wait.kind, WaitKind::All));
                let deadline = wait.deadline.unwrap();
                let after = setup.kernel.clock.deadline_time();
                assert!((before..=after).contains(&(deadline - 5 * TICKS_PER_MILLISECOND)));
            }
            _ => panic!("not a wait"),
        }
        match wait(&mut setup, 1, 0, WSA_INFINITE) {
            Outcome::Wait(wait) => assert_eq!(wait.deadline, None),
            _ => panic!("not a wait"),
        }
    }

    #[test]
    fn xhttp_calls_on_the_handles_that_never_exist_fail_as_winhttp_does() {
        let mut setup = setup();
        for (name, answer) in [
            ("NetDll_XHttpConnect", 0),
            ("NetDll_XHttpOpenRequest", 0),
            (
                "NetDll_XHttpSetStatusCallback",
                XHTTP_INVALID_STATUS_CALLBACK,
            ),
            ("NetDll_XHttpSendRequest", 0),
            ("NetDll_XHttpReceiveResponse", 0),
            ("NetDll_XHttpQueryHeaders", 0),
            ("NetDll_XHttpReadData", 0),
            ("NetDll_XHttpWriteData", 0),
            ("NetDll_XHttpSetOption", 0),
            ("NetDll_XHttpDoWork", 0),
        ] {
            let function = crate::hle::find("xam.xex", name).expect(name);
            let mut state = ThreadState::default();
            let (mut data, image) = (Default::default(), Default::default());
            let outcome = function(&mut Call {
                state: &mut state,
                memory: &mut setup.memory,
                data: &mut data,
                kernel: &mut setup.kernel,
                image: &image,
            });
            assert!(
                matches!(outcome, Ok(Outcome::Return(value)) if value == answer),
                "{name}"
            );
        }
    }

    #[test]
    fn the_logon_machine_id_is_the_consoles() {
        let mut setup = setup();
        let mut state = ThreadState::default();
        state.gpr[3] = LIST.into();
        let (mut data, image) = (Default::default(), Default::default());
        let outcome = xnet_logon_get_machine_id(&mut Call {
            state: &mut state,
            memory: &mut setup.memory,
            data: &mut data,
            kernel: &mut setup.kernel,
            image: &image,
        });
        assert!(matches!(outcome, Ok(Outcome::Return(0))));
        assert_eq!(setup.memory.read_u64(LIST).unwrap(), MACHINE_ID);
    }

    #[test]
    fn xnp_logon_status_zeros_the_output_buffer() {
        let mut setup = setup();
        setup.memory.write_bytes(LIST, &[0xFF; 0x14]).unwrap();
        let mut state = ThreadState::default();
        state.gpr[3] = 1;
        state.gpr[4] = LIST.into();
        state.gpr[5] = 0;
        let (mut data, image) = (Default::default(), Default::default());
        let outcome = xnp_logon_get_status(&mut Call {
            state: &mut state,
            memory: &mut setup.memory,
            data: &mut data,
            kernel: &mut setup.kernel,
            image: &image,
        });
        assert!(matches!(outcome, Ok(Outcome::Return(0))));
        let mut bytes = [0u8; 0x14];
        setup.memory.read(LIST, &mut bytes).unwrap();
        assert_eq!(&bytes[..0x10], &[0u8; 0x10]);
        assert_eq!(&bytes[0x10..], &[0xFFu8; 4]);
    }

    #[test]
    fn a_wait_for_a_closed_event_fails_with_an_invalid_handle() {
        let mut setup = setup();
        let handle = setup.handles[1];
        setup.kernel.handles.close(handle);
        assert!(matches!(
            wait(&mut setup, 2, 0, 0),
            Outcome::Return(WSA_WAIT_FAILED)
        ));
        assert_eq!(setup.kernel.network_error, WSA_INVALID_HANDLE);
    }

    #[test]
    fn offline_broadcast_status_can_be_read_and_reset_without_changing_socket_errors() {
        let name = crate::hle::names::lookup("xam.xex", 0x004C).unwrap();
        let query = crate::hle::find("xam.xex", name).unwrap();
        let mut setup = setup();
        setup.kernel.network_error = WSAENETDOWN;
        let mut call = Call {
            memory: &mut setup.memory,
            kernel: &mut setup.kernel,
            state: &mut ThreadState::default(),
            data: &mut Default::default(),
            image: &Default::default(),
        };
        for reset in [0, 1, 0] {
            call.state.gpr[3..5].copy_from_slice(&[1, reset]);
            assert!(matches!(query(&mut call), Ok(Outcome::Return(0))));
            assert_eq!(call.kernel.network_error, WSAENETDOWN);
        }
    }

    #[test]
    fn xnet_startup_params_round_trip_through_xnet_get_opt() {
        let mut setup = setup();
        let (in_params, out_params, size_ptr) = (LIST, LIST + 0x40, LIST + 0x80);
        setup.memory.write_bytes(in_params, &[0; 0x0D]).unwrap();
        setup.memory.write_u8(in_params, 0x0D).unwrap();
        setup.memory.write_u8(in_params + 1, 0x01).unwrap();
        setup.memory.write_u8(in_params + 6, 0x0C).unwrap();
        let mut state = ThreadState::default();
        state.gpr[3] = 1;
        state.gpr[4] = in_params.into();
        let (mut data, image) = (Default::default(), Default::default());
        assert!(matches!(
            xnet_startup(&mut Call {
                state: &mut state,
                memory: &mut setup.memory,
                data: &mut data,
                kernel: &mut setup.kernel,
                image: &image,
            }),
            Ok(Outcome::Return(0))
        ));

        setup.memory.write_u32(size_ptr, 4).unwrap();
        state.gpr[3] = 1;
        state.gpr[4] = XNET_OPTID_STARTUP_PARAMS.into();
        state.gpr[5] = out_params.into();
        state.gpr[6] = size_ptr.into();
        assert!(matches!(
            xnet_get_opt(&mut Call {
                state: &mut state,
                memory: &mut setup.memory,
                data: &mut data,
                kernel: &mut setup.kernel,
                image: &image,
            }),
            Ok(Outcome::Return(code)) if code == WSAEMSGSIZE
        ));
        assert_eq!(setup.memory.read_u32(size_ptr).unwrap(), 0x0D);

        assert!(matches!(
            xnet_get_opt(&mut Call {
                state: &mut state,
                memory: &mut setup.memory,
                data: &mut data,
                kernel: &mut setup.kernel,
                image: &image,
            }),
            Ok(Outcome::Return(0))
        ));
        assert_eq!(setup.memory.read_u8(out_params).unwrap(), 0x0D);
        assert_eq!(setup.memory.read_u8(out_params + 1).unwrap(), 0x01);
        assert_eq!(setup.memory.read_u8(out_params + 2).unwrap(), 8);
        assert_eq!(setup.memory.read_u8(out_params + 6).unwrap(), 0x0C);
    }

    #[test]
    fn wsa_startup_negotiates_requested_winsock_version() {
        let mut setup = setup();
        for (asked, expected) in [
            (0x0002u16, 0x0002u16),
            (0x0102, 0x0102),
            (0x0202, 0x0202),
            (0x0303, 0x0202),
        ] {
            let mut state = ThreadState::default();
            state.gpr[3] = 1;
            state.gpr[4] = asked.into();
            state.gpr[5] = LIST.into();
            let (mut data, image) = (Default::default(), Default::default());
            assert!(matches!(
                wsa_startup(&mut Call {
                    state: &mut state,
                    memory: &mut setup.memory,
                    data: &mut data,
                    kernel: &mut setup.kernel,
                    image: &image,
                }),
                Ok(Outcome::Return(0))
            ));
            assert_eq!(setup.memory.read_u16(LIST).unwrap(), expected);
            assert_eq!(setup.memory.read_u16(LIST + 2).unwrap(), WINSOCK_VERSION);
        }
        let mut state = ThreadState::default();
        state.gpr[3] = 1;
        state.gpr[4] = 0x0200;
        state.gpr[5] = LIST.into();
        let (mut data, image) = (Default::default(), Default::default());
        assert!(matches!(
            wsa_startup(&mut Call {
                state: &mut state,
                memory: &mut setup.memory,
                data: &mut data,
                kernel: &mut setup.kernel,
                image: &image,
            }),
            Ok(Outcome::Return(code)) if code == WSAVERNOTSUPPORTED
        ));
    }

    #[test]
    fn inet_addr_parses_local_addresses_without_a_network_or_caller_id() {
        let mut setup = setup();
        let mut state = ThreadState::default();
        let (mut data, image) = (Default::default(), Default::default());
        state.gpr[3] = LIST.into();
        setup.memory.write_bytes(LIST, b"127.0.0.1\0").unwrap();
        assert!(matches!(
            inet_addr(&mut Call {
                state: &mut state,
                memory: &mut setup.memory,
                data: &mut data,
                kernel: &mut setup.kernel,
                image: &image,
            }),
            Ok(Outcome::Return(0x7F00_0001))
        ));
    }

    #[test]
    fn inet_addr_checks_the_width_of_each_field() {
        assert_eq!(ipv4_number(b"192.168.1.42"), Some(0xC0A8_012A));
        assert_eq!(ipv4_number(b"127.1"), Some(0x7F00_0001));
        assert_eq!(ipv4_number(b"0177.0.0x1234"), Some(0x7F00_1234));
        assert_eq!(ipv4_number(b"0x80000000"), Some(0x8000_0000));
        for text in [
            "",
            "localhost",
            "1..2",
            "1.2.3.4.5",
            "256.0.0.1",
            "1.2.65536",
            "1.16777216",
            "1.2.3.256",
            "4294967296",
            "+1",
            "0x",
        ] {
            assert_eq!(ipv4_number(text.as_bytes()), None, "{text}");
        }
    }

    #[test]
    fn xnet_in_addr_to_string_formats_dotted_quad() {
        let mut setup = setup();
        let mut state = ThreadState::default();
        state.gpr[3] = 1;
        state.gpr[4] = 0xC0A8_012Au32.into();
        state.gpr[5] = LIST.into();
        state.gpr[6] = 16;
        let (mut data, image) = (Default::default(), Default::default());
        assert!(matches!(
            xnet_in_addr_to_string(&mut Call {
                state: &mut state,
                memory: &mut setup.memory,
                data: &mut data,
                kernel: &mut setup.kernel,
                image: &image,
            }),
            Ok(Outcome::Return(0))
        ));
        assert_eq!(
            setup.memory.read_c_string(LIST, 32).unwrap(),
            b"192.168.1.42"
        );
    }
}
