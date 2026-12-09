// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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
    Ok(Outcome::Return(
        matches!(result, Outcome::Return(code) if code == status::SUCCESS as u64) as u64,
    ))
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

/// NetDll_XNetGetTitleXnAddr / NetDll_XNetGetDebugXnAddr(caller, XNADDR*) →
/// XNET_GET_XNADDR_NONE, the address zeroed: no network, so neither the title's nor the
/// debug address exists
pub fn xnet_get_title_xn_addr(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(1);
    if address != 0 {
        call.memory
            .write_bytes(address, &[0; XNADDR_SIZE as usize])?;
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

/// Socket setup that needs no network (bind, setsockopt, getsockopt, ioctlsocket,
/// getsockname, shutdown) → 0 on a socket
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

/// NetDll_select(caller, count, read, write, except, timeout) → 0: nothing is ready
pub fn select(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// Socket traffic (connect, listen, accept, send, recv, and the WSA forms with overlapped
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
const XNET_CONNECT_STATUS_LOST: u64 = 3;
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

/// NetDll_inet_addr(text) → INADDR_NONE
pub fn inet_addr(call: &mut Call) -> Result<Outcome, Failure> {
    no_network(call, "NetDll_inet_addr", INADDR_NONE)
}

/// XNet calls that set something up (register a key, translate addresses, look up DNS names,
/// connect, QoS lookups and statistics)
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
