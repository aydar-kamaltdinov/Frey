// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Live view (env `FREY_LIVE=<port>`; on Android always, through `adb forward`): a small HTTP
//! server on 127.0.0.1 showing chosen guest values as they change while the game runs.
//!
//! - A sampler thread reads the watch list (`watch::Item`: memory words, floats, pointer
//!   paths, GPU registers) every `SAMPLE_INTERVAL` through its own view of guest memory and
//!   records each change (host time, frame, old and new value).
//! - The emulation thread publishes a snapshot (frames, kernel import call counts) at most
//!   every `PUBLISH_INTERVAL` (`publish`).
//! - Endpoints: `/` the page, `/state` JSON, `/changes?since=<id>`, `/history?item=<text>`,
//!   `/watch?add=<text>` / `remove=<text>` / `set=<a;b;c>`, `/clear`, value search
//!   `/scan?kind=<w|h|b|f>&value=<v>` then `/scan?filter=<changed|unchanged|increased|decreased|eq>[&value=<v>]`
//!   (`scan`), controller presses `/press?button=<LEFT,A,…>[&ms=<hold>]` (frey-run applies them
//!   to pad 0 with its `FREY_PRESS` script). curl works as well as the
//!   page (encode `+` in pointer paths as %2B).
//!
//! Reads race the guest as the console's other cores would: a value may be torn mid-update.

pub mod scan;
pub mod watch;

use crate::memory::GuestMemory;
use frey_gpu::fast_hash::FastMap as HashMap;
use frey_gpu::registers::Registers;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use watch::Item;

/// The port the Android app serves on (`adb forward tcp:7360 tcp:7360`)
pub const DEFAULT_PORT: u16 = 7360;

/// How often the sampler reads the watch list, and while it is empty
const SAMPLE_INTERVAL: Duration = Duration::from_millis(20);
const IDLE_INTERVAL: Duration = Duration::from_millis(200);
/// How often the emulation thread hands over a snapshot
const PUBLISH_INTERVAL: Duration = Duration::from_millis(100);
/// Change events kept, and plot points per item
const CHANGES_KEPT: usize = 20_000;
const HISTORY_KEPT: usize = 3_000;
/// How long a `/press` holds its buttons unless `ms` says
const PRESS_HOLD: Duration = Duration::from_millis(150);
/// Gamma curve points sent per channel
const GAMMA_POINTS: u32 = 33;
/// The largest request read
const REQUEST_LIMIT: usize = 16 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(2);

const PAGE: &str = include_str!("page.html");

/// What the emulation thread last published
#[derive(Default)]
struct Snapshot {
    frames: u64,
    guest_seconds: f64,
    imports: Vec<(String, u64)>,
}

struct Value {
    bits: Option<u64>,
    changes: u64,
    last_change: f64,
    history: VecDeque<(f64, f64)>,
}

struct Change {
    id: u64,
    time: f64,
    frame: u64,
    item: String,
    old: String,
    new: String,
}

#[derive(Default)]
struct Shared {
    watches: Vec<Item>,
    values: HashMap<String, Value>,
    changes: VecDeque<Change>,
    next_change: u64,
    snapshot: Snapshot,
    /// Buttons pressed through `/press`, held until the instant
    presses: Vec<(u16, Instant)>,
}

pub struct Live {
    shared: Arc<Mutex<Shared>>,
    last_publish: Instant,
    pub port: u16,
}

impl Live {
    /// Starts the server and the sampler on `memory` (a view of guest memory) and `registers`.
    /// `watches`: the first items, `;`-separated.
    pub fn start(
        port: u16,
        memory: GuestMemory,
        registers: Registers,
        watches: &str,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let shared = Arc::new(Mutex::new(Shared::default()));
        set_watches(&mut lock(&shared), watches);
        let started = Instant::now();
        let server = (shared.clone(), registers.clone(), memory.view());
        std::thread::Builder::new()
            .name("frey-live".into())
            .spawn(move || serve(listener, server.0, server.1, server.2, started))?;
        let sampler = shared.clone();
        std::thread::Builder::new()
            .name("frey-live-sampler".into())
            .spawn(move || sample(sampler, memory, registers, started))?;
        Ok(Self {
            shared,
            last_publish: Instant::now() - PUBLISH_INTERVAL,
            port,
        })
    }

    /// From the emulation thread: the frame count, guest time and import calls (name, calls),
    /// taken at most every `PUBLISH_INTERVAL`
    pub fn publish(
        &mut self,
        frames: u64,
        guest_seconds: f64,
        imports: impl FnOnce() -> Vec<(String, u64)>,
    ) {
        if self.last_publish.elapsed() < PUBLISH_INTERVAL {
            return;
        }
        self.last_publish = Instant::now();
        let imports = imports();
        let mut shared = lock(&self.shared);
        shared.snapshot = Snapshot {
            frames,
            guest_seconds,
            imports,
        };
    }
}

impl Live {
    /// The buttons `/press` holds now (XINPUT bits)
    pub fn held_buttons(&self) -> u16 {
        let now = Instant::now();
        let mut shared = lock(&self.shared);
        shared.presses.retain(|(_, until)| *until > now);
        shared
            .presses
            .iter()
            .fold(0, |buttons, (button, _)| buttons | button)
    }
}

fn lock(shared: &Mutex<Shared>) -> std::sync::MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn set_watches(shared: &mut Shared, list: &str) {
    shared.watches.clear();
    for text in list.split(';').filter(|text| !text.trim().is_empty()) {
        add_watch(shared, text);
    }
}

fn add_watch(shared: &mut Shared, text: &str) -> bool {
    let Some(item) = Item::parse(text) else {
        return false;
    };
    if !shared.watches.iter().any(|watch| watch.text == item.text) {
        shared.watches.push(item);
    }
    true
}

/// The sampler thread
fn sample(shared: Arc<Mutex<Shared>>, memory: GuestMemory, registers: Registers, started: Instant) {
    loop {
        let idle = {
            let mut guard = lock(&shared);
            let shared = &mut *guard;
            let time = started.elapsed().as_secs_f64();
            let frame = shared.snapshot.frames;
            for item in &shared.watches {
                let bits = item.read(&memory, &registers);
                let value = shared.values.entry(item.text.clone()).or_insert(Value {
                    bits,
                    changes: 0,
                    last_change: time,
                    history: VecDeque::new(),
                });
                if value.bits != bits {
                    let show = |bits: Option<u64>| {
                        bits.map_or("unmapped".to_string(), |bits| item.show(bits))
                    };
                    shared.changes.push_back(Change {
                        id: shared.next_change,
                        time,
                        frame,
                        item: item.text.clone(),
                        old: show(value.bits),
                        new: show(bits),
                    });
                    shared.next_change += 1;
                    if shared.changes.len() > CHANGES_KEPT {
                        shared.changes.pop_front();
                    }
                    value.bits = bits;
                    value.changes += 1;
                    value.last_change = time;
                }
                if let Some(bits) = bits {
                    let changed = value
                        .history
                        .back()
                        .is_none_or(|&(_, last)| last != item.number(bits));
                    // Changes, and a point a second while steady so plots keep their time axis
                    let stale = value.history.back().is_none_or(|&(at, _)| time - at >= 1.0);
                    if changed || stale {
                        value.history.push_back((time, item.number(bits)));
                        if value.history.len() > HISTORY_KEPT {
                            value.history.pop_front();
                        }
                    }
                }
            }
            shared.watches.is_empty()
        };
        std::thread::sleep(if idle { IDLE_INTERVAL } else { SAMPLE_INTERVAL });
    }
}

/// What the server thread keeps between requests
struct Server {
    shared: Arc<Mutex<Shared>>,
    registers: Registers,
    memory: GuestMemory,
    scan: Option<scan::Scan>,
    started: Instant,
}

/// The server thread: one request at a time
fn serve(
    listener: TcpListener,
    shared: Arc<Mutex<Shared>>,
    registers: Registers,
    memory: GuestMemory,
    started: Instant,
) {
    let mut server = Server {
        shared,
        registers,
        memory,
        scan: None,
        started,
    };
    for stream in listener.incoming().flatten() {
        let _ = answer(stream, &mut server);
    }
}

fn answer(mut stream: TcpStream, server: &mut Server) -> std::io::Result<()> {
    let (shared, registers, started) = (&*server.shared, &server.registers, server.started);
    stream.set_read_timeout(Some(READ_TIMEOUT))?;
    let mut request = Vec::new();
    let mut buffer = [0u8; 2048];
    while !request.windows(4).any(|window| window == b"\r\n\r\n") && request.len() < REQUEST_LIMIT {
        let read = stream.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        request.extend_from_slice(&buffer[..read]);
    }
    let request = String::from_utf8_lossy(&request);
    let target = request.split_whitespace().nth(1).unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let parameter = |name: &str| {
        query
            .split('&')
            .filter_map(|pair| pair.split_once('='))
            .find(|(key, _)| *key == name)
            .map(|(_, value)| percent_decode(value))
    };
    let (kind, body) = match path {
        "/" => ("text/html; charset=utf-8", PAGE.to_string()),
        "/state" => (
            "application/json",
            state_json(&lock(shared), registers, started),
        ),
        "/changes" => {
            let since = parameter("since")
                .and_then(|text| text.parse().ok())
                .unwrap_or(0);
            ("application/json", changes_json(&lock(shared), since))
        }
        "/history" => {
            let item = parameter("item").unwrap_or_default();
            ("application/json", history_json(&lock(shared), &item))
        }
        "/watch" => {
            let mut guard = lock(shared);
            let mut ok = true;
            if let Some(text) = parameter("add") {
                ok = add_watch(&mut guard, &text);
            }
            if let Some(text) = parameter("remove") {
                guard.watches.retain(|watch| watch.text != text.trim());
                guard.values.remove(text.trim());
            }
            if let Some(list) = parameter("set") {
                set_watches(&mut guard, &list);
            }
            let body = if ok {
                state_json(&guard, registers, started)
            } else {
                "{\"error\":\"bad item\"}".into()
            };
            ("application/json", body)
        }
        "/scan" => ("application/json", scan_answer(server, &parameter)),
        // /writes?start=<hex>&len=<hex>: who writes this range from now on (code sites); without
        // parameters the sites so far
        "/writes" => {
            let hex = |name: &str| {
                parameter(name).and_then(|text| u32::from_str_radix(text.trim(), 16).ok())
            };
            if let (Some(start), Some(length)) = (hex("start"), hex("len")) {
                crate::memory::watched::set_range(start, start.wrapping_add(length));
                server.memory.mark_watched_range();
            }
            let lines: Vec<String> = crate::memory::watched::sites()
                .into_iter()
                .map(|(pc, site)| {
                    format!(
                        "pc {pc:08X} lr {:08X} x{} last {:08X} = {:0width$X}",
                        site.lr,
                        site.count,
                        site.address,
                        site.value,
                        width = site.bytes as usize * 2
                    )
                })
                .collect();
            ("text/plain", lines.join("\n") + "\n")
        }
        // /peek?at=<hex>&words=<n>: memory now, as hex and floats
        "/peek" => {
            let at = parameter("at")
                .and_then(|text| u32::from_str_radix(text.trim(), 16).ok())
                .unwrap_or(0);
            let count: u32 = parameter("words")
                .and_then(|text| text.parse().ok())
                .unwrap_or(16);
            let lines: Vec<String> = (0..count)
                .map(|index| {
                    let address = at.wrapping_add(4 * index);
                    match server.memory.peek_u32(address) {
                        Some(word) => {
                            format!("{address:08X} {word:08X} {:?}", f32::from_bits(word))
                        }
                        None => format!("{address:08X} unmapped"),
                    }
                })
                .collect();
            ("text/plain", lines.join("\n") + "\n")
        }
        "/press" => {
            let names = parameter("button").unwrap_or_default();
            let buttons: Option<Vec<u16>> = names
                .split(',')
                .map(crate::kernel::input::button_named)
                .collect();
            let hold = parameter("ms")
                .and_then(|ms| ms.parse().ok())
                .map_or(PRESS_HOLD, Duration::from_millis);
            let body = match buttons {
                Some(buttons) if !names.is_empty() => {
                    let until = Instant::now() + hold;
                    lock(shared)
                        .presses
                        .extend(buttons.into_iter().map(|button| (button, until)));
                    "{}".to_string()
                }
                _ => "{\"error\":\"unknown button\"}".to_string(),
            };
            ("application/json", body)
        }
        "/clear" => {
            let mut guard = lock(shared);
            guard.changes.clear();
            for value in guard.values.values_mut() {
                value.changes = 0;
                value.history.clear();
            }
            ("application/json", "{}".to_string())
        }
        _ => ("text/plain", "not found".to_string()),
    };
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())
}

fn state_json(shared: &Shared, registers: &Registers, started: Instant) -> String {
    let watches: Vec<String> = shared
        .watches
        .iter()
        .map(|item| {
            let value = shared.values.get(&item.text);
            let bits = value.and_then(|value| value.bits);
            format!(
                "{{\"item\":{},\"label\":{},\"value\":{},\"number\":{},\"changes\":{},\"last_change\":{:.3}}}",
                json_string(&item.text),
                json_string(&item.label),
                json_string(&bits.map_or("unmapped".into(), |bits| item.show(bits))),
                bits.map(|bits| item.number(bits)).filter(|number| number.is_finite()).map_or("null".into(), |n| n.to_string()),
                value.map_or(0, |value| value.changes),
                value.map_or(0.0, |value| value.last_change)
            )
        })
        .collect();
    let imports: Vec<String> = shared
        .snapshot
        .imports
        .iter()
        .map(|(name, calls)| format!("[{},{calls}]", json_string(name)))
        .collect();
    let gamma = registers.display().gamma;
    let channel = |index: usize| {
        let points: Vec<String> = (0..GAMMA_POINTS)
            .map(|point| {
                gamma
                    .output(index, point * 1023 / (GAMMA_POINTS - 1))
                    .to_string()
            })
            .collect();
        format!("[{}]", points.join(","))
    };
    format!(
        "{{\"time\":{:.3},\"frames\":{},\"guest_seconds\":{:.3},\"next_change\":{},\"watches\":[{}],\"imports\":[{}],\"gamma\":{{\"kind\":\"{:?}\",\"writes\":{},\"r\":{},\"g\":{},\"b\":{}}}}}",
        started.elapsed().as_secs_f64(),
        shared.snapshot.frames,
        shared.snapshot.guest_seconds,
        shared.next_change,
        watches.join(","),
        imports.join(","),
        gamma.shown(),
        gamma.generation,
        channel(0),
        channel(1),
        channel(2)
    )
}

/// A new search (`kind` and `value`), a filter (`filter`, `value`), or the state of the last
fn scan_answer(server: &mut Server, parameter: &dyn Fn(&str) -> Option<String>) -> String {
    let value = parameter("value").unwrap_or_default();
    let result = if let Some(kind) = parameter("kind") {
        match scan::Kind::parse(&kind) {
            Some(kind) => {
                scan::Scan::new(&server.memory, kind, &value).map(|scan| server.scan = Some(scan))
            }
            None => Err("kind is w, h, b or f".to_string()),
        }
    } else if let Some(filter) = parameter("filter") {
        match (scan::Filter::parse(&filter), server.scan.as_mut()) {
            (Some(filter), Some(scan)) => scan.filter(&server.memory, filter, &value),
            (None, _) => {
                Err("filter is changed, unchanged, increased, decreased or eq".to_string())
            }
            (_, None) => Err("no search yet".to_string()),
        }
    } else {
        Ok(())
    };
    let error = result
        .err()
        .map_or("null".to_string(), |error| json_string(&error));
    let Some(scan) = &server.scan else {
        return format!("{{\"error\":{error},\"count\":0,\"found\":[]}}");
    };
    let found: Vec<String> = scan
        .listed(&server.memory)
        .iter()
        .map(|found| {
            format!(
                "{{\"address\":\"{:08X}\",\"value\":{},\"watch\":\"{}:{:08X}\"}}",
                found.address,
                json_string(&scan.kind.show(found.bits)),
                scan.kind.prefix(),
                found.address
            )
        })
        .collect();
    format!(
        "{{\"error\":{error},\"count\":{},\"found\":[{}]}}",
        scan.count(),
        found.join(",")
    )
}

fn changes_json(shared: &Shared, since: u64) -> String {
    let changes: Vec<String> = shared
        .changes
        .iter()
        .filter(|change| change.id >= since)
        .map(|change| {
            format!(
                "{{\"id\":{},\"time\":{:.3},\"frame\":{},\"item\":{},\"old\":{},\"new\":{}}}",
                change.id,
                change.time,
                change.frame,
                json_string(&change.item),
                json_string(&change.old),
                json_string(&change.new)
            )
        })
        .collect();
    format!("[{}]", changes.join(","))
}

fn history_json(shared: &Shared, item: &str) -> String {
    let points: Vec<String> = shared
        .values
        .get(item.trim())
        .map(|value| {
            value
                .history
                .iter()
                .filter(|(_, number)| number.is_finite())
                .map(|(time, number)| format!("[{time:.3},{number}]"))
                .collect()
        })
        .unwrap_or_default();
    format!("[{}]", points.join(","))
}

fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            character if (character as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", character as u32))
            }
            character => out.push(character),
        }
    }
    out.push('"');
    out
}

/// `%XX` escapes decoded (a `+` stays a `+`: pointer paths use it)
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let escaped = (bytes[index] == b'%')
            .then(|| text.get(index + 1..index + 3))
            .flatten()
            .and_then(|hex| u8::from_str_radix(hex, 16).ok());
        match escaped {
            Some(byte) => {
                out.push(byte);
                index += 3;
            }
            None => {
                out.push(bytes[index]);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_escapes_and_keeps_plus() {
        assert_eq!(percent_decode("p%3A82B71360+1C%2B4"), "p:82B71360+1C+4");
        assert_eq!(json_string("a\"b\\\n"), "\"a\\\"b\\\\\\u000a\"");
    }
}
