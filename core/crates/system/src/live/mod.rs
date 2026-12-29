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

use crate::loader::Import;
use crate::memory::GuestMemory;
use frey_gpu::fast_hash::FastMap as HashMap;
use frey_gpu::registers::Registers;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use watch::Item;

/// The view is served to this host only
const LOOPBACK: Ipv4Addr = Ipv4Addr::LOCALHOST;
/// The port the Android app serves on (`adb forward tcp:7360 tcp:7360`)
pub const DEFAULT_PORT: u16 = 7360;

/// How often the sampler reads a nonempty watch list
const SAMPLE_INTERVAL: Duration = Duration::from_millis(20);
/// How often the emulation thread hands over a snapshot
const PUBLISH_INTERVAL: Duration = Duration::from_millis(100);
/// Change events kept, and plot points per item
const CHANGES_KEPT: usize = 20_000;
const HISTORY_KEPT: usize = 3_000;
/// Stick pushes `/press` takes by name, held as bits from `STICK_FIRST` on (frey-run turns
/// them into full pushes of the left and right sticks: its `STICK_PUSH`)
pub const STICK_NAMES: [&str; 8] = [
    "LSUP", "LSDOWN", "LSLEFT", "LSRIGHT", "RSUP", "RSDOWN", "RSLEFT", "RSRIGHT",
];
pub const STICK_FIRST: u32 = 18;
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

impl Snapshot {
    /// Thunks are only appended within an executable. Keep the names by
    /// slot and copy only counters once a slot has been called.
    fn update_imports<'a>(&mut self, imports: impl Iterator<Item = (&'a Import, u64)>) {
        for (i, (import, calls)) in imports.enumerate() {
            if i == self.imports.len() {
                self.imports.push((String::new(), 0));
            }
            let (name, count) = &mut self.imports[i];
            if calls != 0 && name.is_empty() {
                *name = import.display_name();
            }
            *count = calls;
        }
    }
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
    presses: Vec<(u32, Instant)>,
    /// Set when the view is dropped: both threads end
    stopped: bool,
}

/// What the emulation thread and the view's two threads share
#[derive(Default)]
struct State {
    shared: Mutex<Shared>,
    /// Wake a parked sampler on the first watch or on shutdown.
    sampler: Condvar,
    #[cfg(test)]
    sampled: Condvar,
}

impl State {
    fn lock(&self) -> MutexGuard<'_, Shared> {
        self.shared
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

pub struct Live {
    state: Arc<State>,
    /// The server and the sampler, joined when the view is dropped
    threads: Vec<JoinHandle<()>>,
    last_publish: Instant,
    /// The port served (the one the system gave when asked for port 0)
    pub port: u16,
}

impl Drop for Live {
    /// Ends both threads and waits for them: they hold the listening port and views of guest
    /// memory, and the process's next session needs both free.
    fn drop(&mut self) {
        self.state.lock().stopped = true;
        self.state.sampler.notify_one();
        // The server waits in accept(): a connection to its own port makes it see `stopped`
        if let Err(error) = TcpStream::connect((LOOPBACK, self.port)) {
            eprintln!(
                "live: port {} not reached ({error}): its server thread is left waiting",
                self.port
            );
            return;
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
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
        let listener = TcpListener::bind((LOOPBACK, port))?;
        let port = listener.local_addr()?.port();
        let state = Arc::new(State::default());
        set_watches(&mut state.lock(), watches);
        let started = Instant::now();
        let server = Server {
            state: state.clone(),
            registers: registers.clone(),
            memory: memory.view(),
            scan: None,
            started,
        };
        // From here a failure drops `live`, which ends the threads started so far
        let mut live = Self {
            state: state.clone(),
            threads: Vec::new(),
            last_publish: Instant::now() - PUBLISH_INTERVAL,
            port,
        };
        live.threads.push(
            std::thread::Builder::new()
                .name("frey-live".into())
                .spawn(move || serve(listener, server))?,
        );
        live.threads.push(
            std::thread::Builder::new()
                .name("frey-live-sampler".into())
                .spawn(move || sample(state, memory, registers, started))?,
        );
        Ok(live)
    }

    /// From the emulation thread: the frame count, guest time and import calls (name, calls),
    /// taken at most every `PUBLISH_INTERVAL`
    pub fn publish<'a>(
        &mut self,
        frames: u64,
        guest_seconds: f64,
        imports: impl Iterator<Item = (&'a Import, u64)>,
    ) {
        if self.last_publish.elapsed() < PUBLISH_INTERVAL {
            return;
        }
        // The caller may hold the kernel lock. Never wait for watch reads
        // or a client formatting JSON. A later pass will retry publication.
        let mut shared = match self.state.shared.try_lock() {
            Ok(shared) => shared,
            Err(std::sync::TryLockError::WouldBlock) => return,
            Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
        };
        self.last_publish = Instant::now();
        shared.snapshot.frames = frames;
        shared.snapshot.guest_seconds = guest_seconds;
        shared.snapshot.update_imports(imports);
    }

    /// The buttons `/press` holds now: XINPUT bits, and the stick pushes of `STICK_NAMES`
    /// from bit `STICK_FIRST` on (as frey-run's `FREY_PRESS` script)
    pub fn held_buttons(&self) -> u32 {
        let now = Instant::now();
        let mut shared = self.state.lock();
        shared.presses.retain(|(_, until)| *until > now);
        shared
            .presses
            .iter()
            .fold(0, |buttons, (button, _)| buttons | button)
    }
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

/// The sampler thread: reads the watch list every `SAMPLE_INTERVAL` until the view is dropped.
/// It sleeps with the lock released.
fn sample(state: Arc<State>, memory: GuestMemory, registers: Registers, started: Instant) {
    let mut shared = state.lock();
    loop {
        shared = state
            .sampler
            .wait_while(shared, |s| !s.stopped && s.watches.is_empty())
            .unwrap_or_else(|poison| poison.into_inner());
        if shared.stopped {
            break;
        }
        read_watches(
            &mut shared,
            &memory,
            &registers,
            started.elapsed().as_secs_f64(),
        );
        #[cfg(test)]
        state.sampled.notify_one();
        shared = state
            .sampler
            .wait_timeout_while(shared, SAMPLE_INTERVAL, |s| {
                !s.stopped && !s.watches.is_empty()
            })
            .unwrap_or_else(|poison| poison.into_inner())
            .0;
    }
}

/// Reads every watched item at host `time` (seconds since the start): a change of its bits is
/// recorded, and its number goes to the item's plot
fn read_watches(shared: &mut Shared, memory: &GuestMemory, registers: &Registers, time: f64) {
    let frame = shared.snapshot.frames;
    for item in &shared.watches {
        let bits = item.read(memory, registers);
        let value = shared.values.entry(item.text.clone()).or_insert(Value {
            bits,
            changes: 0,
            last_change: time,
            history: VecDeque::new(),
        });
        if value.bits != bits {
            let show = |bits: Option<u64>| bits.map_or("unmapped".to_string(), |b| item.show(b));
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
            value.plot(time, item.number(bits));
        }
    }
}

impl Value {
    /// Adds a plot point when the number changed, and one a second while it is steady so
    /// plots keep their time axis
    fn plot(&mut self, time: f64, number: f64) {
        let last = self.history.back();
        let changed = last.is_none_or(|&(_, before)| before != number);
        let stale = last.is_none_or(|&(at, _)| time - at >= 1.0);
        if !(changed || stale) {
            return;
        }
        self.history.push_back((time, number));
        if self.history.len() > HISTORY_KEPT {
            self.history.pop_front();
        }
    }
}

/// What the server thread keeps between requests
struct Server {
    state: Arc<State>,
    registers: Registers,
    memory: GuestMemory,
    scan: Option<scan::Scan>,
    started: Instant,
}

/// The server thread: one request at a time, until the view is dropped (`Live::drop` makes
/// the last connection itself)
fn serve(listener: TcpListener, mut server: Server) {
    for stream in listener.incoming() {
        if server.state.lock().stopped {
            return;
        }
        if let Ok(stream) = stream {
            let _ = answer(stream, &mut server);
        }
    }
}

fn answer(mut stream: TcpStream, server: &mut Server) -> std::io::Result<()> {
    let (state, registers, started) = (&*server.state, &server.registers, server.started);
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
            state_json(&state.lock(), registers, started),
        ),
        "/changes" => {
            let since = parameter("since")
                .and_then(|text| text.parse().ok())
                .unwrap_or(0);
            ("application/json", changes_json(&state.lock(), since))
        }
        "/history" => {
            let item = parameter("item").unwrap_or_default();
            ("application/json", history_json(&state.lock(), &item))
        }
        "/watch" => {
            let mut guard = state.lock();
            let was_empty = guard.watches.is_empty();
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
            if was_empty && !guard.watches.is_empty() {
                state.sampler.notify_one();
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
            let buttons: Option<Vec<u32>> = names
                .split(',')
                .map(|name| {
                    let upper = name.to_ascii_uppercase();
                    STICK_NAMES
                        .iter()
                        .position(|stick| *stick == upper)
                        .map(|index| 1 << (STICK_FIRST + index as u32))
                        .or_else(|| crate::kernel::input::button_named(name).map(u32::from))
                })
                .collect();
            let hold = parameter("ms")
                .and_then(|ms| ms.parse().ok())
                .map_or(PRESS_HOLD, Duration::from_millis);
            let body = match buttons {
                Some(buttons) if !names.is_empty() => {
                    let until = Instant::now() + hold;
                    state
                        .lock()
                        .presses
                        .extend(buttons.into_iter().map(|button| (button, until)));
                    "{}".to_string()
                }
                _ => "{\"error\":\"unknown button\"}".to_string(),
            };
            ("application/json", body)
        }
        "/clear" => {
            let mut guard = state.lock();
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
        .filter(|(_, calls)| *calls > 0)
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

    #[test]
    fn publishing_skips_busy_readers_and_reuses_names_as_modules_load() {
        let mut live = Live {
            state: Arc::default(),
            threads: Vec::new(),
            last_publish: Instant::now() - PUBLISH_INTERVAL,
            port: 0,
        };
        let import = Import {
            library: "test".into(),
            ordinal: 1,
            name: Some("First"),
        };
        let state = live.state.clone();
        {
            let busy = state.lock();
            live.publish(1, 0.1, [(&import, 1)].into_iter());
            assert_eq!(busy.snapshot.frames, 0);
        }
        live.publish(2, 0.2, [(&import, 2)].into_iter());
        let name = state.lock().snapshot.imports[0].0.as_ptr();
        let other = Import {
            ordinal: 2,
            name: None,
            library: "next".into(),
        };
        live.last_publish -= PUBLISH_INTERVAL;
        live.publish(3, 0.3, [(&import, 3), (&other, 0)].into_iter());
        {
            let shared = state.lock();
            assert_eq!(shared.snapshot.imports[0].0.as_ptr(), name);
            assert_eq!(shared.snapshot.imports[0].1, 3);
            let json = state_json(&shared, &Registers::default(), Instant::now());
            assert!(json.contains(r#""imports":[["First",3]]"#));
        }
        live.last_publish -= PUBLISH_INTERVAL;
        live.publish(4, 0.4, [(&import, 4), (&other, 1)].into_iter());
        assert_eq!(state.lock().snapshot.imports[1], (other.display_name(), 1));
    }

    #[test]
    fn an_empty_sampler_resumes_on_the_first_watch() {
        let memory = GuestMemory::new();
        let live = Live::start(0, memory.view(), Registers::default(), "").unwrap();
        let mut client = TcpStream::connect((LOOPBACK, live.port)).unwrap();
        client.set_read_timeout(Some(READ_TIMEOUT)).unwrap();
        client
            .write_all(b"GET /watch?add=r:1925 HTTP/1.0\r\n\r\n")
            .unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        assert!(response.contains("r:1925"));
        const SAMPLE_TIMEOUT: Duration = Duration::from_secs(2);
        let (shared, _) = live
            .state
            .sampled
            .wait_timeout_while(live.state.lock(), SAMPLE_TIMEOUT, |state| {
                !state.values.contains_key("r:1925")
            })
            .unwrap();
        assert!(
            shared.values.contains_key("r:1925"),
            "sampler stayed parked"
        );
    }

    #[test]
    fn dropping_the_view_frees_its_port() {
        let memory = GuestMemory::new();
        let live = Live::start(0, memory.view(), Registers::default(), "").unwrap();
        let port = live.port;
        drop(live);
        TcpListener::bind((LOOPBACK, port)).expect("the port is free once the view is dropped");
    }
}
