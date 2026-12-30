// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Tests of XAM imports through real `Call`s.

use frey_cpu::memory::Memory;
use frey_cpu::state::ThreadState;

use super::super::{Call, Failure, Outcome};
use crate::memory::GuestMemory;

const MEMORY: u32 = 0x4000_0000;

fn run(
    function: fn(&mut Call) -> Result<Outcome, Failure>,
    arguments: &[u64],
    setup: impl FnOnce(&mut GuestMemory),
) -> (u64, GuestMemory) {
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 0x10000).unwrap();
    setup(&mut memory);
    let mut state = ThreadState::default();
    for (index, value) in arguments.iter().enumerate() {
        state.gpr[3 + index] = *value;
    }
    let (mut data, mut kernel, image) =
        (Default::default(), Default::default(), Default::default());
    let outcome = function(&mut Call {
        state: &mut state,
        memory: &mut memory,
        data: &mut data,
        kernel: &mut kernel,
        image: &image,
    });
    match outcome {
        Ok(Outcome::Return(value)) => (value, memory),
        other => panic!("not a return: {:?}", other.err()),
    }
}

#[test]
fn notification_listener_survives_duplicates_but_not_the_last_close() {
    use crate::hle::xboxkrnl::sync::{nt_close, nt_duplicate_object};
    use crate::kernel::notifications::XN_SYS_UI;

    let mut session = Session::new();
    let first = session.call(super::notify::xam_notify_create_listener, &[1]);
    let out = session.place(4);
    assert_eq!(
        session.call(nt_duplicate_object, &[first, out.into(), 0]),
        0
    );
    let duplicate = session.memory.read_u32(out).unwrap().into();
    let pending = session.kernel.notifications.pending();
    let post = |session: &mut Session| {
        session
            .kernel
            .notifications
            .post(&mut session.memory, XN_SYS_UI, 1)
            .unwrap();
    };
    assert_eq!(session.call(nt_close, &[first]), 0);
    post(&mut session);
    assert_eq!(
        session.call(
            super::notify::x_notify_get_next,
            &[duplicate, XN_SYS_UI.into(), 0, 0]
        ),
        1
    );
    post(&mut session);
    assert!(pending.any());
    assert_eq!(session.call(nt_close, &[duplicate]), 0);
    assert!(!pending.any());
    post(&mut session);
    assert!(!pending.any());
}

#[test]
fn notification_delay_returns_immediately_without_a_system_overlay() {
    let name = crate::hle::names::lookup("xam.xex", 0x028D).unwrap();
    assert_eq!(name, "XNotifyDelayUI");
    let delay = crate::hle::find("xam.xex", name).expect("notification UI import");
    for argument in [0, 1] {
        let (result, _) = run(delay, &[argument], |_| {});
        assert_eq!(result, 0);
    }
}

#[test]
fn the_keyboard_enters_its_default_text_cut_to_the_buffer() {
    let (default, result, overlapped) = (MEMORY, MEMORY + 0x100, MEMORY + 0x200);
    let (value, mut memory) = run(
        super::ui::xam_show_keyboard_ui,
        &[
            0,
            0,
            default as u64,
            0,
            0,
            result as u64,
            4,
            overlapped as u64,
        ],
        |m| {
            for (index, unit) in "Hero".encode_utf16().chain([0]).enumerate() {
                m.write_u16(default + 2 * index as u32, unit).unwrap();
            }
        },
    );
    assert_eq!(value, super::overlapped::ERROR_IO_PENDING);
    let text: Vec<u16> = (0..4)
        .map(|i| memory.read_u16(result + 2 * i).unwrap())
        .collect();
    assert_eq!(text, ['H' as u16, 'e' as u16, 'r' as u16, 0]);
    assert_eq!(memory.read_u32(overlapped).unwrap(), 0);
}

#[test]
fn an_overlapped_result_reads_what_completion_wrote() {
    let (overlapped, out) = (MEMORY, MEMORY + 0x100);
    let (_, mut memory) = run(
        super::overlapped::x_msg_complete_io_request,
        &[overlapped as u64, 0, 7, 96],
        |_| {},
    );
    let status = memory.read_u32(overlapped).unwrap();
    let (value, mut memory) = run(
        super::overlapped::xam_get_overlapped_result,
        &[overlapped as u64, out as u64, 0],
        |m| {
            m.write_u32(overlapped, status).unwrap();
            m.write_u32(overlapped + 4, 96).unwrap();
        },
    );
    assert_eq!(value, 0);
    assert_eq!(memory.read_u32(out).unwrap(), 96);
    let (pending, _) = run(
        super::overlapped::xam_get_overlapped_result,
        &[overlapped as u64, out as u64, 0],
        |m| {
            m.write_u32(overlapped, super::overlapped::ERROR_IO_PENDING as u32)
                .unwrap();
        },
    );
    assert_eq!(pending, 996);
}

/// An enumeration with nothing left completes its XOVERLAPPED with ERROR_NO_MORE_FILES and
/// the extended error as its HRESULT (Red Dead Redemption's save check reads only that)
#[test]
fn an_empty_enumeration_ends_with_the_hresult_of_no_more_files() {
    const ERROR_NO_MORE_FILES: u32 = 18;
    const EXTENDED_ERROR: u32 = 24;
    let (buffer, returned, overlapped) = (MEMORY, MEMORY + 0x400, MEMORY + 0x500);
    let (value, mut memory) = run(
        super::content::xam_enumerate,
        &[
            0,
            0,
            buffer as u64,
            0x400,
            returned as u64,
            overlapped as u64,
        ],
        |_| {},
    );
    assert_eq!(value, super::overlapped::ERROR_IO_PENDING);
    assert_eq!(memory.read_u32(overlapped).unwrap(), ERROR_NO_MORE_FILES);
    assert_eq!(
        memory.read_u32(overlapped + EXTENDED_ERROR).unwrap(),
        0x8007_0012
    );
    assert_eq!(memory.read_u32(returned).unwrap(), 0);
}

#[test]
fn nobody_is_a_friend() {
    let result = MEMORY;
    let (value, mut memory) = run(
        super::ui::xam_user_are_users_friends,
        &[0, 0, 1, result as u64, 0],
        |m| {
            m.write_u32(result, 1).unwrap();
        },
    );
    assert_eq!(value, 0);
    assert_eq!(memory.read_u32(result).unwrap(), 0);
}

/// Guest memory, a kernel and system data kept across several calls (one title's session):
/// structures are placed one after another, so they never overlap
struct Session {
    memory: GuestMemory,
    kernel: crate::kernel::Kernel,
    data: crate::system_data::SystemData,
    image: crate::loader::LoadedImage,
    /// The next free address for `place`
    next: u32,
    /// The caller's stack (r1)
    stack: u32,
}

/// The guest stack handed to calls: room for their parameter area
const STACK_SIZE: u32 = 0x1000;
/// The PowerPC ABI's parameter area: argument `index` (8 and up go on the stack) at
/// r1 + PARAMETER_AREA + 8 * index, its low word 4 bytes on (`Call::stack_argument`)
const PARAMETER_AREA: u32 = 0x10;
const REGISTER_ARGUMENTS: usize = 8;

impl Session {
    fn new() -> Self {
        let mut memory = GuestMemory::new();
        memory.map(MEMORY, 0x10000).unwrap();
        let mut session = Self {
            memory,
            kernel: Default::default(),
            data: Default::default(),
            image: Default::default(),
            next: MEMORY,
            stack: 0,
        };
        session.stack = session.place(STACK_SIZE);
        session
    }

    /// The address of `size` free (zeroed) bytes, 8-aligned
    fn place(&mut self, size: u32) -> u32 {
        let at = self.next;
        self.next = (at + size).next_multiple_of(8);
        at
    }

    /// Calls `function` with `arguments`: the first eight in r3-r10, the rest on the stack
    fn call(
        &mut self,
        function: fn(&mut Call) -> Result<Outcome, Failure>,
        arguments: &[u64],
    ) -> u64 {
        let mut state = ThreadState::default();
        state.gpr[1] = u64::from(self.stack);
        for (index, value) in arguments.iter().enumerate() {
            if index < REGISTER_ARGUMENTS {
                state.gpr[3 + index] = *value;
            } else {
                let slot = self.stack + PARAMETER_AREA + 8 * index as u32;
                self.memory.write_u64(slot, *value).unwrap();
            }
        }
        match function(&mut Call {
            state: &mut state,
            memory: &mut self.memory,
            data: &mut self.data,
            kernel: &mut self.kernel,
            image: &self.image,
        }) {
            Ok(Outcome::Return(value)) => value,
            other => panic!("not a return: {:?}", other.err()),
        }
    }
}

#[test]
fn a_completed_message_box_also_notifies_the_system_listener_of_its_close() {
    use super::notify::{x_notify_get_next, xam_notify_create_listener};
    use crate::kernel::notifications::XN_SYS_UI;

    let mut s = Session::new();
    let listener = s.call(xam_notify_create_listener, &[1, 0]);
    let block = s.place(28);
    let button = s.place(4);
    let id = s.place(4);
    let shown = s.place(4);
    let poll = [listener, 0, id.into(), shown.into()];
    assert_eq!(s.call(x_notify_get_next, &poll), 0);
    s.memory.write_u32(block, 997).unwrap();
    assert_eq!(
        s.call(
            super::ui::xam_show_message_box_ui,
            &[0, 0, 0, 2, 0, 1, 0, button.into(), block.into()],
        ),
        997
    );
    assert_eq!(s.memory.read_u32(block).unwrap(), 0);
    assert_eq!(s.memory.read_u32(button).unwrap(), 1);
    for expected in [1, 0] {
        assert_eq!(s.call(x_notify_get_next, &poll), 1);
        assert_eq!(s.memory.read_u32(id).unwrap(), XN_SYS_UI);
        assert_eq!(s.memory.read_u32(shown).unwrap(), expected);
    }
    assert_eq!(s.call(x_notify_get_next, &poll), 0);
}

#[test]
fn a_message_box_during_signin_keeps_system_ui_visible() {
    use super::notify::{x_notify_get_next, xam_notify_create_listener};
    use super::ui::{xam_is_ui_active, xam_show_message_box_ui, xam_show_signin_ui};
    use crate::kernel::notifications::XN_SYS_UI;

    let mut s = Session::new();
    let listener = s.call(xam_notify_create_listener, &[1, 0]);
    let id = s.place(4);
    let shown = s.place(4);
    let button = s.place(4);
    let poll = [listener, 0, id.into(), shown.into()];
    assert_eq!(s.call(xam_is_ui_active, &[]), 0);
    assert_eq!(s.call(xam_show_signin_ui, &[1, 0]), 0);
    assert_eq!(s.call(xam_is_ui_active, &[]), 1);
    assert_eq!(s.call(x_notify_get_next, &poll), 1);
    assert_eq!(s.memory.read_u32(id).unwrap(), XN_SYS_UI);
    assert_eq!(s.memory.read_u32(shown).unwrap(), 1);
    assert_eq!(
        s.call(
            xam_show_message_box_ui,
            &[0, 0, 0, 2, 0, 1, 0, button.into(), 0]
        ),
        0
    );
    assert_eq!(s.memory.read_u32(button).unwrap(), 1);
    assert_eq!(s.call(x_notify_get_next, &poll), 0);
    assert_eq!(s.call(xam_is_ui_active, &[]), 1);
}

/// XUSER_PROFILE_SETTING (40 bytes): setting id at 16, XUSER_DATA type at 24, a binary's
/// size at 32 and pointer at 36; XUSER_READ_PROFILE_SETTING_RESULT: count, settings pointer
const SETTING_SIZE: u32 = 40;
const RESULTS_HEADER_SIZE: u32 = 8;

/// A binary profile setting written with its XUSER_DATA type left 0 (Far Cry 3) is stored
/// as its bytes, by the id's type, and read back pointing into the caller's buffer
#[test]
fn a_binary_setting_keeps_its_bytes_whatever_its_type_field() {
    const BINARY_SETTING: u32 = 0x6008_3FFD;
    const VALUE: u32 = 0xC0FF_EE11;
    const NO_OVERLAPPED: u64 = 0;
    let mut session = Session::new();
    session
        .kernel
        .profiles
        .set_user(0, Some(crate::kernel::profiles::Profile::local("Frey")));
    let (title, user) = (1, 0);

    let setting = session.place(SETTING_SIZE);
    let value = session.place(4);
    session
        .memory
        .write_u32(setting + 16, BINARY_SETTING)
        .unwrap();
    session.memory.write_u32(setting + 32, 4).unwrap();
    session.memory.write_u32(setting + 36, value).unwrap();
    session.memory.write_u32(value, VALUE).unwrap();
    let written = session.call(
        super::user::xam_user_write_profile_settings,
        &[title, user, 1, setting as u64, NO_OVERLAPPED],
    );
    assert_eq!(written, 0);

    let ids = session.place(4);
    let size = session.place(4);
    let results_size = RESULTS_HEADER_SIZE + SETTING_SIZE + 8;
    let results = session.place(results_size);
    session.memory.write_u32(ids, BINARY_SETTING).unwrap();
    session.memory.write_u32(size, results_size).unwrap();
    let read = session.call(
        super::user::xam_user_read_profile_settings,
        &[
            title,
            user,
            0,
            0,
            1,
            ids as u64,
            size as u64,
            results as u64,
            NO_OVERLAPPED,
        ],
    );
    assert_eq!(read, 0);
    let first = session.memory.read_u32(results + 4).unwrap();
    assert_eq!(session.memory.read_u8(first + 24).unwrap(), 6);
    assert_eq!(session.memory.read_u32(first + 32).unwrap(), 4);
    let pointer = session.memory.read_u32(first + 36).unwrap();
    assert!((results..results + results_size).contains(&pointer));
    assert_eq!(session.memory.read_u32(pointer).unwrap(), VALUE);
}

#[test]
fn a_title_finds_the_internal_content_functions_in_xam_and_saves_with_them() {
    use super::super::xboxkrnl::executable::{xex_get_module_handle, xex_get_procedure_address};
    const CREATE_ORDINAL: u64 = 0x271;
    const CREATE_NEW: u64 = 1;
    const ERROR_ALREADY_EXISTS: u64 = 0xB7;
    let (name, out, data) = (MEMORY, MEMORY + 0x100, MEMORY + 0x200);
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 0x10000).unwrap();
    let (mut system, mut kernel, image): (_, crate::kernel::Kernel, _) =
        (Default::default(), Default::default(), Default::default());
    let mut run = |function: fn(&mut Call) -> Result<Outcome, Failure>,
                   memory: &mut GuestMemory,
                   kernel: &mut crate::kernel::Kernel,
                   arguments: &[u64]| {
        let mut state = ThreadState::default();
        for (index, value) in arguments.iter().enumerate() {
            state.gpr[3 + index] = *value;
        }
        match function(&mut Call {
            state: &mut state,
            memory,
            data: &mut system,
            kernel,
            image: &image,
        }) {
            Ok(Outcome::Return(value)) => value,
            other => panic!("not a return: {:?}", other.err()),
        }
    };
    memory.write_bytes(name, b"xam.xex\0").unwrap();
    let asked = [name as u64, out as u64];
    assert_eq!(
        run(xex_get_module_handle, &mut memory, &mut kernel, &asked),
        0
    );
    let handle = memory.read_u32(out).unwrap() as u64;
    assert_ne!(handle, 0);
    // The same function has one address; its thunk waits for the system to bind it
    let mut address = [0; 2];
    for address in &mut address {
        let asked = [handle, CREATE_ORDINAL, out as u64];
        assert_eq!(
            run(xex_get_procedure_address, &mut memory, &mut kernel, &asked),
            0
        );
        *address = memory.read_u32(out).unwrap();
    }
    assert_eq!(address[0], address[1]);
    // The same buffer may be reused for a different, case-sensitive name.
    let by_name = [handle, name as u64, out as u64];
    memory
        .write_bytes(name, b"XamContentCreateInternal\0")
        .unwrap();
    assert_eq!(
        run(
            xex_get_procedure_address,
            &mut memory,
            &mut kernel,
            &by_name
        ),
        0
    );
    assert_eq!(memory.read_u32(out).unwrap(), address[0]);
    memory.write_u8(name, b'x').unwrap();
    assert_eq!(
        run(
            xex_get_procedure_address,
            &mut memory,
            &mut kernel,
            &by_name
        ),
        super::super::status::ENTRYPOINT_NOT_FOUND as u64
    );
    assert_eq!(memory.read_u32(out).unwrap(), 0);
    assert_eq!(kernel.modules.new_thunks.len(), 1);
    assert_eq!(kernel.modules.new_thunks[0].0, address[0]);
    // A function the HLE lacks is not found (NetDll_XNetStartupEx)
    let asked = [handle, 0x50, out as u64];
    assert_ne!(
        run(xex_get_procedure_address, &mut memory, &mut kernel, &asked),
        0
    );
    assert_eq!(memory.read_u32(out).unwrap(), 0);

    memory.write_bytes(name, b"save\0").unwrap();
    memory.write_u32(data + 4, 1).unwrap();
    memory.write_bytes(data + 0x108, b"PROFILE1\0").unwrap();
    memory.write_u64(data + 0x138, 0xE000_0001).unwrap();
    let asked = [name as u64, data as u64, CREATE_NEW, 0, 0, 0, 0, 0];
    let create = super::content::xam_content_create_internal;
    assert_eq!(run(create, &mut memory, &mut kernel, &asked), 0);
    assert_eq!(
        run(create, &mut memory, &mut kernel, &asked),
        ERROR_ALREADY_EXISTS
    );
    let delete = super::content::xam_content_delete_internal;
    let asked = [data as u64, 0];
    assert_eq!(run(delete, &mut memory, &mut kernel, &asked), 0);
    assert!(kernel.files.content.list(0xE000_0001, 1).is_empty());
}

#[test]
fn gamer_tile_awards_resolve_both_images_and_complete_the_request() {
    use super::ui::xam_write_gamer_tile as write;
    use crate::kernel::profiles::Profile;
    use frey_formats::xdbf::constants::*;
    use frey_formats::xex::resources::Resource;

    const TITLE: u32 = 0x1234_ABCD;
    let mut s = Session::new();
    let profile = Profile::local("Player");
    let xuid = profile.xuid;
    s.kernel.profiles.set_user(0, Some(profile));
    s.image.title_id = TITLE;
    let data = HEADER_SIZE + 2 * ENTRY_SIZE;
    let size = (data + 3) as u32;
    let address = s.place(size);
    s.image.resources.push(Resource {
        name: format!("{TITLE:08x}"),
        address,
        size,
    });
    s.memory.write(address, MAGIC).unwrap();
    for offset in [ENTRY_TABLE_LENGTH, ENTRY_COUNT] {
        s.memory.write_u32(address + offset as u32, 2).unwrap();
    }
    for (n, id, offset, length) in [(0, 7, 0, 2), (1, 8, 2, 1)] {
        let entry = address + (HEADER_SIZE + n * ENTRY_SIZE) as u32;
        s.memory.write_u16(entry, NAMESPACE_IMAGE).unwrap();
        s.memory.write_u64(entry + ENTRY_ID as u32, id).unwrap();
        s.memory
            .write_u32(entry + ENTRY_OFFSET as u32, offset)
            .unwrap();
        s.memory
            .write_u32(entry + ENTRY_LENGTH as u32, length)
            .unwrap();
    }
    s.memory.write(address + data as u32, &[1, 2, 3]).unwrap();
    let request = s.place(28);
    let async_write = [0, 0, 7, 8, 1, request as u64];
    assert_eq!(s.call(write, &[1, 0, 7, 8, 1, 0]), 0x4DF);
    assert_eq!(s.call(write, &[0, 0, 7, 9, 1, 0]), 1168);
    assert!(s.kernel.profiles.awarded_tiles.is_empty());
    s.memory.write_u32(request, 997).unwrap();
    assert_eq!(s.call(write, &async_write), 997);
    assert_eq!(s.memory.read_u32(request).unwrap(), 0);
    assert_eq!(s.call(write, &[0, TITLE.into(), 7, 8, 1, 0]), 0);
    let tiles = &s.kernel.profiles.awarded_tiles;
    assert_eq!(tiles.len(), 2);
    assert_eq!(tiles[&(xuid, TITLE, 7)], [1, 2]);
    assert_eq!(tiles[&(xuid, TITLE, 8)], [3]);
}

/// An achievement is listed as not earned, earned by the title's message, then listed with
/// the earned flag and its time; the list ends after its items
#[test]
fn an_achievement_is_listed_earned_and_listed_again() {
    use crate::kernel::achievements::Achievement;
    const TITLE: u32 = 0x5451_087D;
    const ALL_DETAILS: u64 = 0xFFFF_FFFF;
    const FULL_SIZE: u32 = 500;
    const EARNED: u32 = 0x2_0000;
    let mut session = Session::new();
    session.image.title_id = TITLE;
    session
        .kernel
        .profiles
        .set_user(0, Some(crate::kernel::profiles::Profile::local("Frey")));
    let achievement = |id, label: &str| Achievement {
        id,
        label: label.into(),
        description: "Done".into(),
        gamerscore: 5,
        ..Default::default()
    };
    session.kernel.achievements.defined = Some(std::sync::Arc::new(vec![
        achievement(59, "Puppeteer"),
        achievement(60, "Breaking your Toys"),
    ]));
    let size = session.place(4);
    let handle = session.place(4);
    let returned = session.place(4);
    let buffer = session.place(2 * FULL_SIZE);
    let list = |session: &mut Session, result: u64, count: u32| {
        let arguments = [0, 0, 0, ALL_DETAILS, 0, 2, size as u64, handle as u64];
        let made = session.call(
            super::achievements::xam_user_create_achievement_enumerator,
            &arguments,
        );
        assert_eq!(made, 0);
        assert_eq!(session.memory.read_u32(size).unwrap(), 2 * FULL_SIZE);
        let open = session.memory.read_u32(handle).unwrap() as u64;
        for (result, count) in [(result, count), (0x12, 0)] {
            let arguments = [
                open,
                0,
                buffer as u64,
                2 * FULL_SIZE as u64,
                returned as u64,
                0,
            ];
            assert_eq!(
                session.call(super::content::xam_enumerate, &arguments),
                result
            );
            assert_eq!(session.memory.read_u32(returned).unwrap(), count);
        }
    };
    list(&mut session, 0, 2);
    let second = buffer + 0x24;
    assert_eq!(session.memory.read_u32(second).unwrap(), 60);
    assert_eq!(session.memory.read_u32(second + 0x14).unwrap(), 5);
    assert_eq!(session.memory.read_u32(second + 0x20).unwrap(), 0);
    let label = session.memory.read_u32(second + 4).unwrap();
    assert_eq!(session.memory.read_u16(label).unwrap(), 'B' as u16);

    let overlapped = session.place(0x20);
    let block = session.place(8);
    let record = session.place(8);
    session.memory.write_u32(block, 1).unwrap();
    session.memory.write_u32(block + 4, record).unwrap();
    session.memory.write_u32(record + 4, 60).unwrap();
    let arguments = [0xFB, 0xB_0008, overlapped as u64, block as u64, 8];
    let sent = session.call(super::messages::x_msg_start_io_request, &arguments);
    assert_eq!(sent, super::overlapped::ERROR_IO_PENDING);
    assert_eq!(session.memory.read_u32(overlapped).unwrap(), 0);

    list(&mut session, 0, 2);
    assert_eq!(session.memory.read_u32(buffer + 0x20).unwrap(), 0);
    assert_eq!(session.memory.read_u32(second + 0x20).unwrap(), EARNED);
}

#[test]
fn signin_info_does_not_report_empty_slots_as_players() {
    let mut session = Session::new();
    let profile = crate::kernel::profiles::Profile::local("Frey");
    let xuid = profile.xuid;
    session.kernel.profiles.set_user(0, Some(profile));
    let out = session.place(0x28);
    let info = super::user::xam_user_get_signin_info;
    assert_eq!(session.call(info, &[0, 0, out.into()]), 0);
    assert_eq!(session.memory.read_u64(out).unwrap(), xuid);
    for user in 1..4 {
        let result = session.call(info, &[user, 0, out.into()]);
        assert_ne!(result & 0x8000_0000, 0);
        assert_eq!(session.memory.read_u64(out).unwrap(), 0);
    }
}

#[test]
fn profile_settings_report_storage_errors_and_keep_the_whole_update_for_retry() {
    use crate::kernel::user_storage::Storage;

    let mut session = Session::new();
    let profile = crate::kernel::profiles::Profile::local("Frey");
    let owner = profile.xuid;
    session.kernel.profiles.set_user(0, Some(profile));
    let root = std::env::temp_dir().join(format!("frey-xam-settings-{}", std::process::id()));
    let storage = Storage::at(root.clone());
    session.kernel.user_storage = Some(storage.clone());
    let setting = session.place(SETTING_SIZE);
    let overlapped = session.place(28);
    let write = |session: &mut Session, id, value, completion: u32| {
        session.memory.write_u32(setting + 16, id).unwrap();
        session.memory.write_u64(setting + 32, value).unwrap();
        session.call(
            super::user::xam_user_write_profile_settings,
            &[1, 0, 1, setting.into(), completion.into()],
        )
    };
    assert_eq!(write(&mut session, 1, 5, 0), 0);
    let original = storage.settings(owner, 1).unwrap();
    let partial = root.join(format!("{owner:016X}/settings/00000001.partial"));
    std::fs::create_dir(&partial).unwrap();
    assert_eq!(write(&mut session, 2, 6, 0), 29); // ERROR_WRITE_FAULT
    assert_eq!(
        write(&mut session, 3, 7, overlapped),
        super::overlapped::ERROR_IO_PENDING
    );
    assert_eq!(session.memory.read_u32(overlapped).unwrap(), 29);
    assert_eq!(
        session.memory.read_u32(overlapped + 24).unwrap(),
        0x8007_001D
    );
    assert_eq!(storage.settings(owner, 1).unwrap(), original);

    std::fs::remove_dir(&partial).unwrap();
    assert_eq!(write(&mut session, 3, 8, 0), 0);
    let saved = storage.settings(owner, 1).unwrap();
    assert_eq!(saved[&1], original[&1]);
    assert_eq!(saved[&2].bytes, 6u64.to_be_bytes());
    assert_eq!(saved[&3].bytes, 8u64.to_be_bytes());
    std::fs::create_dir(partial).unwrap();
    assert_eq!(write(&mut session, 3, 8, 0), 0);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn achievement_errors_reach_the_title_and_a_duplicate_retries_the_original_time() {
    use crate::kernel::achievements::Achievement;
    use crate::kernel::user_storage::Storage;

    let mut session = Session::new();
    // XMsgStartIORequest also returns the synchronous status through KTHREAD.
    session.memory.map(0, 0x1000).unwrap();
    let profile = crate::kernel::profiles::Profile::local("Frey");
    let owner = profile.xuid;
    session.kernel.profiles.set_user(0, Some(profile));
    session.image.title_id = 1;
    session.kernel.achievements.defined = Some(std::sync::Arc::new(vec![
        Achievement {
            id: 7,
            ..Default::default()
        },
        Achievement {
            id: 8,
            ..Default::default()
        },
    ]));
    let root = std::env::temp_dir().join(format!("frey-xam-earned-{}", std::process::id()));
    let storage = Storage::at(root.clone());
    session.kernel.user_storage = Some(storage.clone());
    let partial = root.join(format!("{owner:016X}/achievements/00000001.partial"));
    std::fs::create_dir_all(&partial).unwrap();
    let block = session.place(8);
    let records = session.place(16);
    session.memory.write_u32(block, 2).unwrap();
    session.memory.write_u32(block + 4, records).unwrap();
    session.memory.write_u32(records + 4, 7).unwrap();
    session.memory.write_u32(records + 12, 8).unwrap();
    let send = super::messages::x_msg_start_io_request;
    let sync = [0xFB, 0xB_0008, 0, block.into(), 8];
    assert_eq!(session.call(send, &sync), 0x8007_001D);
    assert_eq!(
        session
            .memory
            .read_u32(crate::kernel::layout::thread::LAST_ERROR)
            .unwrap(),
        0x8007_001D
    );
    let earned = session
        .kernel
        .achievements
        .earned(Some(&storage), owner, 1)
        .clone();
    assert_eq!(earned.len(), 2);
    let overlapped = session.place(28);
    session.memory.write_u32(block, 1).unwrap();
    assert_eq!(
        session.call(send, &[0xFB, 0xB_0008, overlapped.into(), block.into(), 8]),
        super::overlapped::ERROR_IO_PENDING
    );
    assert_eq!(session.memory.read_u32(overlapped).unwrap(), 29);
    assert_eq!(
        session.memory.read_u32(overlapped + 24).unwrap(),
        0x8007_001D
    );
    std::fs::remove_dir(&partial).unwrap();
    assert_eq!(session.call(send, &sync), 0);
    assert_eq!(storage.achievements(owner, 1).unwrap(), earned);
    // An already persisted achievement needs no write.
    std::fs::create_dir(partial).unwrap();
    assert_eq!(session.call(send, &sync), 0);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn delete_errors_reach_the_title_and_allow_retry() {
    use crate::kernel::user_storage::Storage;

    let mut session = Session::new();
    let profile = crate::kernel::profiles::Profile::local("Frey");
    let owner = profile.xuid;
    session.kernel.profiles.set_user(0, Some(profile));
    let root = std::env::temp_dir().join(format!("frey-xam-delete-failure-{}", std::process::id()));
    std::fs::write(&root, b"not a directory").unwrap();
    let content = &mut session.kernel.files.content;
    content.storage = Some(Storage::at(root.clone()));
    content.create(owner, 1, "Slot", vec![]);

    let data = session.place(0x140);
    session.memory.write_u32(data + 4, 1).unwrap();
    session.memory.write_bytes(data + 0x108, b"slot\0").unwrap();
    session.memory.write_u64(data + 0x138, owner).unwrap();
    let overlapped = session.place(28);
    let delete = super::content::xam_content_delete;
    let sync = [0, u64::from(data), 0];
    assert_eq!(session.call(delete, &sync), 29); // ERROR_WRITE_FAULT
    assert_eq!(
        session.call(
            super::content::xam_content_delete_internal,
            &[data.into(), 0]
        ),
        29
    );
    assert_eq!(
        session.call(delete, &[0, data.into(), overlapped.into()]),
        super::overlapped::ERROR_IO_PENDING
    );
    assert_eq!(session.memory.read_u32(overlapped).unwrap(), 29);
    assert_eq!(
        session.memory.read_u32(overlapped + 24).unwrap(),
        0x8007_001D
    );
    std::fs::remove_file(root).unwrap();
    assert_eq!(session.call(delete, &sync), 0);
    assert_eq!(session.call(delete, &sync), 2); // ERROR_FILE_NOT_FOUND
}

#[test]
fn save_errors_reach_the_title_and_close_can_be_retried() {
    use crate::kernel::user_storage::Storage;
    let root = std::env::temp_dir().join(format!("frey-xam-save-failure-{}", std::process::id()));
    std::fs::write(&root, b"not a directory").unwrap();
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 0x10000).unwrap();
    memory.write(MEMORY, b"save\0").unwrap();
    let mut state = ThreadState::default();
    state.gpr[3] = MEMORY as u64;
    let (mut data, mut kernel, image) =
        (Default::default(), Default::default(), Default::default());
    let mut call = Call {
        state: &mut state,
        memory: &mut memory,
        data: &mut data,
        kernel: &mut kernel,
        image: &image,
    };
    let content = &mut call.kernel.files.content;
    content.storage = Some(Storage::at(root.clone()));
    content
        .create(1, 1, "slot", vec![])
        .create("file", false)
        .write_at(0, &[42])
        .unwrap();
    assert!(content.mount("save", 1, 1, "slot"));
    assert!(matches!(
        super::content::xam_content_flush(&mut call),
        Ok(Outcome::Return(29))
    ));
    let overlapped = MEMORY + 0x100;
    call.state.gpr[4] = overlapped as u64;
    assert!(matches!(
        super::content::xam_content_close(&mut call),
        Ok(Outcome::Return(super::overlapped::ERROR_IO_PENDING))
    ));
    assert_eq!(call.memory.read_u32(overlapped).unwrap(), 29);
    assert_eq!(call.memory.read_u32(overlapped + 24).unwrap(), 0x8007_001D);
    std::fs::remove_file(&root).unwrap();
    call.state.gpr[4] = 0;
    assert!(matches!(
        super::content::xam_content_close(&mut call),
        Ok(Outcome::Return(0))
    ));
    assert_eq!(Storage::at(root.clone()).packages(1, 0).len(), 1);
    std::fs::remove_dir_all(root).unwrap();
}
