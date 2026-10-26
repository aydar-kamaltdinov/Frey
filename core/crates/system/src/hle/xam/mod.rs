//! xam.xex: system services of the dashboard library, one module per area.

mod content;
mod input;
mod loader;
mod messages;
mod notify;
mod overlapped;
mod user;
mod video;

use super::Function;

pub const FUNCTIONS: &[(&str, Function)] = &[
    (
        "XamNotifyCreateListener",
        notify::xam_notify_create_listener,
    ),
    ("XNotifyGetNext", notify::x_notify_get_next),
    ("XMsgStartIORequest", messages::x_msg_start_io_request),
    ("XMsgInProcessCall", messages::x_msg_in_process_call),
    ("XMsgSendMessage", messages::x_msg_send_message),
    ("XGetVideoMode", video::x_get_video_mode),
    ("XamUserGetSigninState", user::xam_user_get_signin_state),
    ("XamUserGetXUID", user::xam_user_get_xuid),
    ("XamUserGetName", user::xam_user_get_name),
    ("XamUserGetSigninInfo", user::xam_user_get_signin_info),
    ("XamUserReadProfileSettings", user::xam_user_read_profile_settings),
    (
        "XamContentCreateEnumerator",
        content::xam_content_create_enumerator,
    ),
    ("XamEnumerate", content::xam_enumerate),
    (
        "XamContentGetDeviceState",
        content::xam_content_get_device_state,
    ),
    (
        "XamContentGetDeviceName",
        content::xam_content_get_device_name,
    ),
    (
        "XamContentGetDeviceData",
        content::xam_content_get_device_data,
    ),
    ("XamContentCreate", content::xam_content_create),
    ("XamContentClose", content::xam_content_close),
    (
        "XamShowDeviceSelectorUI",
        content::xam_show_device_selector_ui,
    ),
    ("XamUserCheckPrivilege", user::xam_user_check_privilege),
    ("XamInputGetState", input::xam_input_get_state),
    ("XamInputSetState", input::xam_input_set_state),
    ("XamInputGetCapabilities", input::xam_input_get_capabilities),
    (
        "XamInputGetCapabilitiesEx",
        input::xam_input_get_capabilities,
    ),
    ("XamInputGetKeystroke", input::xam_input_get_keystroke),
    ("XamInputGetKeystrokeEx", input::xam_input_get_keystroke),
    (
        "XamLoaderGetLaunchDataSize",
        loader::xam_loader_get_launch_data_size,
    ),
    ("XamLoaderGetLaunchData", loader::xam_loader_get_launch_data),
];
