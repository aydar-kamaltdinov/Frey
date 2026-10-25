//! xam.xex: system services of the dashboard library, one module per area.

mod messages;
mod notify;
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
    ("XamUserCheckPrivilege", user::xam_user_check_privilege),
];
