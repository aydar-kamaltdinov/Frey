//! xam.xex: system services of the dashboard library, one module per area.

mod content;
mod heap;
mod input;
mod loader;
mod messages;
mod net;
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
    ("XMsgStartIORequestEx", messages::x_msg_start_io_request_ex),
    ("XMsgCancelIORequest", messages::x_msg_cancel_io_request),
    ("XamSessionCreateHandle", messages::xam_session_create_handle),
    ("XMsgInProcessCall", messages::x_msg_in_process_call),
    ("XMsgSendMessage", messages::x_msg_send_message),
    ("XGetVideoMode", video::x_get_video_mode),
    ("XGetAVPack", video::x_get_av_pack),
    ("XGetGameRegion", video::x_get_game_region),
    ("XGetLanguage", video::x_get_language),
    ("XNotifyPositionUI", notify::x_notify_position_ui),
    ("XamUserWriteProfileSettings", user::xam_user_write_profile_settings),
    ("XamGetSystemVersion", loader::xam_get_system_version),
    ("XamAlloc", heap::xam_alloc),
    ("XamFree", heap::xam_free),
    ("NetDll_WSACreateEvent", net::wsa_create_event),
    ("NetDll_WSACloseEvent", net::wsa_close_event),
    ("NetDll_WSAResetEvent", net::wsa_reset_event),
    ("NetDll_XNetStartup", net::xnet_startup),
    ("NetDll_XNetCleanup", net::net_cleanup),
    ("NetDll_WSAStartup", net::wsa_startup),
    ("NetDll_WSACleanup", net::net_cleanup),
    ("NetDll_XNetGetTitleXnAddr", net::xnet_get_title_xn_addr),
    ("NetDll_XNetGetEthernetLinkStatus", net::xnet_get_ethernet_link_status),
    ("NetDll_XNetXnAddrToMachineId", net::xnet_xn_addr_to_machine_id),
    ("XNetLogonGetTitleID", net::xnet_logon_get_title_id),
    ("NetDll_socket", net::socket),
    ("NetDll_closesocket", net::socket_call),
    ("NetDll_shutdown", net::socket_call),
    ("NetDll_ioctlsocket", net::socket_call),
    ("NetDll_setsockopt", net::socket_call),
    ("NetDll_getsockopt", net::socket_call),
    ("NetDll_getsockname", net::socket_call),
    ("NetDll_getpeername", net::socket_call),
    ("NetDll_bind", net::socket_call),
    ("NetDll_connect", net::socket_call),
    ("NetDll_listen", net::socket_call),
    ("NetDll_accept", net::socket_call),
    ("NetDll_select", net::socket_call),
    ("NetDll_recv", net::socket_call),
    ("NetDll_recvfrom", net::socket_call),
    ("NetDll_send", net::socket_call),
    ("NetDll_sendto", net::socket_call),
    ("NetDll_WSAGetLastError", net::wsa_get_last_error),
    ("NetDll_WSASetLastError", net::wsa_set_last_error),
    (
        "XamContentGetLicenseMask",
        content::xam_content_get_license_mask,
    ),
    ("XamUserGetSigninState", user::xam_user_get_signin_state),
    ("XamUserGetXUID", user::xam_user_get_xuid),
    ("XamGetExecutionId", user::xam_get_execution_id),
    (
        "XamUserGetMembershipTierFromXUID",
        user::xam_user_get_membership_tier_from_xuid,
    ),
    (
        "XamUserGetOnlineCountryFromXUID",
        user::xam_user_get_online_country_from_xuid,
    ),
    (
        "XamUserGetOnlineLanguageFromXUID",
        user::xam_user_get_online_language_from_xuid,
    ),
    ("XamUserGetName", user::xam_user_get_name),
    ("XamUserGetSigninInfo", user::xam_user_get_signin_info),
    ("XamUserReadProfileSettings", user::xam_user_read_profile_settings),
    (
        "XamContentCreateEnumerator",
        content::xam_content_create_enumerator,
    ),
    ("XamEnumerate", content::xam_enumerate),
    (
        "XamUserCreateAchievementEnumerator",
        content::xam_user_create_achievement_enumerator,
    ),
    (
        "XamCreateEnumeratorHandle",
        content::xam_create_enumerator_handle,
    ),
    (
        "XamGetPrivateEnumStructureFromHandle",
        content::xam_get_private_enum_structure_from_handle,
    ),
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
    ("XamContentCreateEx", content::xam_content_create_ex),
    ("XamContentDelete", content::xam_content_delete),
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
