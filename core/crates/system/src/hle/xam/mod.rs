// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! xam.xex: system services of the dashboard library, one module per area.

#[cfg(test)]
mod batch_tests;
mod content;
mod heap;
pub(crate) mod input;
mod loader;
mod messages;
mod net;
mod notify;
mod overlapped;
mod task;
mod ui;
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
    (
        "XamSessionCreateHandle",
        messages::xam_session_create_handle,
    ),
    ("XMsgInProcessCall", messages::x_msg_in_process_call),
    ("XMsgSendMessage", messages::x_msg_send_message),
    ("XGetVideoMode", video::x_get_video_mode),
    ("XGetAVPack", video::x_get_av_pack),
    ("XGetVideoCapabilities", video::x_get_video_capabilities),
    ("XGetDisplaySize", video::x_get_display_size),
    ("XGetGameRegion", video::x_get_game_region),
    ("XGetLanguage", video::x_get_language),
    ("XamGetLocale", video::xam_get_locale),
    (
        "XamGetActiveDashAppInfo",
        video::xam_get_active_dash_app_info,
    ),
    ("XamGetLocaleEx", video::xam_get_locale),
    ("XNotifyPositionUI", notify::x_notify_position_ui),
    (
        "XamUserWriteProfileSettings",
        user::xam_user_write_profile_settings,
    ),
    ("XamGetSystemVersion", loader::xam_get_system_version),
    ("XamAlloc", heap::xam_alloc),
    ("XamFree", heap::xam_free),
    ("NetDll_WSACreateEvent", net::wsa_create_event),
    ("NetDll_WSACloseEvent", net::wsa_close_event),
    ("NetDll_WSAResetEvent", net::wsa_reset_event),
    ("NetDll_XNetStartup", net::xnet_startup),
    ("NetDll_XNetRandom", net::xnet_random),
    ("NetDll_XNetCleanup", net::net_cleanup),
    ("NetDll_WSAStartup", net::wsa_startup),
    ("NetDll_WSACleanup", net::net_cleanup),
    ("NetDll_XNetGetTitleXnAddr", net::xnet_get_title_xn_addr),
    ("NetDll_XNetGetDebugXnAddr", net::xnet_get_title_xn_addr),
    (
        "NetDll_XNetGetEthernetLinkStatus",
        net::xnet_get_ethernet_link_status,
    ),
    (
        "NetDll_XNetXnAddrToMachineId",
        net::xnet_xn_addr_to_machine_id,
    ),
    ("XNetLogonGetTitleID", net::xnet_logon_get_title_id),
    ("NetDll_socket", net::socket),
    ("NetDll_closesocket", net::closesocket),
    ("NetDll_shutdown", net::socket_setup),
    ("NetDll_ioctlsocket", net::socket_setup),
    ("NetDll_setsockopt", net::socket_setup),
    ("NetDll_getsockopt", net::socket_setup),
    ("NetDll_getsockname", net::socket_setup),
    ("NetDll_getpeername", net::socket_call),
    ("NetDll_bind", net::socket_setup),
    ("NetDll_connect", net::socket_call),
    ("NetDll_listen", net::socket_call),
    ("NetDll_accept", net::socket_call),
    ("NetDll_select", net::select),
    ("NetDll_recv", net::socket_call),
    ("NetDll_recvfrom", net::socket_call),
    ("NetDll_send", net::socket_call),
    ("NetDll_sendto", net::socket_call),
    ("NetDll_WSARecv", net::socket_call),
    ("NetDll_WSARecvFrom", net::socket_call),
    ("NetDll_WSASend", net::socket_call),
    ("NetDll_WSASendTo", net::socket_call),
    (
        "NetDll_WSAGetOverlappedResult",
        net::wsa_get_overlapped_result,
    ),
    ("NetDll___WSAFDIsSet", net::wsa_fd_is_set),
    ("NetDll_inet_addr", net::inet_addr),
    ("NetDll_XNetRegisterKey", net::xnet_refused),
    ("NetDll_XNetXnAddrToInAddr", net::xnet_refused),
    ("NetDll_XNetInAddrToXnAddr", net::xnet_refused),
    ("NetDll_XNetConnect", net::xnet_refused),
    ("NetDll_XNetQosListen", net::xnet_refused),
    ("NetDll_XNetServerToInAddr", net::xnet_refused),
    ("NetDll_XNetDnsLookup", net::xnet_refused),
    ("NetDll_XNetQosLookup", net::xnet_refused),
    ("NetDll_XNetQosGetListenStats", net::xnet_refused),
    ("NetDll_XNetDnsRelease", net::xnet_undone),
    (
        "NetDll_XNetSetSystemLinkPort",
        net::xnet_set_system_link_port,
    ),
    ("NetDll_XNetQosRelease", net::xnet_undone),
    ("NetDll_XNetUnregisterKey", net::xnet_undone),
    ("NetDll_XNetUnregisterInAddr", net::xnet_undone),
    ("NetDll_XNetGetConnectStatus", net::xnet_get_connect_status),
    ("NetDll_WSAGetLastError", net::wsa_get_last_error),
    ("NetDll_XHttpStartup", net::xhttp_startup),
    ("XamResetInactivity", ui::xam_reset_inactivity),
    ("XamContentSetThumbnail", content::xam_content_set_thumbnail),
    ("XamContentGetThumbnail", content::xam_content_get_thumbnail),
    (
        "XamEnableInactivityProcessing",
        ui::xam_enable_inactivity_processing,
    ),
    ("XamGetLanguage", video::xam_get_language),
    ("XamShowFriendsUI", ui::xam_show_closed_at_once),
    (
        "XamShowMarketplaceDownloadItemsUI",
        ui::xam_show_closed_at_once,
    ),
    ("NetDll_XHttpShutdown", net::xhttp_shutdown),
    ("NetDll_XHttpOpen", net::xhttp_open),
    ("NetDll_XHttpCloseHandle", net::xhttp_close_handle),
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
    (
        "XamUserReadProfileSettings",
        user::xam_user_read_profile_settings,
    ),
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
    ("XamContentGetCreator", content::xam_content_get_creator),
    ("XamContentFlush", content::xam_content_flush),
    ("XamContentOpenFile", content::xam_content_open_file),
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
    ("XamUserGetDeviceContext", user::xam_user_get_device_context),
    ("XamLrcLogError", net::xam_lrc_log_error),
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
        "XamVoiceIsActiveProcess",
        input::xam_voice_is_active_process,
    ),
    ("XamVoiceCreate", input::xam_voice_create),
    ("XamNuiGetDeviceStatus", input::xam_nui_get_device_status),
    ("XamNuiCameraElevationGetAngle", input::xam_nui_unavailable),
    ("XamNuiCameraElevationSetAngle", input::xam_nui_unavailable),
    (
        "XamNuiCameraElevationStopMovement",
        input::xam_nui_unavailable,
    ),
    ("XamNuiCameraRememberFloor", input::xam_nui_unavailable),
    ("XamNuiCameraTiltGetStatus", input::xam_nui_unavailable),
    ("XamNuiCameraTiltReportStatus", input::xam_nui_unavailable),
    ("XamNuiCameraTiltSetCallback", input::xam_nui_unavailable),
    ("XamNuiIdentityGetSessionId", input::xam_nui_unavailable),
    ("XamUserNuiEnableBiometric", input::xam_nui_unavailable),
    ("XamUserNuiGetEnrollmentIndex", input::xam_nui_unavailable),
    ("XamUserNuiGetUserIndex", input::xam_nui_unavailable),
    ("XamShowMessageBoxUI", ui::xam_show_message_box_ui),
    // The Ex form adds a trailing argument (a completion callback, unused here)
    ("XamShowMessageBoxUIEx", ui::xam_show_message_box_ui),
    ("XamShowKeyboardUI", ui::xam_show_keyboard_ui),
    ("XamShowGamerCardUIForXUID", ui::xam_show_closed_at_once),
    ("XamShowAchievementsUI", ui::xam_show_closed_at_once),
    ("XamShowMarketplaceUI", ui::xam_show_closed_at_once),
    ("XamShowDirtyDiscErrorUI", ui::xam_show_dirty_disc_error_ui),
    ("XamUserAreUsersFriends", ui::xam_user_are_users_friends),
    ("XamReadTileToTexture", ui::xam_read_tile_to_texture),
    ("XamParseGamerTileKey", ui::xam_parse_gamer_tile_key),
    (
        "XamLoaderTerminateTitle",
        loader::xam_loader_terminate_title,
    ),
    ("XamLoaderLaunchTitle", loader::xam_loader_launch_title),
    ("XamTaskSchedule", task::xam_task_schedule),
    (
        "XamGetOverlappedResult",
        overlapped::xam_get_overlapped_result,
    ),
    (
        "XMsgCompleteIORequest",
        overlapped::x_msg_complete_io_request,
    ),
    (
        "XamSessionRefObjByHandle",
        net::xam_session_ref_obj_by_handle,
    ),
    ("XamVoiceHeadsetPresent", input::xam_voice_headset_present),
    ("XamVoiceClose", input::xam_voice_nothing),
    ("XamVoiceSubmitPacket", input::xam_voice_nothing),
    ("XamXStudioRequest", messages::xam_xstudio_request),
    ("XamShowSigninUI", ui::xam_show_signin_ui),
    (
        "XamLoaderGetLaunchDataSize",
        loader::xam_loader_get_launch_data_size,
    ),
    ("XamLoaderGetLaunchData", loader::xam_loader_get_launch_data),
    ("XamLoaderSetLaunchData", loader::xam_loader_set_launch_data),
];
