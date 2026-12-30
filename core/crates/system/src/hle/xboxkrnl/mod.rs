// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! xboxkrnl.exe: the kernel's exports, one module per subsystem.

#[cfg(test)]
mod batch_tests;
pub(crate) mod critical_section;
pub(crate) mod critical_section_routines;
mod crypt;
mod debug;
mod devices;
mod dpc;
mod errors;
pub(crate) mod executable;
pub(crate) mod files;
mod io_completion;
mod irql;
mod lzx;
mod memory;
mod nt_status_table;
mod physical;
mod pool;
mod printf;
pub(super) mod process;
mod public_key;
mod rtl_memory;
mod slist;
mod smc;
mod statistics;
pub(crate) mod strings;
pub(crate) mod sync;
mod threads;
mod time;
mod timers;
mod tls;
pub(crate) mod user_mode;
mod video;
pub(crate) mod xaudio;
mod xconfig;
pub(crate) mod xma;

use super::Function;

pub const FUNCTIONS: &[(&str, Function)] = &[
    ("KeCreateUserMode", user_mode::ke_create_user_mode),
    (
        "KeFlushUserModeCurrentTb",
        user_mode::ke_flush_user_mode_current_tb,
    ),
    ("KeEnterUserMode", user_mode::ke_enter_user_mode),
    ("KeLeaveUserMode", user_mode::ke_leave_user_mode),
    ("KeContextFromKframes", user_mode::ke_context_from_kframes),
    (
        "KeGetImagePageTableEntry",
        user_mode::ke_get_image_page_table_entry,
    ),
    (
        "NtAllocateVirtualMemory",
        memory::nt_allocate_virtual_memory,
    ),
    ("NtFreeVirtualMemory", memory::nt_free_virtual_memory),
    ("NtQueryVirtualMemory", memory::nt_query_virtual_memory),
    (
        "KeGetCurrentProcessType",
        process::ke_get_current_process_type,
    ),
    (
        "KeSetCurrentProcessType",
        process::ke_set_current_process_type,
    ),
    (
        "VdSetDisplayModeOverride",
        video::vd_set_display_mode_override,
    ),
    (
        "RtlInitializeCriticalSection",
        critical_section::rtl_initialize_critical_section,
    ),
    (
        "RtlInitializeCriticalSectionAndSpinCount",
        critical_section::rtl_initialize_critical_section_and_spin_count,
    ),
    (
        "RtlEnterCriticalSection",
        critical_section::rtl_enter_critical_section,
    ),
    (
        "RtlTryEnterCriticalSection",
        critical_section::rtl_try_enter_critical_section,
    ),
    (
        "RtlLeaveCriticalSection",
        critical_section::rtl_leave_critical_section,
    ),
    (
        "ExInitializeReadWriteLock",
        sync::ex_initialize_read_write_lock,
    ),
    (
        "ExAcquireReadWriteLockExclusive",
        sync::ex_acquire_read_write_lock_exclusive,
    ),
    ("ExReleaseReadWriteLock", sync::ex_release_read_write_lock),
    ("KeTlsAlloc", tls::ke_tls_alloc),
    ("KeTlsFree", tls::ke_tls_free),
    ("KeTlsGetValue", tls::ke_tls_get_value),
    ("KeTlsSetValue", tls::ke_tls_set_value),
    ("KeQuerySystemTime", time::ke_query_system_time),
    ("MmQueryStatistics", statistics::mm_query_statistics),
    (
        "MmAllocatePhysicalMemoryEx",
        physical::mm_allocate_physical_memory_ex,
    ),
    ("MmFreePhysicalMemory", physical::mm_free_physical_memory),
    ("MmGetPhysicalAddress", physical::mm_get_physical_address),
    (
        "KeQueryPerformanceFrequency",
        time::ke_query_performance_frequency,
    ),
    ("XexGetModuleHandle", executable::xex_get_module_handle),
    ("XexGetModuleSection", executable::xex_get_module_section),
    ("XexLoadImage", executable::xex_load_image),
    (
        "XexGetProcedureAddress",
        executable::xex_get_procedure_address,
    ),
    ("XexUnloadImage", executable::xex_unload_image),
    ("XeKeysObscureKey", crypt::xe_keys_obscure_key),
    ("XeCryptRandom", crypt::xe_crypt_random),
    ("XeCryptAesKey", crypt::xe_crypt_aes_key),
    ("XeCryptAesCbc", crypt::xe_crypt_aes_cbc),
    ("XeKeysAesCbcUsingKey", crypt::xe_keys_aes_cbc_using_key),
    ("XeCryptSha", crypt::xe_crypt_sha),
    ("XeCryptBnQw_SwapDwQwLeBe", public_key::swap_dw_qw_le_be),
    ("XeCryptBnQwNeRsaPubCrypt", public_key::rsa_pub_crypt),
    ("XeCryptBnDwLePkcs1Verify", public_key::pkcs1_verify),
    ("KeBugCheck", debug::ke_bug_check),
    ("KeBugCheckEx", debug::ke_bug_check_ex),
    ("HalSendSMCMessage", smc::send),
    ("HalReturnToFirmware", debug::hal_return_to_firmware),
    ("DbgPrint", debug::dbg_print),
    ("DbgBreakPoint", debug::dbg_break_point),
    ("KeLockL2", debug::ke_l2_lock),
    ("KeUnlockL2", debug::ke_l2_lock),
    ("RtlCaptureContext", debug::exception_machinery),
    ("RtlUnwind", debug::exception_machinery),
    ("__C_specific_handler", debug::exception_machinery),
    ("ObCreateSymbolicLink", devices::ob_create_symbolic_link),
    ("ObDeleteSymbolicLink", devices::ob_delete_symbolic_link),
    ("ObReferenceObject", devices::ob_reference_object),
    ("ObIsTitleObject", devices::ob_is_title_object),
    ("IoCreateDevice", devices::io_create_device),
    ("IoDeleteDevice", devices::io_nothing),
    ("IoCompleteRequest", devices::io_nothing),
    ("IoSetShareAccess", devices::io_nothing),
    ("IoRemoveShareAccess", devices::io_nothing),
    ("IoCheckShareAccess", devices::io_check_share_access),
    ("IoInvalidDeviceRequest", devices::io_invalid_device_request),
    ("StfsCreateDevice", devices::stfs_device),
    ("StfsControlDevice", devices::stfs_device),
    ("RtlCompareStringN", strings::rtl_compare_string_n),
    ("RtlUpcaseUnicodeChar", strings::rtl_upcase_unicode_char),
    ("NtProtectVirtualMemory", memory::nt_protect_virtual_memory),
    ("NtQueueApcThread", threads::nt_queue_apc_thread),
    (
        "RtlImageXexHeaderField",
        executable::rtl_image_xex_header_field,
    ),
    ("XeCryptShaInit", crypt::xe_crypt_sha_init),
    ("XeCryptShaUpdate", crypt::xe_crypt_sha_update),
    ("XeCryptShaFinal", crypt::xe_crypt_sha_final),
    ("XeCryptSha256Init", crypt::xe_crypt_sha256_init),
    ("XeCryptSha256Update", crypt::xe_crypt_sha256_update),
    ("XeCryptSha256Final", crypt::xe_crypt_sha256_final),
    (
        "XexCheckExecutablePrivilege",
        executable::xex_check_executable_privilege,
    ),
    ("ExCreateThread", threads::ex_create_thread),
    ("MmMapIoSpace", physical::mm_map_io_space),
    ("KeInitializeDpc", dpc::ke_initialize_dpc),
    ("KeInsertQueueDpc", dpc::ke_insert_queue_dpc),
    (
        "ExRegisterTitleTerminateNotification",
        process::ex_register_title_terminate_notification,
    ),
    (
        "FscSetCacheElementCount",
        files::fsc_set_cache_element_count,
    ),
    (
        "NtQueryVolumeInformationFile",
        files::nt_query_volume_information_file,
    ),
    ("NtQueryDirectoryFile", files::nt_query_directory_file),
    ("NtFlushBuffersFile", files::nt_flush_buffers_file),
    ("NtCancelIoFile", files::nt_cancel_io_file),
    ("NtReadFileScatter", files::nt_read_file_scatter),
    ("RtlRaiseException", process::rtl_raise_exception),
    ("LDICreateDecompression", lzx::ldi_create_decompression),
    ("LDIDecompress", lzx::ldi_decompress),
    ("LDIResetDecompression", lzx::ldi_reset_decompression),
    ("LDIDestroyDecompression", lzx::ldi_destroy_decompression),
    ("sprintf", printf::sprintf),
    ("_snprintf", printf::snprintf),
    ("vsprintf", printf::vsprintf),
    ("_vsnprintf", printf::vsnprintf),
    ("vswprintf", printf::vswprintf),
    ("_snwprintf", printf::snwprintf),
    ("swprintf", printf::swprintf),
    ("_vscprintf", printf::vscprintf),
    ("_vscwprintf", printf::vscwprintf),
    ("PsCamDeviceRequest", process::ps_cam_device_request),
    ("EtxProducerRegister", process::etx_producer),
    ("EtxProducerUnregister", process::etx_producer),
    ("EtxProducerLog", process::etx_producer),
    ("EtxProducerLogV", process::etx_producer),
    ("RtlTimeToTimeFields", time::rtl_time_to_time_fields),
    ("RtlTimeFieldsToTime", time::rtl_time_fields_to_time),
    (
        "InterlockedPushEntrySList",
        slist::interlocked_push_entry_s_list,
    ),
    (
        "InterlockedPopEntrySList",
        slist::interlocked_pop_entry_s_list,
    ),
    ("InterlockedFlushSList", slist::interlocked_flush_s_list),
    (
        "RtlMultiByteToUnicodeN",
        strings::rtl_multi_byte_to_unicode_n,
    ),
    (
        "RtlUnicodeToMultiByteN",
        strings::rtl_unicode_to_multi_byte_n,
    ),
    ("MmSetAddressProtect", memory::mm_set_address_protect),
    ("MmQueryAllocationSize", physical::mm_query_allocation_size),
    ("KeEnableFpuExceptions", threads::ke_enable_fpu_exceptions),
    ("ExTerminateThread", threads::ex_terminate_thread),
    ("MmCreateKernelStack", threads::mm_create_kernel_stack),
    ("MmDeleteKernelStack", threads::mm_delete_kernel_stack),
    (
        "KeSetCurrentStackPointers",
        threads::ke_set_current_stack_pointers,
    ),
    ("KeResumeThread", threads::ke_resume_thread),
    ("KeSuspendThread", threads::ke_suspend_thread),
    ("NtResumeThread", threads::nt_resume_thread),
    ("NtSuspendThread", threads::nt_suspend_thread),
    (
        "KeSetBasePriorityThread",
        threads::ke_set_base_priority_thread,
    ),
    (
        "KeQueryBasePriorityThread",
        threads::ke_query_base_priority_thread,
    ),
    ("KeSetAffinityThread", threads::ke_set_affinity_thread),
    (
        "KeSetDisableBoostThread",
        threads::ke_set_disable_boost_thread,
    ),
    ("NtYieldExecution", threads::nt_yield_execution),
    ("KeWaitForSingleObject", sync::ke_wait_for_single_object),
    (
        "KeWaitForMultipleObjects",
        sync::ke_wait_for_multiple_objects,
    ),
    (
        "NtWaitForSingleObjectEx",
        sync::nt_wait_for_single_object_ex,
    ),
    (
        "NtWaitForMultipleObjectsEx",
        sync::nt_wait_for_multiple_objects_ex,
    ),
    ("KeDelayExecutionThread", sync::ke_delay_execution_thread),
    (
        "NtSignalAndWaitForSingleObjectEx",
        sync::nt_signal_and_wait_for_single_object_ex,
    ),
    ("NtCreateIoCompletion", io_completion::create),
    ("NtRemoveIoCompletion", io_completion::remove),
    ("NtSetIoCompletion", io_completion::set),
    ("NtQueryIoCompletion", io_completion::query),
    ("NtCreateEvent", sync::nt_create_event),
    ("NtSetEvent", sync::nt_set_event),
    ("NtClearEvent", sync::nt_clear_event),
    ("NtPulseEvent", sync::nt_pulse_event),
    ("KeSetEvent", sync::ke_set_event),
    ("KeResetEvent", sync::ke_reset_event),
    ("NtCreateSemaphore", sync::nt_create_semaphore),
    ("NtReleaseSemaphore", sync::nt_release_semaphore),
    ("KeInitializeSemaphore", sync::ke_initialize_semaphore),
    ("KeReleaseSemaphore", sync::ke_release_semaphore),
    ("NtCreateMutant", sync::nt_create_mutant),
    ("NtReleaseMutant", sync::nt_release_mutant),
    ("KeReleaseMutant", sync::ke_release_mutant),
    ("NtClose", sync::nt_close),
    (
        "ObReferenceObjectByHandle",
        sync::ob_reference_object_by_handle,
    ),
    ("ObDereferenceObject", sync::ob_dereference_object),
    ("ObOpenObjectByName", sync::ob_open_object_by_name),
    ("ObOpenObjectByPointer", sync::ob_open_object_by_pointer),
    (
        "ObLookupThreadByThreadId",
        threads::ob_lookup_thread_by_thread_id,
    ),
    ("NtDuplicateObject", sync::nt_duplicate_object),
    ("NtCreateTimer", timers::nt_create_timer),
    ("NtSetTimerEx", timers::nt_set_timer_ex),
    ("NtCancelTimer", timers::nt_cancel_timer),
    ("RtlInitAnsiString", strings::rtl_init_ansi_string),
    ("RtlInitUnicodeString", strings::rtl_init_unicode_string),
    ("RtlFreeAnsiString", strings::rtl_free_string),
    ("RtlFreeUnicodeString", strings::rtl_free_string),
    (
        "RtlAnsiStringToUnicodeString",
        strings::rtl_ansi_string_to_unicode_string,
    ),
    (
        "RtlUnicodeStringToAnsiString",
        strings::rtl_unicode_string_to_ansi_string,
    ),
    ("NtCreateFile", files::nt_create_file),
    ("NtOpenFile", files::nt_open_file),
    ("NtReadFile", files::nt_read_file),
    ("NtQueryInformationFile", files::nt_query_information_file),
    ("NtSetInformationFile", files::nt_set_information_file),
    ("NtWriteFile", files::nt_write_file),
    ("NtWriteFileGather", files::nt_write_file_gather),
    (
        "NtQueryFullAttributesFile",
        files::nt_query_full_attributes_file,
    ),
    ("RtlNtStatusToDosError", errors::rtl_nt_status_to_dos_error),
    ("XMACreateContext", xma::xma_create_context),
    ("XMAReleaseContext", xma::xma_release_context),
    ("XMAEnableContext", xma::xma_enable_context),
    ("XMADisableContext", xma::xma_disable_context),
    ("XMABlockWhileInUse", xma::xma_block_while_in_use),
    ("XMAInitializeContext", xma::xma_initialize_context),
    ("XMASetInputBuffer0", xma::xma_set_input_buffer0),
    ("XMASetInputBuffer1", xma::xma_set_input_buffer1),
    ("XMASetInputBuffer0Valid", xma::xma_set_input_buffer0_valid),
    ("XMASetInputBuffer1Valid", xma::xma_set_input_buffer1_valid),
    ("XMAIsInputBuffer0Valid", xma::xma_is_input_buffer0_valid),
    ("XMAIsInputBuffer1Valid", xma::xma_is_input_buffer1_valid),
    ("XMASetOutputBufferValid", xma::xma_set_output_buffer_valid),
    ("XMAIsOutputBufferValid", xma::xma_is_output_buffer_valid),
    (
        "XMAGetOutputBufferReadOffset",
        xma::xma_get_output_buffer_read_offset,
    ),
    (
        "XMAGetOutputBufferWriteOffset",
        xma::xma_get_output_buffer_write_offset,
    ),
    (
        "XMASetOutputBufferReadOffset",
        xma::xma_set_output_buffer_read_offset,
    ),
    (
        "XMASetInputBufferReadOffset",
        xma::xma_set_input_buffer_read_offset,
    ),
    (
        "XMAGetInputBufferReadOffset",
        xma::xma_get_input_buffer_read_offset,
    ),
    ("XMASetLoopData", xma::xma_set_loop_data),
    ("KeRaiseIrqlToDpcLevel", irql::ke_raise_irql_to_dpc_level),
    ("KfRaiseIrql", irql::kf_raise_irql),
    ("KfLowerIrql", irql::kf_lower_irql),
    ("KfAcquireSpinLock", irql::kf_acquire_spin_lock),
    ("KfReleaseSpinLock", irql::kf_release_spin_lock),
    (
        "KeAcquireSpinLockAtRaisedIrql",
        irql::ke_acquire_spin_lock_at_raised_irql,
    ),
    (
        "KeTryToAcquireSpinLockAtRaisedIrql",
        irql::ke_try_to_acquire_spin_lock_at_raised_irql,
    ),
    (
        "KeReleaseSpinLockFromRaisedIrql",
        irql::ke_release_spin_lock_from_raised_irql,
    ),
    (
        "XAudioRegisterRenderDriverClient",
        xaudio::x_audio_register_render_driver_client,
    ),
    (
        "XAudioUnregisterRenderDriverClient",
        xaudio::x_audio_unregister_render_driver_client,
    ),
    ("XAudioGetSpeakerConfig", xaudio::x_audio_get_speaker_config),
    (
        "XAudioSubmitRenderDriverFrame",
        xaudio::x_audio_submit_render_driver_frame,
    ),
    (
        "XAudioGetVoiceCategoryVolumeChangeMask",
        xaudio::x_audio_get_voice_category_volume_change_mask,
    ),
    (
        "XAudioGetVoiceCategoryVolume",
        xaudio::x_audio_get_voice_category_volume,
    ),
    (
        "XAudioQueryDriverPerformance",
        xaudio::x_audio_query_driver_performance,
    ),
    ("ExGetXConfigSetting", xconfig::ex_get_x_config_setting),
    ("ExAllocatePool", pool::ex_allocate_pool),
    ("ExAllocatePoolWithTag", pool::ex_allocate_pool_with_tag),
    (
        "ExAllocatePoolTypeWithTag",
        pool::ex_allocate_pool_type_with_tag,
    ),
    ("ExFreePool", pool::ex_free_pool),
    ("ExQueryPoolBlockSize", pool::ex_query_pool_block_size),
    ("VdInitializeEngines", video::vd_initialize_engines),
    ("VdShutdownEngines", video::vd_shutdown_engines),
    (
        "VdSetGraphicsInterruptCallback",
        video::vd_set_graphics_interrupt_callback,
    ),
    (
        "VdSetSystemCommandBuffer",
        video::vd_set_system_command_buffer,
    ),
    (
        "VdSetSystemCommandBufferGpuIdentifierAddress",
        video::vd_set_system_command_buffer_gpu_identifier_address,
    ),
    ("VdInitializeRingBuffer", video::vd_initialize_ring_buffer),
    (
        "VdEnableRingBufferRPtrWriteBack",
        video::vd_enable_ring_buffer_rptr_write_back,
    ),
    (
        "VdGetSystemCommandBuffer",
        video::vd_get_system_command_buffer,
    ),
    ("VdSwap", video::vd_swap),
    ("VdPersistDisplay", video::vd_persist_display),
    ("KiApcNormalRoutineNop_0", video::vd_prepare_me_init),
    ("VdQueryVideoMode", video::vd_query_video_mode),
    ("VdQueryVideoFlags", video::vd_query_video_flags),
    (
        "VdCallGraphicsNotificationRoutines",
        video::vd_call_graphics_notification_routines,
    ),
    ("VdGetGraphicsAsicID", video::vd_get_graphics_asic_id),
    ("VdInitializeEDRAM", video::vd_hardware_setup_succeeds),
    ("VdRetrainEDRAM", video::vd_hardware_setup_succeeds),
    ("VdRetrainEDRAMWorker", video::vd_hardware_setup_succeeds),
    (
        "VdEnableDisableClockGating",
        video::vd_hardware_setup_succeeds,
    ),
    (
        "VdIsHSIOTrainingSucceeded",
        video::vd_is_hsio_training_succeeded,
    ),
    (
        "VdGetCurrentDisplayGamma",
        video::vd_get_current_display_gamma,
    ),
    ("MmQueryAddressProtect", memory::mm_query_address_protect),
    ("VdSetDisplayMode", video::vd_set_display_mode),
    (
        "VdGetCurrentDisplayInformation",
        video::vd_get_current_display_information,
    ),
    ("RtlFillMemoryUlong", rtl_memory::rtl_fill_memory_ulong),
    ("RtlFillMemory", rtl_memory::rtl_fill_memory),
    ("RtlZeroMemory", rtl_memory::rtl_zero_memory),
    ("RtlCopyMemory", rtl_memory::rtl_move_memory),
    ("RtlMoveMemory", rtl_memory::rtl_move_memory),
    ("RtlCompareMemory", rtl_memory::rtl_compare_memory),
    (
        "RtlCompareMemoryUlong",
        rtl_memory::rtl_compare_memory_ulong,
    ),
    (
        "VdInitializeScalerCommandBuffer",
        video::vd_initialize_scaler_command_buffer,
    ),
    ("KeEnterCriticalRegion", threads::ke_enter_critical_region),
    ("KeLeaveCriticalRegion", threads::ke_leave_critical_region),
    ("XUsbcamGetState", process::x_usbcam_get_state),
    ("XUsbcamSetConfig", process::x_usbcam_set_config),
    ("XAudioEnableDucker", xaudio::x_audio_enable_ducker),
    ("XAudioGetDuckerLevel", xaudio::x_audio_get_ducker_level),
    (
        "XAudioGetDuckerThreshold",
        xaudio::x_audio_get_ducker_threshold,
    ),
    (
        "XAudioGetDuckerAttackTime",
        xaudio::x_audio_get_ducker_attack_time,
    ),
    (
        "XAudioGetDuckerReleaseTime",
        xaudio::x_audio_get_ducker_release_time,
    ),
    (
        "XAudioGetDuckerHoldTime",
        xaudio::x_audio_get_ducker_hold_time,
    ),
    ("IoDismountVolume", devices::io_dismount_volume),
    ("IoDismountVolumeByFileHandle", devices::io_dismount_volume),
    ("NtDeviceIoControlFile", files::nt_device_io_control_file),
    ("XeCryptSha384Init", crypt::xe_crypt_sha384_init),
    ("XeCryptSha384Update", crypt::xe_crypt_sha384_update),
    ("XeCryptSha384Final", crypt::xe_crypt_sha384_final),
    ("XeCryptSha512Init", crypt::xe_crypt_sha512_init),
    ("XeCryptSha512Update", crypt::xe_crypt_sha512_update),
    ("XeCryptSha512Final", crypt::xe_crypt_sha512_final),
];
