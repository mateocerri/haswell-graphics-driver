//! The D3DKMT and Win32 declarations used, laid out as in the Windows SDK. The
//! sizes and offsets asserted at the end were printed by a C program from
//! d3dkmthk.h.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

pub type Handle = u32;
pub type NtStatus = i32;

pub const STATUS_PENDING: NtStatus = 0x103;
pub const KMTQAITYPE_UMD_DRIVER_VERSION: u32 = 18;
pub const KMTQAITYPE_PHYSICALADAPTERDEVICEIDS: u32 = 31;
pub const CLIENTHINT_DX12: u32 = 12;
pub const MONITORED_FENCE: u32 = 5;
pub const DEVICESTATE_EXECUTION: u32 = 1;
pub const DEVICEEXECUTION_ACTIVE: u32 = 1;
pub const WAIT_OBJECT_0: u32 = 0;
pub const MEM_COMMIT_RESERVE: u32 = 0x3000;
pub const PAGE_READWRITE: u32 = 4;
pub const MEM_RELEASE: u32 = 0x8000;

/// The argument of the calls that destroy or close one object.
#[repr(C)]
pub struct OneHandle {
    pub handle: Handle,
}

#[repr(C)]
pub struct Unlock2 {
    pub hDevice: Handle,
    pub hAllocation: Handle,
}

#[repr(C)]
pub struct FreeGpuVirtualAddress {
    pub hAdapter: Handle,
    pub BaseAddress: u64,
    pub Size: u64,
}

#[repr(C)]
pub struct DestroyAllocation2 {
    pub hDevice: Handle,
    pub hResource: Handle,
    pub phAllocationList: *const Handle,
    pub AllocationCount: u32,
    pub Flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AdapterInfo {
    pub hAdapter: Handle,
    pub AdapterLuid: [u32; 2],
    pub NumOfSources: u32,
    pub bPrecisePresentRegionsPreferred: i32,
}

#[repr(C)]
pub struct EnumAdapters2 {
    pub NumAdapters: u32,
    pub pAdapters: *mut AdapterInfo,
}

#[repr(C)]
pub struct QueryAdapterInfo {
    pub hAdapter: Handle,
    pub Type: u32,
    pub pPrivateDriverData: *mut c_void,
    pub PrivateDriverDataSize: u32,
}

#[repr(C)]
#[derive(Default)]
pub struct QueryDeviceIds {
    pub PhysicalAdapterIndex: u32,
    pub VendorID: u32,
    pub DeviceID: u32,
    pub SubVendorID: u32,
    pub SubSystemID: u32,
    pub RevisionID: u32,
    pub BusType: u32,
}

#[repr(C)]
pub struct CreateDevice {
    pub hAdapter: u64,
    pub Flags: u32,
    pub hDevice: Handle,
    pub pCommandBuffer: *mut c_void,
    pub CommandBufferSize: u32,
    pub pAllocationList: *mut c_void,
    pub AllocationListSize: u32,
    pub pPatchLocationList: *mut c_void,
    pub PatchLocationListSize: u32,
}

#[repr(C)]
pub struct CreatePagingQueue {
    pub hDevice: Handle,
    pub Priority: i32,
    pub hPagingQueue: Handle,
    pub hSyncObject: Handle,
    pub FenceValueCPUVirtualAddress: *mut c_void,
    pub PhysicalAdapterIndex: u32,
}

#[repr(C)]
pub struct CreateContextVirtual {
    pub hDevice: Handle,
    pub NodeOrdinal: u32,
    pub EngineAffinity: u32,
    pub Flags: u32,
    pub pPrivateDriverData: *mut c_void,
    pub PrivateDriverDataSize: u32,
    pub ClientHint: u32,
    pub hContext: Handle,
}

#[repr(C)]
pub struct CreateSynchronizationObject2 {
    pub hDevice: Handle,
    /// D3DDDI_SYNCHRONIZATIONOBJECTINFO2: the type in the low half of the first
    /// element, the rest zero.
    pub Info: [u64; 10],
    pub hSyncObject: Handle,
}

#[repr(C)]
pub struct AllocationInfo2 {
    pub hAllocation: Handle,
    pub pSystemMem: *const c_void,
    pub pPrivateDriverData: *mut c_void,
    pub PrivateDriverDataSize: u32,
    pub VidPnSourceId: u32,
    pub Flags: u32,
    pub GpuVirtualAddress: u64,
    pub Priority: u64,
    pub Reserved: [u64; 5],
}

#[repr(C)]
pub struct CreateAllocation {
    pub hDevice: Handle,
    pub hResource: Handle,
    pub hGlobalShare: Handle,
    pub pPrivateRuntimeData: *const c_void,
    pub PrivateRuntimeDataSize: u32,
    pub pPrivateDriverData: *const c_void,
    pub PrivateDriverDataSize: u32,
    pub NumAllocations: u32,
    pub pAllocationInfo2: *mut AllocationInfo2,
    pub Flags: u32,
    pub hPrivateRuntimeResourceHandle: *mut c_void,
}

#[repr(C)]
pub struct MakeResident {
    pub hPagingQueue: Handle,
    pub NumAllocations: u32,
    pub AllocationList: *const Handle,
    pub PriorityList: *const u32,
    pub Flags: u32,
    pub PagingFenceValue: u64,
    pub NumBytesToTrim: u64,
}

#[repr(C)]
pub struct MapGpuVirtualAddress {
    pub hPagingQueue: Handle,
    pub BaseAddress: u64,
    pub MinimumAddress: u64,
    pub MaximumAddress: u64,
    pub hAllocation: Handle,
    pub OffsetInPages: u64,
    pub SizeInPages: u64,
    pub Protection: u64,
    pub DriverProtection: u64,
    pub Reserved0: u32,
    pub Reserved1: u64,
    pub VirtualAddress: u64,
    pub PagingFenceValue: u64,
}

#[repr(C)]
pub struct Lock2 {
    pub hDevice: Handle,
    pub hAllocation: Handle,
    pub Flags: u32,
    pub pData: *mut c_void,
}

#[repr(C)]
pub struct SubmitCommand {
    pub Commands: u64,
    pub CommandLength: u32,
    pub Flags: u32,
    pub PresentHistoryToken: u64,
    pub BroadcastContextCount: u32,
    pub BroadcastContext: [Handle; 64],
    pub pPrivateDriverData: *mut c_void,
    pub PrivateDriverDataSize: u32,
    pub NumPrimaries: u32,
    pub WrittenPrimaries: [Handle; 16],
    pub NumHistoryBuffers: u32,
    pub HistoryBufferArray: *mut Handle,
}

#[repr(C)]
pub struct SignalFromGpu {
    pub hContext: Handle,
    pub ObjectCount: u32,
    pub ObjectHandleArray: *const Handle,
    pub MonitoredFenceValueArray: *const u64,
    pub Reserved: [u64; 7],
}

#[repr(C)]
pub struct WaitFromCpu {
    pub hDevice: Handle,
    pub ObjectCount: u32,
    pub ObjectHandleArray: *const Handle,
    pub FenceValueArray: *const u64,
    pub hAsyncEvent: *mut c_void,
    pub Flags: u32,
}

#[repr(C)]
pub struct GetDeviceState {
    pub hDevice: Handle,
    pub StateType: u32,
    pub ExecutionState: u32,
    pub Rest: [u32; 11],
}

#[link(name = "gdi32")]
unsafe extern "system" {
    pub fn D3DKMTEnumAdapters2(a: *mut EnumAdapters2) -> NtStatus;
    pub fn D3DKMTQueryAdapterInfo(a: *const QueryAdapterInfo) -> NtStatus;
    pub fn D3DKMTCreateDevice(a: *mut CreateDevice) -> NtStatus;
    pub fn D3DKMTCreatePagingQueue(a: *mut CreatePagingQueue) -> NtStatus;
    pub fn D3DKMTCreateContextVirtual(a: *mut CreateContextVirtual) -> NtStatus;
    pub fn D3DKMTCreateSynchronizationObject2(a: *mut CreateSynchronizationObject2) -> NtStatus;
    pub fn D3DKMTCreateAllocation2(a: *mut CreateAllocation) -> NtStatus;
    pub fn D3DKMTMakeResident(a: *mut MakeResident) -> NtStatus;
    pub fn D3DKMTMapGpuVirtualAddress(a: *mut MapGpuVirtualAddress) -> NtStatus;
    pub fn D3DKMTLock2(a: *mut Lock2) -> NtStatus;
    pub fn D3DKMTSubmitCommand(a: *const SubmitCommand) -> NtStatus;
    pub fn D3DKMTSignalSynchronizationObjectFromGpu(a: *const SignalFromGpu) -> NtStatus;
    pub fn D3DKMTWaitForSynchronizationObjectFromCpu(a: *const WaitFromCpu) -> NtStatus;
    pub fn D3DKMTGetDeviceState(a: *mut GetDeviceState) -> NtStatus;
    pub fn D3DKMTUnlock2(a: *const Unlock2) -> NtStatus;
    pub fn D3DKMTFreeGpuVirtualAddress(a: *const FreeGpuVirtualAddress) -> NtStatus;
    pub fn D3DKMTDestroyAllocation2(a: *const DestroyAllocation2) -> NtStatus;
    pub fn D3DKMTDestroySynchronizationObject(a: *const OneHandle) -> NtStatus;
    pub fn D3DKMTDestroyContext(a: *const OneHandle) -> NtStatus;
    pub fn D3DKMTDestroyPagingQueue(a: *mut OneHandle) -> NtStatus;
    pub fn D3DKMTDestroyDevice(a: *const OneHandle) -> NtStatus;
    pub fn D3DKMTCloseAdapter(a: *const OneHandle) -> NtStatus;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    pub fn CreateEventW(
        attributes: *const c_void,
        manual: i32,
        initial: i32,
        name: *const u16,
    ) -> *mut c_void;
    pub fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
    pub fn CloseHandle(handle: *mut c_void) -> i32;
    pub fn VirtualAlloc(address: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    pub fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
    pub fn GetCurrentProcessId() -> u32;
}

const _: () = {
    assert!(size_of::<OneHandle>() == 4);
    assert!(size_of::<Unlock2>() == 8);
    assert!(size_of::<FreeGpuVirtualAddress>() == 24);
    assert!(offset_of!(FreeGpuVirtualAddress, BaseAddress) == 8);
    assert!(size_of::<DestroyAllocation2>() == 24);
    assert!(offset_of!(DestroyAllocation2, AllocationCount) == 16);
    assert!(size_of::<AdapterInfo>() == 20);
    assert!(offset_of!(AdapterInfo, hAdapter) == 0);
    assert!(size_of::<EnumAdapters2>() == 16);
    assert!(offset_of!(EnumAdapters2, pAdapters) == 8);
    assert!(size_of::<QueryAdapterInfo>() == 24);
    assert!(offset_of!(QueryAdapterInfo, Type) == 4);
    assert!(offset_of!(QueryAdapterInfo, pPrivateDriverData) == 8);
    assert!(offset_of!(QueryAdapterInfo, PrivateDriverDataSize) == 16);
    assert!(size_of::<QueryDeviceIds>() == 28);
    assert!(size_of::<CreateDevice>() == 64);
    assert!(offset_of!(CreateDevice, Flags) == 8);
    assert!(offset_of!(CreateDevice, hDevice) == 12);
    assert!(size_of::<CreatePagingQueue>() == 32);
    assert!(offset_of!(CreatePagingQueue, hPagingQueue) == 8);
    assert!(offset_of!(CreatePagingQueue, hSyncObject) == 12);
    assert!(size_of::<CreateContextVirtual>() == 40);
    assert!(offset_of!(CreateContextVirtual, pPrivateDriverData) == 16);
    assert!(offset_of!(CreateContextVirtual, PrivateDriverDataSize) == 24);
    assert!(offset_of!(CreateContextVirtual, ClientHint) == 28);
    assert!(offset_of!(CreateContextVirtual, hContext) == 32);
    assert!(size_of::<CreateSynchronizationObject2>() == 96);
    assert!(offset_of!(CreateSynchronizationObject2, Info) == 8);
    assert!(offset_of!(CreateSynchronizationObject2, hSyncObject) == 88);
    assert!(size_of::<AllocationInfo2>() == 96);
    assert!(offset_of!(AllocationInfo2, pPrivateDriverData) == 16);
    assert!(offset_of!(AllocationInfo2, PrivateDriverDataSize) == 24);
    assert!(offset_of!(AllocationInfo2, Flags) == 32);
    assert!(size_of::<CreateAllocation>() == 72);
    assert!(offset_of!(CreateAllocation, NumAllocations) == 44);
    assert!(offset_of!(CreateAllocation, pAllocationInfo2) == 48);
    assert!(offset_of!(CreateAllocation, Flags) == 56);
    assert!(size_of::<MakeResident>() == 48);
    assert!(offset_of!(MakeResident, AllocationList) == 8);
    assert!(offset_of!(MakeResident, Flags) == 24);
    assert!(offset_of!(MakeResident, PagingFenceValue) == 32);
    assert!(size_of::<MapGpuVirtualAddress>() == 104);
    assert!(offset_of!(MapGpuVirtualAddress, BaseAddress) == 8);
    assert!(offset_of!(MapGpuVirtualAddress, hAllocation) == 32);
    assert!(offset_of!(MapGpuVirtualAddress, SizeInPages) == 48);
    assert!(offset_of!(MapGpuVirtualAddress, VirtualAddress) == 88);
    assert!(offset_of!(MapGpuVirtualAddress, PagingFenceValue) == 96);
    assert!(size_of::<Lock2>() == 24);
    assert!(offset_of!(Lock2, pData) == 16);
    assert!(size_of::<SubmitCommand>() == 384);
    assert!(offset_of!(SubmitCommand, CommandLength) == 8);
    assert!(offset_of!(SubmitCommand, BroadcastContextCount) == 24);
    assert!(offset_of!(SubmitCommand, BroadcastContext) == 28);
    assert!(offset_of!(SubmitCommand, pPrivateDriverData) == 288);
    assert!(offset_of!(SubmitCommand, PrivateDriverDataSize) == 296);
    assert!(size_of::<SignalFromGpu>() == 80);
    assert!(offset_of!(SignalFromGpu, ObjectCount) == 4);
    assert!(offset_of!(SignalFromGpu, ObjectHandleArray) == 8);
    assert!(offset_of!(SignalFromGpu, MonitoredFenceValueArray) == 16);
    assert!(size_of::<WaitFromCpu>() == 40);
    assert!(offset_of!(WaitFromCpu, ObjectHandleArray) == 8);
    assert!(offset_of!(WaitFromCpu, FenceValueArray) == 16);
    assert!(offset_of!(WaitFromCpu, hAsyncEvent) == 24);
    assert!(size_of::<GetDeviceState>() == 56);
    assert!(offset_of!(GetDeviceState, StateType) == 4);
    assert!(offset_of!(GetDeviceState, ExecutionState) == 8);
};
