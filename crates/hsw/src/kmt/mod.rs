//! Minimal hardware layer over D3DKMT and Intel's Haswell kernel driver.
//! Private data layouts were captured from driver 20.19.15.4531.
//!
//! Kernel objects are released when the process exits.

mod sys;

use std::ffi::c_void;
use std::ptr::{self, NonNull};

use sys::*;

/// The size of the memory a batch is submitted from.
pub const BATCH_BYTES: usize = 0x2000;
const DESCRIPTOR_BYTES: usize = 1096;
/// The only driver build whose private data layouts are known.
const DRIVER_VERSION: u64 = (20 << 48) | (19 << 32) | (15 << 16) | 4531;

pub type Result<T = ()> = std::result::Result<T, String>;

fn check(what: &str, status: NtStatus) -> Result<NtStatus> {
    if status < 0 {
        return Err(format!("{what} failed: 0x{:08X}", status as u32));
    }
    Ok(status)
}

/// Fresh zeroed pages that are never freed.
fn pages(size: usize) -> Result<NonNull<u8>> {
    // SAFETY: asks for new memory; nothing is aliased.
    let p = unsafe { VirtualAlloc(ptr::null_mut(), size, MEM_COMMIT_RESERVE, PAGE_READWRITE) };
    NonNull::new(p.cast()).ok_or_else(|| "VirtualAlloc failed".into())
}

pub struct Device {
    device: Handle,
    paging_queue: Handle,
    paging_sync: Handle,
    context: Handle,
    fence: Handle,
    fence_value: u64,
    /// Where batches are written before submission.
    batch: NonNull<u8>,
    /// What the private data of a submission points to. Kept, as the kernel
    /// driver is given its address.
    descriptor: NonNull<u64>,
}

// SAFETY: the handles and the batch memory belong to this value alone, and
// everything that uses them takes `&mut self`.
unsafe impl Send for Device {}

/// Only the hardware and driver build that have been tested.
fn find_adapter() -> Result<Handle> {
    let mut info = [AdapterInfo::default(); 16];
    let mut list = EnumAdapters2 {
        NumAdapters: info.len() as u32,
        pAdapters: info.as_mut_ptr(),
    };
    // SAFETY: the array has NumAdapters elements.
    check("EnumAdapters2", unsafe { D3DKMTEnumAdapters2(&mut list) })?;
    for adapter in info.iter().take(list.NumAdapters as usize) {
        let mut ids = QueryDeviceIds::default();
        let mut version = 0u64;
        let query = |kind, data: *mut c_void, size| {
            let q = QueryAdapterInfo {
                hAdapter: adapter.hAdapter,
                Type: kind,
                pPrivateDriverData: data,
                PrivateDriverDataSize: size,
            };
            // SAFETY: data points to size writable bytes, both given below.
            unsafe { D3DKMTQueryAdapterInfo(&q) >= 0 }
        };
        let ids_data = (&raw mut ids).cast();
        if !query(KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, ids_data, 28)
            || ids.VendorID != 0x8086
            || ids.DeviceID != 0x0412
        {
            continue;
        }
        let version_data = (&raw mut version).cast();
        if query(KMTQAITYPE_UMD_DRIVER_VERSION, version_data, 8) && version == DRIVER_VERSION {
            return Ok(adapter.hAdapter);
        }
    }
    Err("no supported adapter and driver (8086:0412, 20.19.15.4531)".into())
}

/// A resident buffer at a fixed GPU address, mapped for the CPU.
pub struct Buffer {
    cpu: NonNull<u8>,
    va: u64,
    size: usize,
}

// SAFETY: the mapping belongs to this value alone.
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn address(&self) -> u64 {
        self.va
    }

    /// The CPU mapping, for callers that hand it on, as `vkMapMemory` does. It
    /// stays valid until the process exits.
    pub fn as_ptr(&self) -> *mut u8 {
        self.cpu.as_ptr()
    }

    fn check(&self, offset: usize, bytes: usize) {
        assert!(
            offset.is_multiple_of(4) && offset <= self.size && bytes <= self.size - offset,
            "outside the buffer"
        );
    }

    /// Copies dwords to `offset` bytes into the buffer.
    pub fn write(&mut self, offset: usize, data: &[u32]) {
        self.check(offset, size_of_val(data));
        // SAFETY: the range was checked; the mapping does not overlap `data`.
        unsafe {
            let to = self.cpu.as_ptr().add(offset).cast();
            ptr::copy_nonoverlapping(data.as_ptr(), to, data.len());
        }
    }

    pub fn read(&self, offset: usize, data: &mut [u32]) {
        self.check(offset, size_of_val(data));
        // SAFETY: as in `write`. The GPU has finished: submissions are waited for.
        unsafe {
            let from = self.cpu.as_ptr().add(offset).cast::<u32>();
            ptr::copy_nonoverlapping(from, data.as_mut_ptr(), data.len());
        }
    }

    pub fn fill(&mut self, offset: usize, dwords: usize, value: u32) {
        self.check(offset, dwords * 4);
        // SAFETY: the range was checked.
        unsafe {
            let from = self.cpu.as_ptr().add(offset).cast::<u32>();
            std::slice::from_raw_parts_mut(from, dwords).fill(value);
        }
    }
}

impl Device {
    pub fn open() -> Result<Device> {
        let adapter = find_adapter()?;
        // SAFETY (all calls): each structure is fully initialised, and the
        // pointers in it outlive the call.
        let mut create = CreateDevice {
            hAdapter: adapter.into(),
            Flags: 2,
            hDevice: 0,
            pCommandBuffer: ptr::null_mut(),
            CommandBufferSize: 0,
            pAllocationList: ptr::null_mut(),
            AllocationListSize: 0,
            pPatchLocationList: ptr::null_mut(),
            PatchLocationListSize: 0,
        };
        check("CreateDevice", unsafe { D3DKMTCreateDevice(&mut create) })?;
        let device = create.hDevice;

        let mut queue = CreatePagingQueue {
            hDevice: device,
            Priority: 0,
            hPagingQueue: 0,
            hSyncObject: 0,
            FenceValueCPUVirtualAddress: ptr::null_mut(),
            PhysicalAdapterIndex: 0,
        };
        check("CreatePagingQueue", unsafe {
            D3DKMTCreatePagingQueue(&mut queue)
        })?;

        // Context private data: pointer to a driver-side object (zeroed),
        // process id, and a constant.
        let object = pages(0x1000)?.as_ptr() as u64;
        let mut private = [0u32; 8];
        private[0] = object as u32;
        private[1] = (object >> 32) as u32;
        private[3] = unsafe { GetCurrentProcessId() };
        private[5] = 0x100;
        let mut context = CreateContextVirtual {
            hDevice: device,
            NodeOrdinal: 0,
            EngineAffinity: 0,
            Flags: 0,
            pPrivateDriverData: private.as_mut_ptr().cast(),
            PrivateDriverDataSize: size_of_val(&private) as u32,
            ClientHint: CLIENTHINT_DX12,
            hContext: 0,
        };
        check("CreateContextVirtual", unsafe {
            D3DKMTCreateContextVirtual(&mut context)
        })?;

        let mut sync = CreateSynchronizationObject2 {
            hDevice: device,
            Info: [0; 10],
            hSyncObject: 0,
        };
        sync.Info[0] = MONITORED_FENCE.into();
        check("CreateSynchronizationObject2", unsafe {
            D3DKMTCreateSynchronizationObject2(&mut sync)
        })?;

        Ok(Device {
            device,
            paging_queue: queue.hPagingQueue,
            paging_sync: queue.hSyncObject,
            context: context.hContext,
            fence: sync.hSyncObject,
            fence_value: 0,
            batch: pages(BATCH_BYTES)?,
            descriptor: pages(64)?.cast(),
        })
    }

    fn wait(&self, sync: Handle, value: u64) -> Result {
        // SAFETY: the arrays have one element and live until the wait ends.
        unsafe {
            let event = CreateEventW(ptr::null(), 0, 0, ptr::null());
            let wait = WaitFromCpu {
                hDevice: self.device,
                ObjectCount: 1,
                ObjectHandleArray: &sync,
                FenceValueArray: &value,
                hAsyncEvent: event,
                Flags: 0,
            };
            let asked = check(
                "WaitForSynchronizationObjectFromCpu",
                D3DKMTWaitForSynchronizationObjectFromCpu(&wait),
            );
            let done = asked.is_ok() && WaitForSingleObject(event, 5000) == WAIT_OBJECT_0;
            CloseHandle(event);
            asked?;
            if !done {
                return Err("fence wait failed".into());
            }
        }
        Ok(())
    }

    /// Creates a buffer with a generic CPU-cached, linear descriptor at GPU
    /// address `va`. `size` is rounded up to whole pages.
    pub fn alloc(&mut self, va: u64, size: usize) -> Result<Buffer> {
        // Captured descriptor of a CPU-visible linear buffer. Only the three size
        // fields vary; the meaning of most of the others is unknown.
        const FIXED: [(usize, u32); 16] = [
            (0x000, 3),
            (0x008, 6),
            (0x00C, 0x155),
            (0x010, 8),
            (0x014, 0x0020_0000),
            (0x01C, 0x0004_010A),
            (0x030, 1),
            (0x034, 1),
            (0x03C, 1),
            (0x040, 6),
            (0x050, 1),
            (0x058, 0x1000),
            (0x05C, 4),
            (0x060, 4),
            (0x174, 0x10),
            (0x3AC, 0x11B3_0000),
        ];
        let count = size.div_ceil(4096);
        let bytes = count * 4096;
        let mut descriptor = [0u32; DESCRIPTOR_BYTES / 4];
        for (offset, value) in FIXED {
            descriptor[offset / 4] = value;
        }
        for offset in [0x028, 0x0C0, 0x0D0] {
            descriptor[offset / 4] = u32::try_from(bytes).map_err(|_| "buffer too large")?;
        }
        self.create(&mut descriptor, 0x4000, 0, va, count)
    }

    fn create(
        &mut self,
        descriptor: &mut [u32; DESCRIPTOR_BYTES / 4],
        create_flags: u32,
        alloc_flags: u32,
        va: u64,
        count: usize,
    ) -> Result<Buffer> {
        let mut info = AllocationInfo2 {
            hAllocation: 0,
            pSystemMem: ptr::null(),
            pPrivateDriverData: descriptor.as_mut_ptr().cast(),
            PrivateDriverDataSize: DESCRIPTOR_BYTES as u32,
            VidPnSourceId: 0,
            Flags: alloc_flags,
            GpuVirtualAddress: 0,
            Priority: 0,
            Reserved: [0; 5],
        };
        let mut allocation = CreateAllocation {
            hDevice: self.device,
            hResource: 0,
            hGlobalShare: 0,
            pPrivateRuntimeData: ptr::null(),
            PrivateRuntimeDataSize: 0,
            pPrivateDriverData: ptr::null(),
            PrivateDriverDataSize: 0,
            NumAllocations: 1,
            pAllocationInfo2: &mut info,
            Flags: create_flags,
            hPrivateRuntimeResourceHandle: ptr::null_mut(),
        };
        // SAFETY (all calls): as in `open`.
        check("CreateAllocation2", unsafe {
            D3DKMTCreateAllocation2(&mut allocation)
        })?;
        let handle = info.hAllocation;

        let mut paging = 0;
        let mut resident = MakeResident {
            hPagingQueue: self.paging_queue,
            NumAllocations: 1,
            AllocationList: &handle,
            PriorityList: ptr::null(),
            Flags: 1, // CantTrimFurther
            PagingFenceValue: 0,
            NumBytesToTrim: 0,
        };
        let status = check("MakeResident", unsafe { D3DKMTMakeResident(&mut resident) })?;
        if status == STATUS_PENDING {
            paging = resident.PagingFenceValue;
        }

        let mut map = MapGpuVirtualAddress {
            hPagingQueue: self.paging_queue,
            BaseAddress: va,
            MinimumAddress: 0,
            MaximumAddress: 0,
            hAllocation: handle,
            OffsetInPages: 0,
            SizeInPages: count as u64,
            Protection: 0,
            DriverProtection: 0,
            Reserved0: 0,
            Reserved1: 0,
            VirtualAddress: 0,
            PagingFenceValue: 0,
        };
        let status = check("MapGpuVirtualAddress", unsafe {
            D3DKMTMapGpuVirtualAddress(&mut map)
        })?;
        if map.VirtualAddress != va {
            return Err(format!("GPU address 0x{va:X} not available"));
        }
        if status == STATUS_PENDING {
            paging = map.PagingFenceValue;
        }
        if paging != 0 {
            self.wait(self.paging_sync, paging)?;
        }

        let mut lock = Lock2 {
            hDevice: self.device,
            hAllocation: handle,
            Flags: 0,
            pData: ptr::null_mut(),
        };
        check("Lock2", unsafe { D3DKMTLock2(&mut lock) })?;
        let cpu = NonNull::new(lock.pData.cast()).ok_or("Lock2 gave no memory")?;
        Ok(Buffer {
            cpu,
            va,
            size: count * 4096,
        })
    }

    /// Runs a batch, which ends in MI_BATCH_BUFFER_END, and waits for it.
    pub fn submit(&mut self, batch: &[u32]) -> Result {
        let used = size_of_val(batch);
        if used > BATCH_BYTES - 16 {
            return Err("batch too long".into());
        }
        // SAFETY: the batch pages are BATCH_BYTES long and only used here.
        unsafe {
            ptr::write_bytes(self.batch.as_ptr(), 0, BATCH_BYTES);
            ptr::copy_nonoverlapping(batch.as_ptr(), self.batch.as_ptr().cast(), batch.len());
        }
        let commands = self.batch.as_ptr() as u64;
        // SAFETY: the page holds these two quadwords and only this writes it.
        unsafe {
            self.descriptor.as_ptr().write(commands);
            self.descriptor
                .as_ptr()
                .add(1)
                .write((used as u64 + 63) & !63);
        }
        let mut private = [0u32; 20];
        private[0] = 0x0017_11B3;
        private[2] = 4;
        private[5] = BATCH_BYTES as u32;
        private[10] = 1;
        let pointer = self.descriptor.as_ptr() as u64;
        private[12] = pointer as u32;
        private[13] = (pointer >> 32) as u32;

        let mut command = SubmitCommand {
            Commands: commands,
            CommandLength: (BATCH_BYTES - 16) as u32,
            Flags: 0,
            PresentHistoryToken: 0,
            BroadcastContextCount: 1,
            BroadcastContext: [0; 64],
            pPrivateDriverData: private.as_mut_ptr().cast(),
            PrivateDriverDataSize: size_of_val(&private) as u32,
            NumPrimaries: 0,
            WrittenPrimaries: [0; 16],
            NumHistoryBuffers: 0,
            HistoryBufferArray: ptr::null_mut(),
        };
        command.BroadcastContext[0] = self.context;
        // A crash from here on must not lose what was already printed.
        let _ = std::io::Write::flush(&mut std::io::stdout());
        // SAFETY: the private data lives until the call returns, the rest for good.
        check("SubmitCommand", unsafe { D3DKMTSubmitCommand(&command) })?;

        self.fence_value += 1;
        let signal = SignalFromGpu {
            hContext: self.context,
            ObjectCount: 1,
            ObjectHandleArray: &self.fence,
            MonitoredFenceValueArray: &self.fence_value,
            Reserved: [0; 7],
        };
        check("SignalSynchronizationObjectFromGpu", unsafe {
            D3DKMTSignalSynchronizationObjectFromGpu(&signal)
        })?;
        self.wait(self.fence, self.fence_value)?;

        let mut state = GetDeviceState {
            hDevice: self.device,
            StateType: DEVICESTATE_EXECUTION,
            ExecutionState: 0,
            Rest: [0; 11],
        };
        check("GetDeviceState", unsafe {
            D3DKMTGetDeviceState(&mut state)
        })?;
        if state.ExecutionState != DEVICEEXECUTION_ACTIVE {
            return Err(format!(
                "device lost, execution state {}",
                state.ExecutionState
            ));
        }
        Ok(())
    }
}
