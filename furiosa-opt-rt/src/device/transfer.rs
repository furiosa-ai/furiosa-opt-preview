//! Host transfers through queue slots that callers submit and any poller publishes and completes.

use std::collections::BTreeSet;
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use arrayvec::ArrayVec;
use smallvec::SmallVec;

use crate::arch::rngd;
use crate::buffer::{Admission, Lease, Request, Waiters};
use crate::device::{Contention, Device};
use crate::driver::dma::{Command, Copy, Direction, Host, Route};
use crate::driver::kernel::{DELEGATED_LIMIT, DELEGATED_PAGEABLE};
use crate::memory::Kind;
use crate::pinned::{Backing, DmaBuf, Registration};
use crate::{
    Access, BufferSlice, BufferSliceMut, Error, HostBufferSlice, HostBufferSliceMut, Pinned, Result, Topology,
};

impl Device {
    /// Submits a copy of host bytes into exclusive device views, which moves once the launches and
    /// transfers admitted before it that use those bytes ended. Selected chips consume host bytes in
    /// rank order. Ordinary host slices are copied before this returns; pinned ones stay leased until
    /// the copy ends, whether or not anyone awaits it.
    pub fn write<'a>(&self, pairs: impl IntoIterator<Item = (HostBufferSlice<'a>, BufferSliceMut<'a>)>) -> Transfer {
        let pairs = (pairs.into_iter())
            .map(|(host, view)| {
                let range = host.address..host.address + host.len;
                Pair {
                    view: view.0,
                    host: range,
                    pinned: host.pinned,
                    source: if host.pinned.is_none() {
                        // SAFETY: an ordinary write view borrows these initialized bytes.
                        Some(unsafe {
                            std::slice::from_raw_parts(std::ptr::with_exposed_provenance(host.address), host.len)
                        })
                    } else {
                        None
                    },
                }
            })
            .collect::<SmallVec<[_; 4]>>();
        self.transfer(Direction::Write, pairs)
    }

    /// Writes `bytes` into each of `views` as [`Self::write`] does; through a pinned copy when the
    /// channels take no pageable memory and the write is too large for the BAR4 window.
    pub(crate) async fn stage(&self, bytes: &[u8], views: impl IntoIterator<Item = BufferSliceMut<'_>>) -> Result<()> {
        let views = views.into_iter().collect::<SmallVec<[_; 8]>>();
        let pinned = (self.driver.dma.delegated() && bytes.len() * views.len() > MMIO_WRITE_LIMIT)
            .then(|| Pinned::zeroed(bytes.len()))
            .transpose()?
            .map(|mut pinned| {
                pinned.copy_from_slice(bytes);
                pinned
            });
        let source = pinned.as_ref().map_or_else(|| bytes.into(), |pinned| pinned.slice(..));
        self.write(views.into_iter().map(|view| (source.clone(), view))).await
    }

    /// Submits a copy of shared device views into exclusive host views, which moves once the
    /// launches and transfers admitted before it that write those views ended; byte lengths must
    /// match exactly. Ordinary host slices are copied into before this returns.
    pub fn read<'a>(&self, pairs: impl IntoIterator<Item = (BufferSlice<'a>, HostBufferSliceMut<'a>)>) -> Transfer {
        let pairs = (pairs.into_iter())
            .map(|(view, host)| {
                let range = host.address..host.address + host.len;
                Pair {
                    view,
                    host: range,
                    pinned: host.pinned,
                    source: None,
                }
            })
            .collect::<SmallVec<[_; 4]>>();
        self.transfer(Direction::Read, pairs)
    }

    /// Submits a copy of shared device views into exclusive device views on the same chips, which moves
    /// once the launches and transfers admitted before it that conflict with it ended. Mismatched
    /// lengths or chips fail with `Invalid`, and conflicts between the pairs with `Busy`.
    /// Without firmware DMA the bytes pass through a bounded host buffer on the driver's channels.
    pub fn copy<'a>(&self, pairs: impl IntoIterator<Item = (BufferSlice<'a>, BufferSliceMut<'a>)>) -> Transfer {
        let pairs = (pairs.into_iter())
            .map(|(source, destination)| CopyPair {
                source,
                destination: destination.0,
            })
            .collect::<SmallVec<[_; 4]>>();
        let context = self.context();
        let submit = || {
            let pieces = context.plan_copy(&pairs)?;
            if pieces.is_empty() {
                return Ok(Outcome::Ended(Some(
                    self.driver.poison.get().cloned().map_or(Ok(()), Err),
                )));
            }
            let leases = context.acquire_copy(&pieces)?;
            let retained = pairs.iter().map(CopyPair::retain).collect::<Vec<_>>();
            Ok(self.enqueue(async move {
                let pairs = retained.iter().map(RetainedCopy::pair).collect::<SmallVec<[_; 4]>>();
                context.run_copy(&pairs, leases).await
            }))
        };
        Transfer(submit().unwrap_or_else(|error| Outcome::Ended(Some(Err(error)))))
    }

    fn transfer(&self, direction: Direction, pairs: SmallVec<[Pair<'_>; 4]>) -> Transfer {
        let context = self.context();
        let submit = || {
            if direction == Direction::Write
                && pairs.iter().map(|pair| pair.host.len()).sum::<usize>() <= MMIO_WRITE_LIMIT
                && context.inline(&pairs)?
            {
                return Ok(Outcome::Ended(Some(Ok(()))));
            }
            let slots = context.acquire(direction, &pairs)?;
            if pairs.iter().any(|pair| pair.pinned.is_none()) {
                // Borrowed bytes have no lease to keep them alive, so the transfer ends before this
                // returns, progressing the device itself rather than leaving it to the worker.
                let mut transfer = std::pin::pin!(context.run(direction, &pairs, slots));
                loop {
                    if let Poll::Ready(result) = transfer.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                        return Ok(Outcome::Ended(Some(result)));
                    }
                    self.work().complete(Contention::Wait);
                    std::thread::yield_now();
                }
            }
            let retained = pairs.iter().map(Pair::retain).collect::<Vec<_>>();
            Ok(self.enqueue(async move {
                let pairs = retained.iter().map(Retained::pair).collect::<SmallVec<[_; 4]>>();
                context.run(direction, &pairs, slots).await
            }))
        };
        Transfer(submit().unwrap_or_else(|error| Outcome::Ended(Some(Err(error)))))
    }

    fn context(&self) -> TransferContext {
        TransferContext {
            driver: Arc::clone(&self.driver),
            allocator: Arc::clone(&self.allocator),
            work: self.work(),
        }
    }

    /// Has the device's worker run `job` to its end, whether or not anyone observes it.
    fn enqueue(&self, job: impl Future<Output = Result<()>> + Send + 'static) -> Outcome {
        let report = Arc::new(Mutex::new(Report::default()));
        let completed = Arc::clone(&report);
        self.transfers.enqueue(async move {
            let result = job.await;
            let mut report = completed.lock().unwrap();
            report.result = Some(result);
            let waker = report.waker.take();
            drop(report);
            if let Some(waker) = waker {
                waker.wake();
            }
        });
        self.work().complete(Contention::Wait);
        Outcome::Running(report)
    }
}

/// One submitted host transfer, resolving to its outcome once it ended. Dropping it cancels
/// nothing: the device's worker runs it to its end.
#[must_use = "await the transfer to observe its result"]
pub struct Transfer(Outcome);

// A submitted transfer can move to another thread before it ends.
const _: () = {
    const fn send<T: Send>() {}
    send::<Transfer>()
};

enum Outcome {
    /// The transfer ended before its submission returned; its result until the first poll.
    Ended(Option<Result<()>>),
    /// A job of the device's [`Transfers`] runs it and reports to the observer here.
    Running(Arc<Mutex<Report>>),
}

/// What a running transfer's job leaves its observer: its result once it ended, and the waker to
/// wake then.
#[derive(Default)]
struct Report {
    result: Option<Result<()>>,
    waker: Option<Waker>,
}

impl Future for Transfer {
    type Output = Result<()>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Result<()>> {
        match &mut self.get_mut().0 {
            Outcome::Ended(result) => Poll::Ready(result.take().expect("a transfer polled after it ended")),
            Outcome::Running(report) => {
                let mut report = report.lock().unwrap();
                match report.result.take() {
                    Some(result) => Poll::Ready(result),
                    None => {
                        report.waker = Some(context.waker().clone());
                        Poll::Pending
                    }
                }
            }
        }
    }
}

/// The transfers of pinned memory a device admitted, each run to completion whether or not its
/// caller still observes it: it waits for earlier work and queue room, and submits its slots in
/// turn.
pub(crate) struct Transfers {
    /// Jobs admitted since the poller last took them.
    incoming: Mutex<Vec<(u64, Job)>>,
    /// The jobs being run. Only the thread holding this polls them, and it holds no other lock of
    /// this type meanwhile, so a job may admit another transfer while it runs.
    running: Mutex<Vec<(u64, Job)>>,
    /// Every job admitted and not yet ended, run or not.
    pending: Mutex<BTreeSet<u64>>,
    admitted: AtomicU64,
    /// The device worker, which runs the jobs nobody observes.
    worker: Waker,
    /// Woken whenever a job ends.
    waiters: Mutex<Waiters>,
}

type Job = Pin<Box<dyn Future<Output = ()> + Send>>;

impl Transfers {
    pub(crate) fn new(worker: Waker) -> Self {
        Self {
            incoming: Mutex::default(),
            running: Mutex::default(),
            pending: Mutex::default(),
            admitted: AtomicU64::new(0),
            worker,
            waiters: Mutex::default(),
        }
    }

    fn enqueue(&self, job: impl Future<Output = ()> + Send + 'static) {
        let id = self.admitted.fetch_add(1, Ordering::Relaxed);
        self.pending.lock().unwrap().insert(id);
        self.incoming.lock().unwrap().push((id, Box::pin(job)));
        self.worker.wake_by_ref();
    }

    /// Advances every job once; true when none remains. While another thread advances them,
    /// false.
    pub(crate) fn poll(&self) -> bool {
        let Ok(mut running) = self.running.try_lock() else {
            return false;
        };
        running.append(&mut self.incoming.lock().unwrap());
        let mut context = Context::from_waker(&self.worker);
        let mut ended = SmallVec::<[u64; 4]>::new();
        running.retain_mut(|(id, job)| {
            let pending = job.as_mut().poll(&mut context).is_pending();
            if !pending {
                ended.push(*id);
            }
            pending
        });
        let idle = running.is_empty();
        drop(running);
        if !ended.is_empty() {
            let mut pending = self.pending.lock().unwrap();
            ended.iter().for_each(|id| {
                pending.remove(id);
            });
            drop(pending);
            self.waiters.lock().unwrap().take().wake();
        }
        idle && self.incoming.lock().unwrap().is_empty()
    }

    /// Each job admitted so far that has not ended, as [`Self::ended`] takes it.
    pub(crate) fn submitted(&self) -> Vec<u64> {
        self.pending.lock().unwrap().iter().copied().collect()
    }

    /// Whether job `sequence` ended; `waker` is woken at the next end otherwise.
    pub(crate) fn ended(&self, sequence: u64, waker: &Waker) -> bool {
        let ended = || !self.pending.lock().unwrap().contains(&sequence);
        ended() || {
            self.waiters.lock().unwrap().register(waker);
            ended()
        }
    }
}

struct TransferContext {
    driver: Arc<crate::driver::Driver>,
    allocator: Arc<crate::buffer::Allocator>,
    work: super::Work,
}

impl TransferContext {
    fn inline(&self, pairs: &[Pair<'_>]) -> Result<bool> {
        let pieces = self.plan(Direction::Write, pairs)?;
        let mut acquire = std::pin::pin!(self.driver.dma.acquire());
        let std::task::Poll::Ready(result) = acquire.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
            return Ok(false);
        };
        let mut transfer = result?;
        for piece in &pieces {
            let pair = &pairs[piece.pair];
            let result = transfer
                .access((piece.view, Access::Write))
                .and_then(|()| match pair.pinned {
                    Some(backing) => transfer.access(Request::host(
                        Backing {
                            offset: backing.offset + piece.at,
                            ..backing
                        },
                        piece.view.len(),
                        Access::Read,
                    )),
                    None => Ok(()),
                });
            match result {
                Ok(()) => {}
                Err(Error::Busy) => return Ok(false),
                Err(error) => return Err(error),
            }
        }
        let mut stores = Stores::new();
        for piece in &pieces {
            let pair = &pairs[piece.pair];
            let Way::Window(bytes) = piece.way else {
                unreachable!("small writes use the window");
            };
            stores.push((
                piece,
                bytes,
                pair.pinned
                    .map(|backing| (Arc::clone(backing.dmabuf), piece.at + backing.offset)),
            ));
        }
        self.store(&mut stores)?;
        Ok(true)
    }

    fn topology(&self) -> Topology {
        self.allocator.topology()
    }

    /// The slots that move `pairs`, each leasing its pieces' memory in admission order; a chunked
    /// piece joins its slot's driver command between the same chip and host memory while it has room.
    fn acquire(&self, direction: Direction, pairs: &[Pair<'_>]) -> Result<Vec<Slot>> {
        let pieces = self.plan(direction, pairs)?;
        // Each slot's driver commands and how many pieces it takes.
        let mut slots = Vec::<(ArrayVec<Command, SLOT>, usize)>::new();
        let mut entries = 0;
        for piece in &pieces {
            let pair = &pairs[piece.pair];
            let chip = &self.driver.chips[piece.chip];
            let (size, address) = (piece.view.len(), chip.base + piece.view.addr() as u64);
            let dmabuf = pair.pinned.map(|backing| backing.dmabuf);
            let host = (pair.pinned.map_or(pair.host.start, |backing| backing.offset()) + piece.at) as u64;
            let joined = match (piece.way, slots.last_mut()) {
                // The SoC's per-command request limit counts pages, so its commands take one segment each.
                (Way::Chunks, Some((commands, _))) if size > 0 && !self.driver.dma.delegated() => {
                    (commands.iter_mut()).find(|command| command.takes(chip.index, dmabuf, size))
                }
                _ => None,
            };
            match joined {
                Some(command) => command.push(host, address, size as u64),
                None => {
                    if slots.is_empty() || entries + piece.entries > SLOT {
                        slots.push((ArrayVec::new(), 0));
                        entries = 0;
                    }
                    entries += piece.entries;
                    let (commands, _) = slots.last_mut().expect("a piece opens its slot");
                    if let Way::Chunks = piece.way {
                        commands.extend(self.driver.dma.chunks(size).map(|range| {
                            let at = host + range.start as u64;
                            let memory = match dmabuf {
                                Some(dmabuf) => Host::Owned(Arc::clone(dmabuf), at),
                                None => Host::Borrowed(at),
                            };
                            let (device, len) = (address + range.start as u64, range.len() as u64);
                            Command::new(chip.index, direction, memory, device, len)
                        }));
                    }
                }
            }
            slots.last_mut().expect("a piece belongs to a slot").1 += 1;
        }
        let (host_access, device_access) = match direction {
            Direction::Write => (Access::Read, Access::Write),
            Direction::Read => (Access::Write, Access::Read),
        };
        let admission = Admission::begin();
        let mut pieces = pieces.iter();
        (slots.into_iter())
            .map(|(commands, count)| {
                // A piece holds its device bytes, and its host bytes when they are pinned.
                let mut lease = Lease::new(2 * count);
                let requests = pieces.by_ref().take(count).flat_map(|piece| {
                    let pair = &pairs[piece.pair];
                    let device = Request::from((piece.view, device_access));
                    let host = pair.pinned.map(|backing| {
                        Request::host(
                            Backing {
                                offset: backing.offset + piece.at,
                                ..backing
                            },
                            piece.view.len(),
                            host_access,
                        )
                    });
                    std::iter::once(device).chain(host)
                });
                lease.enqueue(&admission, requests)?;
                Ok(Slot {
                    commands,
                    lease,
                    pieces: count,
                })
            })
            .collect()
    }

    async fn run(&self, direction: Direction, pairs: &[Pair<'_>], slots: Vec<Slot>) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let pieces = self.plan(direction, pairs)?;
        let mut pieces = pieces.iter();
        let clusters = Topology {
            chips: 1,
            ..self.topology()
        }
        .clusters();
        self.work.collect(Contention::Wait);
        for slot in slots {
            slot.lease.ready().await?;
            let mut transfer = self.driver.dma.acquire().await?;
            transfer.hold(slot.lease);
            // Window stores wait until the slot holds every access of its pieces, so a conflict
            // found later stores nothing.
            let mut stores = Stores::new();
            for piece in pieces.by_ref().take(slot.pieces) {
                let pair = &pairs[piece.pair];
                let chip = &self.driver.chips[piece.chip];
                let (size, address) = (piece.view.len(), chip.base + piece.view.addr() as u64);
                match piece.way {
                    Way::Window(bytes) => stores.push((
                        piece,
                        bytes,
                        pair.pinned
                            .map(|backing| (Arc::clone(backing.dmabuf), piece.at + backing.offset())),
                    )),
                    // Stripes take turns among the chip's clusters, so each runs on a channel of its own.
                    Way::Stripes(registration, count) => {
                        let backing = pair.pinned.expect("a registration comes with its backing");
                        let window = chip.base - rngd::DEVICE_MEMORY.start;
                        let share = size.div_ceil(count).next_multiple_of(4096).max(1);
                        for (stripe, start) in (0..size).step_by(share).enumerate() {
                            let cluster = piece.chip * clusters + stripe % clusters;
                            let len = share.min(size - start) as u64;
                            transfer.push(Route::Cluster(Copy::new(
                                cluster,
                                direction,
                                Arc::clone(registration),
                                backing.offset() + piece.at + start,
                                window,
                                address + start as u64,
                                len,
                            )));
                        }
                    }
                    // The slot's driver commands move every chunked piece.
                    Way::Chunks => {}
                }
            }
            (slot.commands.into_iter()).for_each(|command| transfer.push(Route::Channel(command)));
            self.store(&mut stores)?;
            // A slot of window stores alone has no command, so its submission only releases it.
            transfer.submit().await?;
        }
        Ok(())
    }

    /// Every chip piece of `pairs` and how it moves. A write of at most [`MMIO_WRITE_LIMIT`]
    /// bytes in all goes through the BAR4 window; memory mapped for this device's clusters moves on
    /// their channels, any other on the kernel driver's.
    fn plan<'a>(&self, direction: Direction, pairs: &'a [Pair<'a>]) -> Result<SmallVec<[Piece<'a>; 8]>> {
        let small = direction == Direction::Write
            && pairs.iter().map(|pair| pair.host.len()).sum::<usize>() <= MMIO_WRITE_LIMIT;
        let mut pieces = SmallVec::new();
        for (index, pair) in pairs.iter().enumerate() {
            let size = pair.view.len();
            let registration = pair.pinned.and_then(|pinned| pinned.mapped_to(&self.allocator));
            for (piece, chip) in self.pieces(&pair.view, pair.host.len())?.enumerate() {
                let at = piece * size;
                let way = match (small, pair.source, registration) {
                    (true, source, _) => Way::Window(source.map(|source| &source[at..at + size])),
                    (_, _, Some(registration)) => Way::Stripes(registration, self.stripes(size)),
                    _ if pair.pinned.is_none() && self.driver.dma.delegated() => {
                        return Err(Error::Unsupported(DELEGATED_PAGEABLE.into()));
                    }
                    _ => Way::Chunks,
                };
                let view = pair.view.on(chip)?;
                for bytes in self.spans(way, size) {
                    let view = view.slice(bytes.clone())?;
                    let entries = match way {
                        Way::Window(_) => 1,
                        Way::Stripes(_, count) => count,
                        Way::Chunks => self.driver.dma.chunks(view.len()).len(),
                    };
                    pieces.push(Piece {
                        chip,
                        view,
                        at: at + bytes.start,
                        pair: index,
                        way,
                        entries,
                    });
                }
            }
        }
        Ok(pieces)
    }

    /// A chip piece of `size` bytes moving `way`, in one or more parts whose commands fit one slot.
    fn spans(&self, way: Way<'_>, size: usize) -> impl Iterator<Item = Range<usize>> + use<> {
        let span = match way {
            // Every part but the last moves a slot's worth of commands.
            Way::Chunks => (self.driver.dma.chunks(size).nth(SLOT)).map_or(size, |chunk| chunk.start),
            _ => size,
        }
        .max(1);
        (0..size.max(1))
            .step_by(span)
            .map(move |start| start..size.min(start + span))
    }

    /// Stores each of `stores`' bytes through its chip's BAR4 window, then releases its lease.
    fn store(&self, stores: &mut Stores<'_>) -> Result<()> {
        for (piece, bytes, allocation) in stores.drain(..) {
            let mmap;
            let bytes = match bytes {
                Some(bytes) => bytes,
                None => {
                    let (allocation, offset) = allocation.as_ref().expect("pinned window source");
                    // SAFETY: the host read lease excludes DMA writes throughout the store.
                    mmap = unsafe { memmap2::Mmap::map(allocation.fd()) }
                        .map_err(|error| Error::Device(format!("mapping window source: {error}")))?;
                    &mmap[*offset..*offset + piece.view.len()]
                }
            };
            self.driver.chips[piece.chip]
                .window
                .write(piece.view.addr() as u64, bytes)?;
        }
        Ok(())
    }

    /// Copies a chip piece of `size` mapped bytes splits into: one per channel its chip's
    /// clusters own, as long as each share is at least [`STRIPE`].
    fn stripes(&self, size: usize) -> usize {
        (size / STRIPE).clamp(1, crate::driver::chip::FIRMWARE_CHANNELS)
    }

    /// The ranks of the chips `view` selects, once its device and length match `host` bytes.
    fn pieces(&self, view: &BufferSlice<'_>, host: usize) -> Result<impl Iterator<Item = usize> + use<>> {
        if !view.buffer().belongs_to(&self.allocator) {
            return Err(Error::ForeignBuffer);
        }
        if view.kind() == Kind::Sram {
            return Err(Error::Invalid("the host cannot transfer SRAM".into()));
        }
        if view.len().checked_mul(view.chip_mask().count_ones() as usize) != Some(host) {
            return Err(Error::Invalid(format!(
                "{host} host bytes do not match {} bytes on {} chips",
                view.len(),
                view.chip_mask().count_ones()
            )));
        }
        let chips = view.chip_mask();
        Ok((0..usize::from(self.topology().chips)).filter(move |chip| chips & (1 << chip) != 0))
    }

    fn plan_copy<'a>(&self, pairs: &'a [CopyPair<'a>]) -> Result<SmallVec<[CopyPiece<'a>; 8]>> {
        let mut accesses = SmallVec::<[(BufferSlice<'a>, Access); 8]>::new();
        let mut pieces = SmallVec::new();
        for pair in pairs {
            let chips = self.copy_pieces(pair)?;
            for access in [(pair.source, Access::Read), (pair.destination, Access::Write)] {
                if accesses.iter().any(|&prior| copy_conflicts(prior, access)) {
                    return Err(Error::Busy);
                }
                accesses.push(access);
            }
            if pair.source.is_empty() {
                continue;
            }
            for chip in chips {
                pieces.push(CopyPiece {
                    chip,
                    source: pair.source.on(chip)?,
                    destination: pair.destination.on(chip)?,
                    stripes: self.stripes(pair.source.len()),
                });
            }
        }
        Ok(pieces)
    }

    fn copy_pieces(&self, pair: &CopyPair<'_>) -> Result<impl Iterator<Item = usize> + use<>> {
        if !pair.source.buffer().belongs_to(&self.allocator) || !pair.destination.buffer().belongs_to(&self.allocator) {
            return Err(Error::ForeignBuffer);
        }
        if pair.source.kind() == Kind::Sram || pair.destination.kind() == Kind::Sram {
            return Err(Error::Invalid("the host cannot transfer SRAM".into()));
        }
        if pair.source.len() != pair.destination.len() {
            return Err(Error::Invalid(format!(
                "source ({} bytes) and destination ({} bytes) lengths do not match",
                pair.source.len(),
                pair.destination.len(),
            )));
        }
        if pair.source.chip_mask() != pair.destination.chip_mask() {
            return Err(Error::Invalid("source and destination chips do not match".into()));
        }
        let chips = pair.source.chip_mask();
        Ok((0..usize::from(self.topology().chips)).filter(move |chip| chips & (1 << chip) != 0))
    }

    fn acquire_copy(&self, pieces: &[CopyPiece<'_>]) -> Result<Vec<Lease>> {
        let admission = Admission::begin();
        let mut leases = Vec::new();
        let mut entries = SLOT;
        for piece in pieces {
            if entries + piece.stripes > SLOT {
                leases.push(Lease::new(SLOT * 2));
                entries = 0;
            }
            entries += piece.stripes;
            leases.last_mut().expect("a piece creates its slot").enqueue(
                &admission,
                [
                    Request::from((piece.source, Access::Read)),
                    Request::from((piece.destination, Access::Write)),
                ],
            )?;
        }
        Ok(leases)
    }

    async fn run_copy(&self, pairs: &[CopyPair<'_>], access: Vec<Lease>) -> Result<()> {
        let pieces = self.plan_copy(pairs)?;
        if pieces.is_empty() {
            return Ok(());
        }
        if self.driver.pdma.is_none() {
            return self.stage_copy(&pieces, access).await;
        }
        let mut access = access.into_iter();
        let lease = access.next().expect("planned slot");
        self.work.collect(Contention::Wait);
        lease.ready().await?;
        let clusters = Topology {
            chips: 1,
            ..self.topology()
        }
        .clusters();
        let mut transfer = self.driver.dma.acquire().await?;
        transfer.hold(lease);
        let mut entries = 0;
        for piece in &pieces {
            if entries + piece.stripes > SLOT {
                transfer.submit().await?;
                let lease = access.next().expect("planned slot");
                lease.ready().await?;
                transfer = self.driver.dma.acquire().await?;
                transfer.hold(lease);
                entries = 0;
            }
            entries += piece.stripes;
            let chip = &self.driver.chips[piece.chip];
            let size = piece.source.len();
            let src = chip.base + piece.source.addr() as u64;
            let dst = chip.base + piece.destination.addr() as u64;
            let share = size.div_ceil(piece.stripes).next_multiple_of(4096).max(1);
            for (stripe, start) in (0..size).step_by(share).enumerate() {
                let cluster = piece.chip * clusters + stripe % clusters;
                let len = share.min(size - start) as u64;
                transfer.push(Route::Cluster(Copy::device(
                    cluster,
                    src + start as u64,
                    dst + start as u64,
                    len,
                )));
            }
        }
        transfer.submit().await
    }

    /// Reads each of `pieces` into one host buffer and writes it back, [`STAGING`] bytes at a time.
    /// A lease outlives the slots it covers, since a step's write follows its read's slot.
    async fn stage_copy(&self, pieces: &[CopyPiece<'_>], access: Vec<Lease>) -> Result<()> {
        let longest = pieces.iter().map(|piece| piece.source.len()).max().unwrap_or(0);
        let longest = longest.min(STAGING);
        // Delegated channels take no pageable memory.
        let pinned = (self.driver.dma.delegated())
            .then(|| Pinned::zeroed(longest))
            .transpose()?;
        let mut pageable = vec![0u8; if pinned.is_some() { 0 } else { longest }];
        let address = pageable.as_mut_ptr().expose_provenance() as u64;
        let host = |at: u64| match &pinned {
            Some(pinned) => Host::Owned(Arc::clone(pinned.dmabuf()), at),
            None => Host::Borrowed(address + at),
        };
        let mut access = access.into_iter();
        let mut lease = access.next().expect("planned slot");
        self.work.collect(Contention::Wait);
        lease.ready().await?;
        let yield_once = || {
            let mut yielded = false;
            std::future::poll_fn(move |context| {
                if std::mem::replace(&mut yielded, true) {
                    return std::task::Poll::Ready(());
                }
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            })
        };
        // Borrowed host bytes hold the poller through a step, so yield before starting on the
        // caller's submit poll and between steps so other work runs.
        yield_once().await;
        let mut entries = 0;
        for piece in pieces {
            if entries + piece.stripes > SLOT {
                lease = access.next().expect("planned slot");
                lease.ready().await?;
                entries = 0;
            }
            entries += piece.stripes;
            let size = piece.source.len();
            for start in (0..size).step_by(STAGING) {
                let len = STAGING.min(size - start);
                for (direction, view) in [(Direction::Read, piece.source), (Direction::Write, piece.destination)] {
                    self.stage(piece.chip, direction, &host, view.addr() + start, len)
                        .await
                        .inspect_err(|_| lease.poison())?;
                }
                yield_once().await;
            }
        }
        Ok(())
    }

    /// Moves `len` bytes, at most [`STAGING`], between the host memory `host` places each offset at
    /// and `address` in the memory of the chip ranked `chip`, on the kernel driver's channels.
    async fn stage(
        &self,
        chip: usize,
        direction: Direction,
        host: impl Fn(u64) -> Host,
        address: usize,
        len: usize,
    ) -> Result<()> {
        let chip = &self.driver.chips[chip];
        let mut transfer = self.driver.dma.acquire().await?;
        for range in self.driver.dma.chunks(len) {
            transfer.push(Route::Channel(Command::new(
                chip.index,
                direction,
                host(range.start as u64),
                chip.base + (address + range.start) as u64,
                range.len() as u64,
            )));
        }
        transfer.submit().await
    }
}

struct CopyPair<'a> {
    source: BufferSlice<'a>,
    destination: BufferSlice<'a>,
}

impl CopyPair<'_> {
    fn retain(&self) -> RetainedCopy {
        RetainedCopy {
            source: self.source.retain(),
            destination: self.destination.retain(),
            chips: self.source.chip_mask(),
        }
    }
}

struct RetainedCopy {
    source: crate::Buffer,
    destination: crate::Buffer,
    chips: u8,
}

impl RetainedCopy {
    fn pair(&self) -> CopyPair<'_> {
        CopyPair {
            source: (self.source.slice(..).expect("a buffer holds its own range")).selecting(self.chips),
            destination: (self.destination.slice(..).expect("a buffer holds its own range")).selecting(self.chips),
        }
    }
}

struct CopyPiece<'a> {
    chip: usize,
    source: BufferSlice<'a>,
    destination: BufferSlice<'a>,
    stripes: usize,
}

fn copy_conflicts(left: (BufferSlice<'_>, Access), right: (BufferSlice<'_>, Access)) -> bool {
    (left.1 == Access::Write || right.1 == Access::Write)
        && !left.0.is_empty()
        && !right.0.is_empty()
        && left.0.same_allocation(&right.0)
        && left.0.chip_mask() & right.0.chip_mask() != 0
        && left.0.addr() < right.0.addr() + right.0.len()
        && right.0.addr() < left.0.addr() + left.0.len()
}

/// One pair of a transfer: device bytes and the host bytes they move to or from.
struct Pair<'a> {
    view: BufferSlice<'a>,
    /// The host bytes' addresses.
    host: Range<usize>,
    pinned: Option<Backing<'a>>,
    /// The bytes a write copies, which the BAR4 window can store directly.
    source: Option<&'a [u8]>,
}

impl Pair<'_> {
    /// The pair as a transfer that outlives the caller's borrows holds it; only a pinned pair is
    /// retained.
    fn retain(&self) -> Retained {
        let backing = self.pinned.expect("a retained pair is pinned");
        Retained {
            buffer: self.view.retain(),
            chips: self.view.chip_mask(),
            host: self.host.clone(),
            allocation: Arc::clone(backing.dmabuf),
            registration: backing.registration.cloned(),
            offset: backing.offset(),
        }
    }
}

/// A pinned [`Pair`] that owns what it borrowed: its device bytes, and a reservation that keeps
/// its host bytes for this transfer ahead of any admitted later.
struct Retained {
    buffer: crate::Buffer,
    chips: u8,
    host: Range<usize>,
    allocation: Arc<DmaBuf>,
    registration: Option<Arc<Registration>>,
    offset: usize,
}

impl Retained {
    /// The pair this holds, borrowing from it.
    fn pair(&self) -> Pair<'_> {
        Pair {
            view: (self.buffer.slice(..).expect("a buffer holds its own range")).selecting(self.chips),
            host: self.host.clone(),
            pinned: Some(Backing {
                dmabuf: &self.allocation,
                registration: self.registration.as_ref(),
                offset: self.offset,
            }),
            source: None,
        }
    }
}

/// How a chip piece's bytes move.
#[derive(Clone, Copy)]
enum Way<'a> {
    /// Host stores through the chip's BAR4 window; only small writes take it.
    Window(Option<&'a [u8]>),
    /// Copies the chip's clusters run on their PDMA channels, `count` stripes taking turns
    /// among them.
    Stripes(&'a Arc<Registration>, usize),
    /// The kernel driver's channels.
    Chunks,
}

/// One chip's share of a pair, with how it moves.
struct Piece<'a> {
    chip: usize,
    view: BufferSlice<'a>,
    /// Where this chip's bytes start among the pair's host bytes.
    at: usize,
    pair: usize,
    way: Way<'a>,
    /// The slot entries this piece takes when it joins no command: a window store one, a copy or a
    /// command one per stripe or chunk.
    entries: usize,
}

type Stores<'a> = ArrayVec<(&'a Piece<'a>, Option<&'a [u8]>, Option<(Arc<DmaBuf>, usize)>), SLOT>;

/// What one queue slot of a transfer moves: the next `pieces` pieces of its plan, the driver
/// commands of the chunked ones, and their memory under one lease.
struct Slot {
    commands: ArrayVec<Command, SLOT>,
    lease: Lease,
    pieces: usize,
}

/// The largest write batch that goes through the BAR4 window: below it, a BAR4 store beats a DMA
/// round trip, mapped memory or not.
const MMIO_WRITE_LIMIT: usize = 2 << 10;
/// The smallest share of a chip piece a stripe moves: below it a stripe's own request costs more
/// than running beside the others saves.
const STRIPE: usize = 256 << 10;
/// Host bytes a copy without firmware DMA stages at most, whatever its length.
const STAGING: usize = 16 << 20;
// A staged step fits one slot, even in the commands of delegated channels.
const _: () = assert!(STAGING.div_ceil(DELEGATED_LIMIT) <= SLOT);
/// Entries one transfer holds.
const SLOT: usize = 64;
// A pair takes at most a stripe per channel, of a u8 channel mask, on every chip.
const _: () = assert!(rngd::MAX_CHIPS as usize * u8::BITS as usize <= SLOT);

#[cfg(test)]
mod tests {
    use std::task::{Context, Poll, Waker};

    use super::*;
    use crate::driver::dma::fake::Move;
    use crate::driver::kernel::Segment;

    /// Dropping an observer during an earlier access does not cancel any transfer pieces.
    #[test]
    fn completes_unobserved_transfer() {
        let device = crate::test::device(&[0, 1], 8);
        let len = MMIO_WRITE_LIMIT + 512;
        let mut host = crate::test::mapped(&device, vec![0, 0], len * 2);
        host.set_registration(None);
        let mut buffer = device.alloc(Kind::Dram, len).unwrap();
        let earlier = crate::buffer::Lease::acquire([(buffer.slice(..).unwrap(), Access::Write)]).unwrap();
        let fake = crate::driver::dma::fixture::transport(&device.driver.dma);
        let mut submitted = Box::pin(device.write([(host.slice(..), buffer.slice_mut(..).unwrap())]));
        assert!(
            submitted
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        drop(submitted);
        drop(earlier);
        device.work().complete(Contention::Wait);
        assert_eq!(fake.pending().len(), 2);
    }

    /// A small write reaches every chip through its window, whatever its queue slot held before.
    #[test]
    fn writes_small_bytes_after_a_smaller_transfer() {
        let mut context = Context::from_waker(Waker::noop());
        let device = crate::test::device(&[0, 1, 2, 3], 8);
        let fake = crate::driver::dma::fixture::transport(&device.driver.dma);
        let mut buffer = device.alloc(Kind::Dram, 64).unwrap();
        let mut host = crate::test::pinned();
        let mut read = Box::pin(device.read([(buffer.slice(..).unwrap().on(0).unwrap(), host.slice_mut(..64))]));
        let read = loop {
            if let Poll::Ready(result) = read.as_mut().poll(&mut context) {
                break result;
            }
            device.work().complete(Contention::Wait);
            fake.pending().into_iter().for_each(|tag| fake.respond(tag, Ok(0)));
        };
        assert_eq!(read, Ok(()));
        let bytes = [7; 4 * 64];
        let mut write = Box::pin(device.write([((&bytes[..]).into(), buffer.slice_mut(..).unwrap())]));
        assert_eq!(write.as_mut().poll(&mut context), Poll::Ready(Ok(())));
        assert!(fake.pending().is_empty(), "a small write moves through the window");
    }

    /// A submitted transfer crosses slot boundaries after its observer is dropped.
    #[test]
    fn completes_every_slot() {
        let device = crate::test::with(&[0], 8, Vec::new(), 1 << 20);
        let len = 4096;
        // Each pair moves bytes of its own allocation, so each takes a driver request of its own.
        let hosts = (0..65).map(|_| crate::test::pinned()).collect::<Vec<_>>();
        let buffer = device.alloc(Kind::Dram, len * 65).unwrap();
        let earlier = crate::buffer::Lease::acquire([(buffer.slice(..).unwrap(), Access::Write)]).unwrap();
        let fake = crate::driver::dma::fixture::transport(&device.driver.dma);
        let mut submitted = Box::pin(
            device.write(
                (hosts.iter().map(|host| host.slice(..)))
                    .zip((0..65).map(|index| BufferSliceMut(buffer.slice(index * len..(index + 1) * len).unwrap()))),
            ),
        );
        assert!(
            submitted
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        let mut synchronized = Box::pin(device.synchronize());
        drop(submitted);
        assert!(
            synchronized
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        drop(earlier);
        let mut count = 0;
        for _ in 0..8 {
            device.work().complete(Contention::Wait);
            for tag in fake.pending() {
                fake.respond(tag, Ok(0));
                count += 1;
            }
        }
        assert_eq!(count, 65);
        assert_eq!(
            synchronized.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(Ok(()))
        );
    }

    /// A running job may admit another transfer, as an epilogue reading pinned memory back does,
    /// and the job that admitted it still ends.
    #[test]
    fn admits_transfers_from_a_running_job() {
        let transfers = Arc::new(super::Transfers::new(Waker::noop().clone()));
        let inner = Arc::clone(&transfers);
        transfers.enqueue(async move { inner.enqueue(async {}) });
        let (polled, idle) = std::sync::mpsc::channel();
        let poller = Arc::clone(&transfers);
        std::thread::spawn(move || polled.send((poller.poll(), poller.poll())).unwrap());
        let idle = idle
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("polling a job that admits a transfer returns");
        assert_eq!(idle, (false, true));
        assert!(transfers.submitted().is_empty());
    }

    /// Without firmware DMA, `map` refuses pinned memory, and the kernel driver's channels move it
    /// instead of a cluster copy.
    #[test]
    fn moves_pinned_memory_on_driver_channels_without_firmware_dma() {
        let mut context = Context::from_waker(Waker::noop());
        let (device, _file) = crate::test::unreserved(&[0], 8);
        let mut host = crate::test::pinned();
        assert_eq!(
            std::pin::pin!(device.map(&mut host)).poll(&mut context),
            Poll::Ready(Err(Error::Unsupported(crate::driver::NO_FIRMWARE_DMA.into())))
        );
        let len = MMIO_WRITE_LIMIT + 512;
        let mut buffer = device.alloc(Kind::Dram, len).unwrap();
        let pairs = [(host.slice(..len), buffer.slice_mut(..).unwrap())];
        assert!(Box::pin(device.write(pairs)).as_mut().poll(&mut context).is_pending());
        assert!(device.driver.mailboxes.lock().unwrap()[0].idle());
    }

    /// Fragments between one chip and one pinned allocation move as one driver request that holds
    /// each fragment's segment in order; each other chip or allocation takes a request of its own.
    #[test]
    fn moves_fragments_of_one_allocation_as_one_request() {
        const FRAGMENTS: usize = 100;
        const PAGE: usize = 16;
        let device = crate::test::device(&[3, 1], 8);
        let buffer = device.alloc(Kind::Dram, 2 * FRAGMENTS * PAGE).unwrap();
        let mut fragments = (0..FRAGMENTS)
            .map(|f| buffer.alias(2 * f * PAGE..(2 * f + 1) * PAGE).unwrap())
            .collect::<Vec<_>>();
        let hosts = [crate::test::pinned(), crate::test::pinned()];
        // Fragment f moves between allocation f % 2, which holds its chip pieces one after another.
        let mut expected = std::collections::BTreeMap::<_, Vec<_>>::new();
        for (f, fragment) in fragments.iter().enumerate() {
            for (rank, chip) in device.driver.chips.iter().enumerate() {
                let view = fragment.slice(..).unwrap().on(rank).unwrap();
                let src = ((f / 2 * 2 + rank) * PAGE) as u64;
                let segment = (src, chip.base + view.addr() as u64, PAGE as u64);
                expected.entry((chip.index, f % 2)).or_default().push(segment);
            }
        }
        let pairs = (fragments.iter_mut().enumerate())
            .map(|(f, fragment)| {
                let at = f / 2 * 2 * PAGE;
                (hosts[f % 2].slice(at..at + 2 * PAGE), fragment.slice_mut(..).unwrap())
            })
            .collect::<Vec<_>>();
        let mut write = Box::pin(device.write(pairs));
        assert!(
            write
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        let mut commands = crate::driver::dma::fixture::commands(&device.driver.dma);
        commands.sort();
        let mut expected = (expected.into_iter())
            .map(|((chip, _), segments)| (chip, segments))
            .collect::<Vec<_>>();
        expected.sort();
        assert_eq!(commands, expected);
    }

    /// Delegated channels refuse pageable memory and take each segment of pinned memory, up to
    /// their limit, as a command of its own.
    #[test]
    fn delegates_one_segment_a_command() {
        let mut context = Context::from_waker(Waker::noop());
        let mut device = crate::test::with(&[0], 8, Vec::new(), 1 << 14);
        crate::driver::dma::fixture::delegate(&mut Arc::get_mut(&mut device.driver).unwrap().dma);
        let host = crate::test::pinned();
        let mut buffer = device.alloc(Kind::Dram, 8192).unwrap();
        let bytes = [0; 8192];
        let pageable = device.write([((&bytes[..]).into(), buffer.slice_mut(..).unwrap())]);
        assert_eq!(
            std::pin::pin!(pageable).poll(&mut context),
            Poll::Ready(Err(Error::Unsupported(DELEGATED_PAGEABLE.into())))
        );
        let mut fragments = [0, 4096].map(|at| buffer.alias(at..at + 2048).unwrap());
        let pairs = (fragments.iter_mut()).map(|fragment| (host.slice(..2048), fragment.slice_mut(..).unwrap()));
        let mut write = Box::pin(device.write(pairs));
        let context = &mut context;
        assert!(write.as_mut().poll(context).is_pending());
        let transfer = TransferContext {
            driver: Arc::clone(&device.driver),
            allocator: Arc::clone(&device.allocator),
            work: device.work(),
        };
        let owned = |at| Host::Owned(Arc::clone(host.dmabuf()), at);
        let mut staged = Box::pin(transfer.stage(0, Direction::Write, owned, 4096, DELEGATED_LIMIT + 1));
        assert!(staged.as_mut().poll(context).is_pending());
        let base = device.driver.chips[0].base;
        let mut commands = crate::driver::dma::fixture::commands(&device.driver.dma);
        commands.sort();
        let at = |fragment: &crate::Buffer| base + fragment.slice(..).unwrap().addr() as u64;
        let limit = DELEGATED_LIMIT as u64;
        let mut expected = [
            (0, at(&fragments[0]), 2048),
            (0, at(&fragments[1]), 2048),
            (0, base + 4096, limit),
            (limit, base + 4096 + limit, 1),
        ]
        .map(|segment| (0, vec![segment]));
        expected.sort();
        assert_eq!(commands, expected);
    }

    /// A chip piece moves in the fewest parts whose commands fit a slot, covering every byte once.
    #[test]
    fn splits_pieces_into_slots() {
        let device = crate::test::device(&[0], 8);
        let context = TransferContext {
            driver: Arc::clone(&device.driver),
            allocator: Arc::clone(&device.allocator),
            work: device.work(),
        };
        for size in [0, 1, 300 << 30, (300 << 30) + 1] {
            let mut end = 0;
            let mut parts = 0;
            for bytes in context.spans(Way::Chunks, size) {
                assert_eq!(bytes.start, end);
                assert!(context.driver.dma.chunks(bytes.len()).len() <= SLOT);
                end = bytes.end;
                parts += 1;
            }
            assert_eq!(end, size);
            assert_eq!(parts, context.driver.dma.chunks(size).len().div_ceil(SLOT).max(1));
        }
    }

    /// A transfer covers the selected chips in rank order and needs an exact host length.
    #[test]
    fn validates_transfer_extents() {
        let device = crate::test::device(&[3, 1], 8);
        let context = TransferContext {
            driver: Arc::clone(&device.driver),
            allocator: Arc::clone(&device.allocator),
            work: device.work(),
        };
        let buffer = device.alloc(Kind::Dram, 16).unwrap();
        for (view, bytes, expected) in [
            (buffer.slice(..).unwrap(), 32, vec![3, 1]),
            (buffer.slice(..).unwrap().on(1).unwrap(), 16, vec![1]),
        ] {
            assert_eq!(
                context
                    .pieces(&view, bytes)
                    .unwrap()
                    .map(|index| device.driver.chips[index].index)
                    .collect::<Vec<_>>(),
                expected,
            );
            assert!(matches!(context.pieces(&view, bytes - 1), Err(Error::Invalid(_))));
        }
        let sram = device.alloc(Kind::Sram, 16).unwrap();
        assert!(matches!(
            context.pieces(&sram.slice(..).unwrap(), 32),
            Err(Error::Invalid(_))
        ));
        let foreign = crate::test::allocator(0..512, 512).alloc(Kind::Dram, 16).unwrap();
        assert!(matches!(
            context.pieces(&foreign.slice(..).unwrap(), 16),
            Err(Error::ForeignBuffer)
        ));
    }

    /// A device copy validates extents, chip selection, SRAM, foreign buffers, and intra-batch conflicts before running.
    #[test]
    fn validates_copy_pairs_and_conflicts() {
        let mut context = Context::from_waker(Waker::noop());
        let device = crate::test::device(&[0, 1], 8);
        let src = device.alloc(Kind::Dram, 64).unwrap();
        let mut dst = device.alloc(Kind::Dram, 64).unwrap();
        let mut dst_other = device.alloc(Kind::Dram, 64).unwrap();
        let sram = device.alloc(Kind::Sram, 64).unwrap();
        let foreign = crate::test::allocator(0..512, 512).alloc(Kind::Dram, 64).unwrap();

        assert_eq!(
            std::pin::pin!(device.copy(std::iter::empty())).poll(&mut context),
            Poll::Ready(Ok(()))
        );
        assert_eq!(
            std::pin::pin!(device.copy([(src.slice(0..0).unwrap(), dst.slice_mut(0..0).unwrap())])).poll(&mut context),
            Poll::Ready(Ok(()))
        );
        assert!(matches!(
            std::pin::pin!(device.copy([(src.slice(..32).unwrap(), dst.slice_mut(..16).unwrap())])).poll(&mut context),
            Poll::Ready(Err(Error::Invalid(_)))
        ));
        assert!(matches!(
            std::pin::pin!(device.copy([(
                src.slice(..).unwrap().on(0).unwrap(),
                dst.slice_mut(..).unwrap().on(1).unwrap()
            )]))
            .poll(&mut context),
            Poll::Ready(Err(Error::Invalid(_)))
        ));
        assert!(matches!(
            std::pin::pin!(device.copy([(sram.slice(..).unwrap(), dst.slice_mut(..).unwrap())])).poll(&mut context),
            Poll::Ready(Err(Error::Invalid(_)))
        ));
        assert_eq!(
            std::pin::pin!(device.copy([(foreign.slice(..).unwrap(), dst.slice_mut(..).unwrap())])).poll(&mut context),
            Poll::Ready(Err(Error::ForeignBuffer))
        );
        let mut alias = src.alias(..).unwrap();
        assert_eq!(
            std::pin::pin!(device.copy([(src.slice(..32).unwrap(), alias.slice_mut(16..48).unwrap())]))
                .poll(&mut context),
            Poll::Ready(Err(Error::Busy))
        );
        let mut dst_alias = dst.alias(..).unwrap();
        assert_eq!(
            std::pin::pin!(device.copy([
                (src.slice(..32).unwrap(), dst.slice_mut(..32).unwrap()),
                (src.slice(32..).unwrap(), dst_alias.slice_mut(16..48).unwrap()),
            ]))
            .poll(&mut context),
            Poll::Ready(Err(Error::Busy))
        );
        assert_eq!(
            std::pin::pin!(device.copy([
                (src.slice(..32).unwrap(), dst.slice_mut(..32).unwrap()),
                (dst_alias.slice(..32).unwrap(), dst_other.slice_mut(..32).unwrap()),
            ]))
            .poll(&mut context),
            Poll::Ready(Err(Error::Busy))
        );
        assert!(Lease::acquire([(src.slice(..).unwrap(), Access::Write)]).is_ok());
        assert!(Lease::acquire([(dst.slice(..).unwrap(), Access::Write)]).is_ok());
    }

    /// Without firmware DMA, a copy moves every byte on each chip in bounded steps through the host.
    /// It waits behind earlier work, keeps both views held to its end, and completes unobserved.
    #[test]
    fn copies_through_host_without_firmware_dma() {
        let mut context = Context::from_waker(Waker::noop());
        let len = STAGING + 13;
        let device = unreserved(&[3, 1], 1 << 26);
        let src = device.alloc(Kind::Dram, len).unwrap();
        let mut dst = device.alloc(Kind::Dram, len + 2).unwrap();
        let view = dst.alias(..).unwrap();
        let fake = crate::driver::dma::fixture::transport(&device.driver.dma);
        let mut memory = [3, 1].map(|chip: u8| {
            let mut bytes = vec![0xee; 1 << 26];
            let source = &mut bytes[src.slice(..).unwrap().addr()..][..len];
            (source.iter_mut().enumerate()).for_each(|(at, byte)| *byte = (at * 31 + (at >> 8)) as u8 ^ chip);
            (chip, bytes)
        });

        let earlier = Lease::acquire([(src.slice(..).unwrap(), Access::Write)]).unwrap();
        let mut copy = Box::pin(device.copy([(src.slice(..).unwrap(), dst.slice_mut(1..=len).unwrap())]));
        assert!(copy.as_mut().poll(&mut context).is_pending());
        assert!(fake.pending().is_empty());
        let mut synchronized = Box::pin(device.synchronize());
        drop(copy);
        drop(earlier);

        let mut held = true;
        std::thread::scope(|scope| {
            let running = scope.spawn(|| while !device.work().complete(Contention::Wait) {});
            while !running.is_finished() {
                for (tag, moved) in fake.moves() {
                    let bytes = &mut memory.iter_mut().find(|(chip, _)| *chip == moved.chip).unwrap().1;
                    transfer(bytes, moved);
                    held &= [&src, &view].iter().all(|buffer| {
                        let bytes = buffer.slice(1..2).unwrap();
                        matches!(Lease::acquire([(bytes, Access::Write)]), Err(Error::Busy))
                    });
                    fake.respond(tag, Ok(0));
                }
                std::thread::yield_now();
            }
        });
        assert!(held, "both views stay held through every step");
        assert_eq!(synchronized.as_mut().poll(&mut context), Poll::Ready(Ok(())));
        for (_, bytes) in &memory {
            let copied = &bytes[view.slice(..).unwrap().addr()..][..len + 2];
            assert!(copied[1..=len] == bytes[src.slice(..).unwrap().addr()..][..len]);
            assert_eq!((copied[0], copied[len + 1]), (0xee, 0xee));
        }
        assert!(Lease::acquire([(src.slice(..).unwrap(), Access::Write)]).is_ok());
        assert!(Lease::acquire([(view.slice(..).unwrap(), Access::Write)]).is_ok());
    }

    /// A copy through the host that fails either way poisons its destination and leaves its source
    /// readable.
    #[test]
    fn poisons_only_destination_on_failed_copy_through_host() {
        for failing in [Direction::Read, Direction::Write] {
            let mut context = Context::from_waker(Waker::noop());
            let device = unreserved(&[0], 4096);
            let src = device.alloc(Kind::Dram, 64).unwrap();
            let mut dst = device.alloc(Kind::Dram, 64).unwrap();
            let fake = crate::driver::dma::fixture::transport(&device.driver.dma);
            let mut copy = Box::pin(device.copy([(src.slice(..).unwrap(), dst.slice_mut(..).unwrap())]));
            let result = std::thread::scope(|scope| {
                scope.spawn(|| {
                    loop {
                        for (tag, moved) in fake.moves() {
                            if moved.direction == failing {
                                return fake.respond(tag, Err(std::io::Error::other("copy failed")));
                            }
                            fake.respond(tag, Ok(0));
                        }
                        std::thread::yield_now();
                    }
                });
                loop {
                    if let Poll::Ready(result) = copy.as_mut().poll(&mut context) {
                        break result;
                    }
                    device.work().complete(Contention::Wait);
                }
            });
            assert!(matches!(result, Err(Error::Device(_))));
            drop(copy);
            assert_eq!(
                std::pin::pin!(src.slice(..).unwrap().ready(Access::Read)).poll(&mut context),
                Poll::Ready(Ok(()))
            );
            assert_eq!(
                std::pin::pin!(dst.slice(..).unwrap().ready(Access::Read)).poll(&mut context),
                Poll::Ready(Err(Error::Poisoned))
            );
        }
    }

    /// A device over `dram` bytes a chip whose kernel driver reserves no firmware DMA channels.
    fn unreserved(chips: &[u8], dram: usize) -> Device {
        let mut device = crate::test::with(chips, 8, Vec::new(), dram);
        Arc::get_mut(&mut device.driver).unwrap().pdma = None;
        device
    }

    /// Moves a command's bytes between the host and `memory`, which stands in for its chip's DRAM.
    fn transfer(memory: &mut [u8], moved: Move) {
        let Segment { src, dst, len } = moved.segment;
        let (host, device) = match moved.direction {
            Direction::Read => (dst, src),
            Direction::Write => (src, dst),
        };
        let device = &mut memory[(device - rngd::DEVICE_MEMORY.start) as usize..][..len as usize];
        let host = std::ptr::with_exposed_provenance_mut::<u8>(host as usize);
        // SAFETY: a published command keeps its host bytes alive and unused until it is answered.
        let host = unsafe { std::slice::from_raw_parts_mut(host, len as usize) };
        match moved.direction {
            Direction::Read => host.copy_from_slice(device),
            Direction::Write => device.copy_from_slice(host),
        }
    }

    /// A device copy submits on cluster mailboxes, waits behind earlier conflicting work, and completes unobserved.
    #[test]
    fn copies_device_slices_and_orders_after_prior_writes() {
        let mut context = Context::from_waker(Waker::noop());
        let (device, files) = crate::test::clusters(8, 4096);
        let src = device.alloc(Kind::Dram, 64).unwrap();
        let mut dst = device.alloc(Kind::Dram, 64).unwrap();
        let mut dst2 = device.alloc(Kind::Dram, 64).unwrap();
        let earlier = Lease::acquire([(src.slice(..).unwrap(), Access::Write)]).unwrap();

        let mut copy = Box::pin(device.copy([
            (src.slice(..).unwrap(), dst.slice_mut(..).unwrap()),
            (src.slice(..).unwrap(), dst2.slice_mut(..).unwrap()),
        ]));
        assert!(copy.as_mut().poll(&mut context).is_pending());
        assert!(device.driver.mailboxes.lock().unwrap()[0].idle());

        let mut synchronized = Box::pin(device.synchronize());
        drop(copy);
        assert!(synchronized.as_mut().poll(&mut context).is_pending());

        drop(earlier);
        device.work().complete(Contention::Wait);
        assert!(!device.driver.mailboxes.lock().unwrap()[0].idle());

        crate::test::respond(
            &files[0],
            &[
                (1, furiosa_opt_ipc::Answer(Ok(()))),
                (2, furiosa_opt_ipc::Answer(Ok(()))),
            ],
        );
        while !device.work().complete(Contention::Wait) {}
        assert_eq!(synchronized.as_mut().poll(&mut context), Poll::Ready(Ok(())));
        assert!(Lease::acquire([(src.slice(..).unwrap(), Access::Write)]).is_ok());
        assert!(Lease::acquire([(dst.slice(..).unwrap(), Access::Write)]).is_ok());
        assert!(Lease::acquire([(dst2.slice(..).unwrap(), Access::Write)]).is_ok());
    }

    /// A failed device copy poisons its destination allocation while keeping its source readable.
    #[test]
    fn poisons_only_destination_on_failed_copy() {
        let mut context = Context::from_waker(Waker::noop());
        let (device, files) = crate::test::clusters(8, 4096);
        let src = device.alloc(Kind::Dram, 64).unwrap();
        let mut dst = device.alloc(Kind::Dram, 64).unwrap();

        let mut copy = Box::pin(device.copy([(src.slice(..).unwrap(), dst.slice_mut(..).unwrap())]));
        assert!(copy.as_mut().poll(&mut context).is_pending());

        let failure = furiosa_opt_ipc::Failure::new(furiosa_opt_ipc::Status::BadArgs, "copy failed");
        crate::test::respond(&files[0], &[(1, furiosa_opt_ipc::Answer::<()>(Err(failure)))]);
        while !device.work().complete(Contention::Wait) {}
        assert!(matches!(
            copy.as_mut().poll(&mut context),
            Poll::Ready(Err(Error::Device(_)))
        ));
        drop(copy);
        assert_eq!(
            std::pin::pin!(src.slice(..).unwrap().ready(Access::Read)).poll(&mut context),
            Poll::Ready(Ok(()))
        );
        assert_eq!(
            std::pin::pin!(dst.slice(..).unwrap().ready(Access::Read)).poll(&mut context),
            Poll::Ready(Err(Error::Poisoned))
        );
    }
}
