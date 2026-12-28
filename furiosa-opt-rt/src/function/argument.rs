//! Borrowed call arguments and retained operand storage.

use std::sync::{Arc, Weak};

use crate::buffer::{Lease, Owner, Request};
use crate::pinned::{DmaBuf, Registration};
use crate::{Access, Blocks, Buffer, BufferSlice, BufferSliceMut, Device, Error, Hold, HostBufferSliceMut, Result};

/// A launch's arguments; device memory is checked against other work by the runtime's access
/// tracking when the launch is admitted, not by the view's borrow.
pub enum Argument<'a> {
    /// A word device code receives as it is.
    Value(u64),
    /// Memory the launch only reads.
    Read(BufferSlice<'a>),
    /// Memory the launch may write.
    Write(BufferSlice<'a>),
    /// Mapped pinned host memory the launch's device-issued DMA may read or write; the launch
    /// holds it as a whole, excluding everything except distinct ordered launches on the same registration.
    Host(HostBufferSliceMut<'a>),
}

impl<'a> From<BufferSlice<'a>> for Argument<'a> {
    fn from(view: BufferSlice<'a>) -> Self {
        Self::Read(view)
    }
}

impl<'a> From<BufferSliceMut<'a>> for Argument<'a> {
    fn from(view: BufferSliceMut<'a>) -> Self {
        Self::Write(view.0)
    }
}

impl Argument<'_> {
    /// The device storage this argument names, and whether the launch writes it.
    fn device(&self) -> Option<(BufferSlice<'_>, Access)> {
        match self {
            Self::Read(view) => Some((*view, Access::Read)),
            Self::Write(view) => Some((*view, Access::Write)),
            _ => None,
        }
    }
}

/// Operand storage allocated once at load and empty when the bind callback fills it.
pub struct Arguments {
    values: Vec<Operand>,
    access: Lease,
    owner: Owner,
    limit: usize,
    /// Completes the launches and transfers a host operand's lease conflicts with.
    device: Weak<Device>,
}

impl Arguments {
    pub(crate) fn new(capacity: usize, device: Weak<Device>) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            access: Lease::new(capacity + IMAGE),
            owner: Owner::Unordered,
            limit: capacity,
            device,
        }
    }

    /// Binds operand `index`; operands that are never bound are zero, and [`Error::Capacity`]
    /// past the function's argument count. Binding an index again must name the same operand,
    /// for memory its start, length, chips and access, so an image may list
    /// one slot twice. A host operand's memory is [`Error::Busy`] while another device access
    /// holds it.
    pub fn bind(&mut self, index: usize, argument: Argument<'_>) -> Result<()> {
        if index >= self.limit {
            return Err(Error::Capacity);
        }
        if index >= self.len() {
            self.values.resize_with(index + 1, || Operand::Unbound);
        }
        match &self.values[index] {
            Operand::Unbound => {
                let device = self.device.upgrade().expect("a function keeps its device");
                self.values[index] = Operand::new(argument, &device)?;
                Ok(())
            }
            bound if bound.names(&argument) => Ok(()),
            _ => Err(Error::Invalid(format!("operand {index} is bound to different storage"))),
        }
    }

    /// Makes `owner` the owner of the memory the next binding holds.
    pub(super) fn set_owner(&mut self, owner: Owner) {
        self.owner = owner;
    }

    /// Room for `regions` the caller holds beside the operands and the staged image.
    pub(super) fn reserve(&mut self, regions: usize) {
        // An operand that also reads blocks, or holds each chip's own, holds them in records of their own.
        let regions = regions
            + (self.values.iter())
                .map(|operand| operand.requests().count().saturating_sub(1))
                .sum::<usize>();
        if self.limit + IMAGE + regions > self.access.capacity() {
            self.access = Lease::new(self.limit + IMAGE + regions);
        }
    }

    pub(super) fn acquire<'a>(&mut self, held: impl IntoIterator<Item = Hold<'a>>) -> Result<()> {
        self.access.set_owner(self.owner);
        self.access.admit(
            self.values
                .iter()
                .flat_map(Operand::requests)
                .chain(held.into_iter().map(Request::from)),
        )
    }

    pub(super) fn poison(&self) {
        self.access.poison();
    }

    pub(crate) fn clear(&mut self) {
        self.access.clear();
        self.values.clear();
    }

    /// The operands bound so far, in argument order.
    pub(super) fn operands(&self) -> &[Operand] {
        &self.values
    }

    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }
}

pub(crate) enum Operand {
    /// An index no argument was bound to, encoded as zero.
    Unbound,
    Value(u64),
    Device {
        buffer: Buffer,
        chips: u8,
        access: Access,
    },
    Host {
        registration: Arc<Registration>,
        offset: u32,
        len: usize,
        allocation: Arc<DmaBuf>,
    },
}

impl Operand {
    /// `argument` as an operand of a launch on `device`.
    pub(crate) fn new(argument: Argument<'_>, device: &Device) -> Result<Self> {
        Ok(match argument {
            Argument::Value(value) => Self::Value(value),
            Argument::Host(view) => {
                device.driver.pdma()?;
                let backing = view
                    .pinned
                    .ok_or_else(|| Error::Invalid("a host operand must be pinned".into()))?;
                let registration = backing
                    .mapped_to(&device.allocator)
                    .ok_or_else(|| Error::Invalid("host memory has not been mapped to this device".into()))?;
                Self::Host {
                    registration: Arc::clone(registration),
                    offset: backing.offset() as u32,
                    len: view.len(),
                    allocation: Arc::clone(backing.dmabuf),
                }
            }
            _ => {
                let (view, access) = argument.device().expect("device argument");
                Self::Device {
                    buffer: view.retain(),
                    chips: view.chip_mask(),
                    access,
                }
            }
        })
    }

    pub(crate) fn encode(operands: &[Self], window: u64, column: usize, words: &mut [u64]) {
        for (word, operand) in words.iter_mut().zip(operands) {
            *word = match operand {
                Self::Unbound => 0,
                Self::Value(value) => *value,
                Self::Device { buffer, .. } => buffer.operand(window),
                Self::Host {
                    registration, offset, ..
                } => registration.operand(window, column, *offset),
            };
        }
    }

    /// Whether `argument` names this operand: the same value, or the same start, chips and access
    /// of the same memory.
    fn names(&self, argument: &Argument<'_>) -> bool {
        match (self, argument) {
            (Self::Value(value), Argument::Value(other)) => value == other,
            (Self::Device { access, .. }, _) => match (self.buffer(), argument.device()) {
                (Some(bound), Some((view, other))) => {
                    bound.ptr_eq(&view)
                        && bound.len() == view.len()
                        && *access == other
                        && bound.buffer().launch_blocks == view.retain().launch_blocks
                        && bound.buffer().launch_reads == view.retain().launch_reads
                }
                _ => false,
            },
            (
                Self::Host {
                    registration,
                    offset,
                    len,
                    ..
                },
                Argument::Host(view),
            ) => view.pinned.is_some_and(|backing| {
                backing
                    .registration
                    .is_some_and(|other| Arc::ptr_eq(registration, other))
                    && backing.offset() == *offset as usize
                    && view.len() == *len
            }),
            _ => false,
        }
    }

    fn buffer(&self) -> Option<BufferSlice<'_>> {
        match self {
            Self::Device { buffer, chips, .. } => Some(buffer.slice(..).expect("retained range").selecting(*chips)),
            _ => None,
        }
    }

    /// What a launch holds of this operand: the blocks its view is limited to with the operand's
    /// access and those it reads as a reader, else the whole view; a host operand's bytes.
    fn requests(&self) -> impl Iterator<Item = Request<'_>> {
        let (whole, limits) = match self {
            Self::Device { access, .. } => {
                let view = self.buffer().expect("device operand");
                let buffer = view.buffer();
                match buffer.launch_blocks.as_deref() {
                    Some(blocks) => {
                        let reads = buffer.launch_reads.as_deref().unwrap_or_default();
                        (None, Some((view, *access, blocks, reads)))
                    }
                    None => (Some(Request::from((view, *access))), None),
                }
            }
            Self::Host {
                allocation,
                registration,
                offset,
                len,
            } => {
                let backing = crate::pinned::Backing {
                    dmabuf: allocation,
                    registration: Some(registration),
                    offset: *offset as usize,
                };
                (Some(Request::host(backing, *len, Access::Write)), None)
            }
            Self::Unbound | Self::Value(_) => (None, None),
        };
        let limits = limits.into_iter().flat_map(|(view, access, blocks, reads)| {
            limited(view, access, blocks).chain(limited(view, Access::Read, reads))
        });
        whole.into_iter().chain(limits)
    }
}

/// The holds with `access` of `sets` in `view`: one set on every chip the view selects, or each
/// chip's own set on that chip, a chip whose set is empty or which the view leaves out holding none.
fn limited<'a>(view: BufferSlice<'a>, access: Access, sets: &'a [Blocks]) -> impl Iterator<Item = Request<'a>> {
    let every = sets.len() == 1;
    (sets.iter().enumerate()).filter_map(move |(chip, blocks)| {
        let view = match every {
            true => view,
            false if blocks.is_empty() => return None,
            false => view.on(chip).ok()?,
        };
        Some(Request::from(
            Hold::blocks(view, access, blocks).expect("mask was checked on this view"),
        ))
    })
}

/// Regions a launch holds beside its operands and the caller's: the staged image.
const IMAGE: usize = 1;

#[cfg(test)]
mod tests {
    use super::*;

    /// An operand protects its accessed pages until completion; unqualified operands protect every page.
    #[test]
    fn protects_accessed_pages() {
        use crate::Access::{Read, Write};
        use crate::Blocks;
        let device = Arc::new(crate::test::device(&[0], 8));
        let full = device.alloc(crate::memory::Kind::Dram, 512).unwrap();
        let mut scoped = full.alias(..).unwrap();
        let blocks = Blocks::new(128, 4, [1..2, 3..4]).unwrap();
        // SAFETY: the synthetic launch accesses only the two declared pages.
        unsafe { scoped.limit_launch(blocks).unwrap() };
        for (buffer, sparse) in [(&scoped, true), (&full, false)] {
            let mut arguments = Arguments::new(1, Arc::downgrade(&device));
            arguments.bind(0, Argument::Write(buffer.slice(..).unwrap())).unwrap();
            arguments.acquire([]).unwrap();
            for page in 0..4 {
                let view = full.slice(page * 128..(page + 1) * 128).unwrap();
                for access in [Read, Write] {
                    assert_eq!(Lease::acquire([(view, access)]).is_err(), !sparse || page % 2 == 1);
                }
            }
            arguments.clear();
            assert!(Lease::acquire([(full.slice(..).unwrap(), Write)]).is_ok());
        }
        let mut args = Arguments::new(1, Arc::downgrade(&device));
        args.bind(0, Argument::Write(scoped.slice(..).unwrap())).unwrap();
        assert!(args.bind(0, Argument::Write(full.slice(..).unwrap())).is_err());
    }

    /// A launch holds its read blocks as a reader: other readers share them, a write queued before
    /// the launch runs first, one queued after it waits, and a write-held block still excludes both.
    #[test]
    fn holds_read_blocks_as_a_reader() {
        use crate::Access::{Read, Write};
        use crate::Blocks;
        use crate::buffer::Admission;
        use crate::test::{Wakes, poll};
        use std::sync::mpsc;
        use std::time::Duration;
        let device = Arc::new(crate::test::device(&[0], 8));
        let full = device.alloc(crate::memory::Kind::Dram, 512).unwrap();
        let mut scoped = full.alias(..).unwrap();
        // SAFETY: the synthetic launch writes page 1 and reads page 3 alone.
        unsafe {
            scoped
                .limit_launch(Blocks::new(128, 4, std::iter::once(1..2)).unwrap())
                .unwrap();
            assert!(
                scoped
                    .limit_launch_reads(Blocks::new(128, 4, [1..2, 3..4]).unwrap())
                    .is_err()
            );
            scoped
                .limit_launch_reads(Blocks::new(128, 4, std::iter::once(3..4)).unwrap())
                .unwrap();
        }
        let page = |at: usize| full.slice(at * 128..(at + 1) * 128).unwrap();
        let queued = |at: usize, access| {
            let mut lease = Lease::new(1);
            lease
                .enqueue(&Admission::begin(), [Request::from((page(at), access))])
                .unwrap();
            lease
        };
        let wakes = Arc::new(Wakes::default());
        // A store queued on the read page before the launch does not delay its admission.
        let store = queued(3, Read);
        let mut arguments = Arguments::new(1, Arc::downgrade(&device));
        arguments.bind(0, Argument::Write(scoped.slice(..).unwrap())).unwrap();
        arguments.reserve(0);
        arguments.acquire([]).unwrap();
        drop(store);
        for (at, read, write) in [(0, true, true), (1, false, false), (2, true, true), (3, true, false)] {
            assert_eq!(Lease::acquire([(page(at), Read)]).is_ok(), read, "page {at}");
            assert_eq!(Lease::acquire([(page(at), Write)]).is_ok(), write, "page {at}");
        }
        // Queued behind the launch, a store of the read page runs at once; a load of it and a store
        // of the written page wait for the launch.
        let (store, load, written) = (queued(3, Read), queued(3, Write), queued(1, Read));
        assert_eq!(poll(&mut store.ready(), &wakes), std::task::Poll::Ready(Ok(())));
        assert!(poll(&mut load.ready(), &wakes).is_pending());
        assert!(poll(&mut written.ready(), &wakes).is_pending());
        arguments.clear();
        drop(store);
        assert_eq!(poll(&mut load.ready(), &wakes), std::task::Poll::Ready(Ok(())));
        assert_eq!(poll(&mut written.ready(), &wakes), std::task::Poll::Ready(Ok(())));
        drop((load, written));
        // A load queued on the read page before the launch runs first: the admission waits for it.
        let load = queued(3, Write);
        let (admitted, waited) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut arguments = Arguments::new(1, Arc::downgrade(&device));
                arguments.bind(0, Argument::Write(scoped.slice(..).unwrap())).unwrap();
                arguments.reserve(0);
                arguments.acquire([]).unwrap();
                admitted.send(()).unwrap();
                arguments.clear();
            });
            assert!(waited.recv_timeout(Duration::from_millis(100)).is_err());
            drop(load);
            waited.recv_timeout(Duration::from_secs(10)).unwrap();
        });
    }

    /// A launch holds each chip's own blocks on that chip alone: a copy on chip 0 of a block the launch
    /// writes only on chip 1 neither delays its admission nor waits for it, and the same copy on chip
    /// 1 waits for the launch and delays an admission queued behind it.
    #[test]
    fn holds_each_chip_apart() {
        use crate::Access::{Read, Write};
        use crate::Blocks;
        use crate::buffer::Admission;
        use crate::test::{Wakes, poll};
        use std::sync::mpsc;
        use std::task::Poll;
        use std::time::Duration;
        let device = Arc::new(crate::test::device(&[0, 1], 8));
        let full = device.alloc(crate::memory::Kind::Dram, 512).unwrap();
        let mut scoped = full.alias(..).unwrap();
        let blocks = |runs: &[std::ops::Range<usize>]| Blocks::new(128, 4, runs.iter().cloned()).unwrap();
        let one = || Blocks::new(128, 4, std::iter::once(1..2)).unwrap();
        // SAFETY: the synthetic launch reads page 1 on chip 0 and writes it on chip 1.
        unsafe {
            assert!(scoped.limit_launch_chips(vec![(blocks(&[]), one())]).is_err());
            let both = vec![(one(), one()), (one(), blocks(&[]))];
            assert!(scoped.limit_launch_chips(both).is_err());
            let parted = |parts: &[(usize, u32)]| Blocks::parted(128, 4, 4, [], parts.iter().copied()).unwrap();
            let shared = vec![
                (parted(&[(2, 0b0110)]), parted(&[(2, 0b0100)])),
                (blocks(&[]), blocks(&[])),
            ];
            assert!(scoped.limit_launch_chips(shared).is_err());
            let apart = vec![
                (parted(&[(2, 0b0011)]), parted(&[(2, 0b1100)])),
                (blocks(&[]), blocks(&[])),
            ];
            scoped.limit_launch_chips(apart).unwrap();
            scoped
                .limit_launch_chips(vec![(blocks(&[]), one()), (one(), blocks(&[]))])
                .unwrap();
        }
        let page = |chip: usize| full.slice(128..256).unwrap().on(chip).unwrap();
        let queued = |chip: usize, access| {
            let mut lease = Lease::new(1);
            lease
                .enqueue(&Admission::begin(), [Request::from((page(chip), access))])
                .unwrap();
            lease
        };
        let launch = |admitted: &mpsc::Sender<()>| {
            let mut arguments = Arguments::new(1, Arc::downgrade(&device));
            arguments.bind(0, Argument::Write(scoped.slice(..).unwrap())).unwrap();
            arguments.reserve(0);
            arguments.acquire([]).unwrap();
            admitted.send(()).unwrap();
            arguments
        };
        let wakes = Arc::new(Wakes::default());
        // A copy on chip 0 queued before the launch does not delay its admission.
        let (admitted, waited) = mpsc::channel();
        let store = queued(0, Read);
        let mut arguments = std::thread::scope(|scope| {
            let launched = scope.spawn(|| launch(&admitted));
            waited.recv_timeout(Duration::from_secs(10)).unwrap();
            launched.join().unwrap()
        });
        drop(store);
        for (chip, read, write) in [(0, true, false), (1, false, false)] {
            assert_eq!(Lease::acquire([(page(chip), Read)]).is_ok(), read, "chip {chip}");
            assert_eq!(Lease::acquire([(page(chip), Write)]).is_ok(), write, "chip {chip}");
        }
        // Queued behind the launch, a copy on chip 0 runs at once and one on chip 1 waits for it.
        let (other, own) = (queued(0, Read), queued(1, Read));
        assert_eq!(poll(&mut other.ready(), &wakes), Poll::Ready(Ok(())));
        assert!(poll(&mut own.ready(), &wakes).is_pending());
        arguments.clear();
        assert_eq!(poll(&mut own.ready(), &wakes), Poll::Ready(Ok(())));
        drop((other, own));
        // A copy on chip 1 queued before the launch runs first: the admission waits for it.
        let store = queued(1, Read);
        std::thread::scope(|scope| {
            scope.spawn(|| launch(&admitted).clear());
            assert!(waited.recv_timeout(Duration::from_millis(100)).is_err());
            drop(store);
            waited.recv_timeout(Duration::from_secs(10)).unwrap();
        });
    }

    /// Rebinding an operand cannot silently narrow the memory declared by the caller.
    #[test]
    fn refuses_different_extent() {
        let device = Arc::new(crate::test::device(&[0], 8));
        let buffer = device.alloc(crate::memory::Kind::Dram, 512).unwrap();
        let mut arguments = Arguments::new(1, Arc::downgrade(&device));
        arguments
            .bind(0, Argument::Write(buffer.slice(..100).unwrap()))
            .unwrap();
        assert!(matches!(
            arguments.bind(0, Argument::Write(buffer.slice(..200).unwrap())),
            Err(Error::Invalid(_)),
        ));
    }
}
