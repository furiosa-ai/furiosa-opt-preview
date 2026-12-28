//! Which admitted work holds each allocation's bytes, until the hardware is done with them.
//!
//! A lease holds host or device regions through completion; admission order bounds conflicting waits.

use std::cell::{Cell, UnsafeCell};
use std::collections::BTreeMap;
use std::ops::Range;
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Poll, Waker};

use super::{Access, Allocation, BufferSlice};
use crate::memory::Kind;
use crate::pinned::{DmaBuf, Registration};
use crate::{Error, Result};

/// Accesses held until dropped: reads exclude overlapping writes, writes every overlapping access.
pub struct Lease {
    records: Box<[Record]>,
    len: usize,
    owner: Owner,
}

impl Lease {
    /// Holds `holds`, each with its access; [`Error::Busy`] when two of them or another lease
    /// conflict, and then this one holds nothing.
    pub fn acquire<'a, H: Into<Hold<'a>>>(holds: impl IntoIterator<Item = H>) -> Result<Self> {
        let holds: Vec<Hold<'a>> = holds.into_iter().map(Into::into).collect();
        let mut lease = Self::new(holds.len());
        lease.extend(holds)?;
        Ok(lease)
    }

    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            records: (0..capacity)
                .map(|_| Record {
                    region: UnsafeCell::new(None),
                    prev: Cell::new(ptr::null()),
                    next: Cell::new(ptr::null()),
                })
                .collect(),
            len: 0,
            owner: Owner::Unordered,
        }
    }

    /// Makes `owner` the owner of the regions this batch acquires next.
    pub(crate) fn set_owner(&mut self, owner: Owner) {
        self.owner = owner;
    }

    /// Adds regions to this batch; a conflict releases only the regions this call added, since
    /// the earlier ones guard work already queued.
    pub(crate) fn extend<'a, T: Into<Request<'a>>>(&mut self, requests: impl IntoIterator<Item = T>) -> Result<()> {
        if let Owner::Ordered(_) = self.owner {
            assert_eq!(self.len, 0, "an ordered owner admits one complete batch");
        }
        let mark = self.len;
        coalesce(requests.into_iter().map(Into::into))
            .try_for_each(|request| self.hold(request, Queued::Excludes).map(drop))
            .inspect_err(|_| self.truncate(mark))?;
        self.seal();
        Ok(())
    }

    /// Adds a launch's regions as [`Self::extend`] does, except that queued work on their bytes does
    /// not refuse them: they wait for it, and work queued after them waits for them in turn.
    pub(crate) fn admit<'a, T: Into<Request<'a>>>(&mut self, requests: impl IntoIterator<Item = T>) -> Result<()> {
        if let Owner::Ordered(_) = self.owner {
            assert_eq!(self.len, 0, "an ordered owner admits one complete batch");
        }
        let mark = self.len;
        // Batches queue under the same lock, so in every allocation each one is all before these
        // regions or all after them, which leaves no cycle of work waiting for each other.
        let admission = Admission::begin();
        let behind = coalesce(requests.into_iter().map(Into::into))
            .try_fold(false, |behind, request| {
                self.hold(request, Queued::Precedes).map(|waits| waits | behind)
            })
            .inspect_err(|_| self.truncate(mark))?;
        self.seal();
        drop(admission);
        if behind {
            self.follow(mark).inspect_err(|_| self.truncate(mark))?;
        }
        Ok(())
    }

    /// A failed operation can leave its allocation unsafe even after its records are released.
    pub(crate) fn poison(&self) {
        (self.regions())
            .filter(|region| region.access == Access::Write)
            .for_each(Region::poison);
    }

    pub(crate) fn clear(&mut self) {
        self.truncate(0);
    }

    pub(crate) fn capacity(&self) -> usize {
        self.records.len()
    }

    /// Adds `requests` of queued work without refusing conflicts: [`Self::ready`] waits for them.
    /// `admission` keeps every region of one batch ahead of every later batch's, in every
    /// allocation, so two batches never wait for each other.
    pub(crate) fn enqueue<'a>(
        &mut self,
        admission: &Admission,
        requests: impl IntoIterator<Item = Request<'a>>,
    ) -> Result<()> {
        let mark = self.len;
        let mut requests = requests.into_iter().collect::<Vec<_>>();
        // Grouped by allocation, the lease's records there take one lock, one sequence and one list.
        // Byte order within an allocation lets a copy's adjacent pieces coalesce into one region.
        requests.sort_unstable_by_key(|request| (ptr::from_ref(request.memory.active()).addr(), request.bytes.start));
        let requests = coalesce(requests).collect::<Vec<_>>();
        (requests.chunk_by(|left, right| left.memory.same(right.memory)))
            .try_for_each(|group| {
                let mut active = group[0].memory.active().lock().unwrap_or_else(PoisonError::into_inner);
                if active.poisoned {
                    return Err(Error::Poisoned);
                }
                let requests = group
                    .iter()
                    .filter(|request| !request.bytes.is_empty() && request.chips != 0);
                if requests.clone().count() > self.capacity() - self.len {
                    return Err(Error::Capacity);
                }
                let sequence = active.admitted;
                for request in requests {
                    active.insert(
                        &self.records[self.len],
                        request.region(sequence, Some(*admission.batch)),
                    );
                    self.len += 1;
                }
                Ok(())
            })
            .inspect_err(|_| self.truncate(mark))
    }

    /// Resolves once the conflicting work admitted before this queued lease released its regions.
    /// Its batch's other leases do not count: a transfer checks each slot after the earlier ones end.
    pub(crate) fn ready(&self) -> impl Future<Output = Result<()>> + Send + '_ {
        std::future::poll_fn(|context| {
            let mut regions = self.regions().collect::<Vec<_>>();
            regions.sort_unstable_by_key(|region| ptr::from_ref(region.memory().active()).addr());
            for group in regions.chunk_by(|left, right| left.memory().same(right.memory())) {
                let mut active = group[0]
                    .memory()
                    .active()
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if active.poisoned {
                    return Poll::Ready(Err(Error::Poisoned));
                }
                if active.blocks(group, || {}) {
                    active.waiters.register(context.waker());
                    return Poll::Pending;
                }
            }
            Poll::Ready(Ok(()))
        })
    }

    /// The regions this batch holds.
    fn regions(&self) -> impl Iterator<Item = &Region> {
        self.records[..self.len].iter().map(|record| {
            // SAFETY: shared Lease methods preserve region; other owners may change only its links.
            unsafe { &*record.region.get() }.as_ref().expect("owned access")
        })
    }

    /// Holds `request` in this batch's next record, unless work already holding its bytes refuses
    /// it; true when queued work holds some of them, which `queued` says it then waits for.
    fn hold(&mut self, request: Request<'_>, queued: Queued) -> Result<bool> {
        // Nothing panics while a list is half updated, so a poisoned lock still guards a whole list.
        let mut active = request.memory.active().lock().unwrap_or_else(PoisonError::into_inner);
        if active.poisoned {
            return Err(Error::Poisoned);
        }
        if request.bytes.is_empty() || request.chips == 0 {
            return Ok(false);
        }
        let record = self.records.get(self.len).ok_or(Error::Capacity)?;
        let own = match request.memory.partitioned() {
            true => &self.records[..self.len],
            false => &[],
        };
        if active.refuses(&request, self.owner.on(request.memory), own) {
            return Err(Error::Busy);
        }
        let behind = active.blocker(&request, active.admitted).is_some();
        if behind && queued == Queued::Excludes {
            return Err(Error::Busy);
        }
        let sequence = active.admitted;
        active.insert(record, request.region(sequence, None));
        self.len += 1;
        Ok(behind)
    }

    /// Blocks until the queued work admitted before this batch's records from `mark` on released
    /// the bytes they conflict with; [`Error::Poisoned`] once that work left them unknown.
    fn follow(&self, mark: usize) -> Result<()> {
        for region in self.regions().skip(mark) {
            let mut active = region.memory().active().lock().unwrap_or_else(PoisonError::into_inner);
            let idle = Arc::clone(&active.idle);
            // Earlier records only leave, so each blocker is looked for once, not at every wake.
            while let Some(blocker) = active.blocker(&region.request(), region.sequence) {
                while !active.poisoned && active.batches.contains_key(&blocker) {
                    active = idle.wait(active).unwrap_or_else(PoisonError::into_inner);
                }
                if active.poisoned {
                    return Err(Error::Poisoned);
                }
            }
        }
        Ok(())
    }

    /// Gives an ordered batch's records its owner once its own aliases have been checked, which
    /// exempts them from conflicts with other ordered owners.
    fn seal(&self) {
        if let Owner::Unordered = self.owner {
            return;
        }
        for record in &self.records[..self.len] {
            // SAFETY: this Lease owns the region; its allocation mutex excludes list readers.
            let region = unsafe { &*record.region.get() }.as_ref().expect("owned access");
            let mut active = region.memory().active().lock().unwrap_or_else(PoisonError::into_inner);
            let owner = self.owner.on(region.memory());
            region.owner.set(owner);
            if let Owner::Ordered(_) = owner {
                active.unordered -= 1;
            }
        }
    }

    fn truncate(&mut self, len: usize) {
        for record in self.records[len..self.len].iter().rev() {
            // SAFETY: Lease owns this region until unlink; no shared Lease method can run concurrently.
            let region = unsafe { &*record.region.get() }.as_ref().expect("owned access");
            let waiters = {
                let mut active = region.memory().active().lock().unwrap_or_else(PoisonError::into_inner);
                let (prev, next) = (record.prev.replace(ptr::null()), record.next.replace(ptr::null()));
                // SAFETY: every neighbor remains linked and alive under this allocation's mutex.
                match (unsafe { prev.as_ref() }, region.batch) {
                    (Some(prev), _) => prev.next.set(next),
                    (None, None) => active.head = next,
                    (None, Some(batch)) if next.is_null() => {
                        active.batches.remove(&(batch, region.sequence));
                    }
                    (None, Some(batch)) => {
                        active.batches.insert((batch, region.sequence), next);
                    }
                }
                if let Some(next) = unsafe { next.as_ref() } {
                    next.prev.set(prev);
                }
                active.writers -= usize::from(region.access == Access::Write);
                match region.owner.get() {
                    Owner::Unordered => active.unordered -= 1,
                    Owner::Ordered(_) => {}
                }
                if active.head.is_null() && active.batches.is_empty() {
                    active.bytes = 0..0;
                }
                active.idle.notify_all();
                active.waiters.take()
            };
            // SAFETY: unlink excludes every traversal before clearing the retained allocation reference.
            unsafe { (*record.region.get()).take() };
            waiters.wake();
        }
        self.len = len;
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.clear();
    }
}

impl BufferSlice<'_> {
    /// Resolves once the launches and transfers admitted before this call that conflict with an
    /// `access` to this view have ended: a read waits for writers, a write for every access. Work
    /// admitted later is not waited for. [`Error::Poisoned`] once failed device work left the
    /// memory unknown.
    pub fn ready(self, access: Access) -> impl Future<Output = Result<()>> + Send + use<> {
        // The future outlives the view, so it keeps the memory as a record does.
        let held = Request::from((self, access)).region(0, None);
        let before = held
            .memory()
            .active()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .admitted;
        std::future::poll_fn(move |context| {
            let request = held.request();
            let mut active = request.memory.active().lock().unwrap_or_else(PoisonError::into_inner);
            if active.poisoned {
                return Poll::Ready(Err(Error::Poisoned));
            }
            let blocked = (access == Access::Write || active.writers != 0)
                && overlap(&request.bytes, &active.bytes)
                && active
                    .regions()
                    .any(|region| region.sequence < before && region.conflicts(&request));
            if !blocked {
                return Poll::Ready(Ok(()));
            }
            active.waiters.register(context.waker());
            Poll::Pending
        })
    }
}

impl super::Buffer {
    /// [`BufferSlice::ready`] for every byte on every chip.
    pub fn ready(&self, access: Access) -> impl Future<Output = Result<()>> + Send + use<> {
        self.slice(..).expect("a buffer holds its own range").ready(access)
    }
}

/// One batch of queued work being admitted. Records are numbered per allocation in the order they
/// are inserted, and a queued record waits for the lower-numbered ones of other work it conflicts
/// with; batches admitted one at a time are therefore ordered alike in every allocation, which
/// leaves no cycle of batches waiting for each other.
pub(crate) struct Admission {
    /// Holds off other batches; the count it guards numbers this one.
    batch: MutexGuard<'static, u64>,
}

impl Admission {
    /// Waits until no other batch is being admitted.
    pub(crate) fn begin() -> Self {
        static ADMITTED: Mutex<u64> = Mutex::new(0);
        let mut batch = ADMITTED.lock().unwrap_or_else(PoisonError::into_inner);
        *batch += 1;
        Self { batch }
    }
}

/// The wakers of the tasks waiting for some state to change, woken together once it does.
#[derive(Default)]
pub(crate) struct Waiters(Vec<Waker>);

impl Waiters {
    /// Adds `waker` unless one waking the same task already waits.
    pub(crate) fn register(&mut self, waker: &Waker) {
        if !self.0.iter().any(|waiting| waiting.will_wake(waker)) {
            self.0.push(waker.clone());
        }
    }

    /// Every waiting waker, to wake once the lock guarding this list is released.
    pub(crate) fn take(&mut self) -> Self {
        std::mem::take(self)
    }

    pub(crate) fn wake(self) {
        self.0.into_iter().for_each(Waker::wake);
    }
}

/// What queued work on bytes a hold conflicts with means for it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Queued {
    /// It refuses the hold, as work admitted at once does.
    Excludes,
    /// It runs first: the hold is a launch's, which waits for it.
    Precedes,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Owner {
    Ordered(u64),
    #[default]
    Unordered,
}

impl Owner {
    fn on(self, memory: MemoryRef<'_>) -> Self {
        match memory {
            MemoryRef::Device(allocation)
                if allocation.kind == Kind::DramShared && allocation.allocator.topology().chips > 1 =>
            {
                Self::Unordered
            }
            MemoryRef::Device(_) | MemoryRef::Host(_, _) => self,
        }
    }
}

#[derive(Default)]
pub(crate) struct Active {
    /// The records of work admitted at once, newest first.
    head: *const Record,
    /// The records of each queued lease, newest first, by its batch and sequence.
    batches: BTreeMap<(u64, u64), *const Record>,
    /// A conservative envelope; removing a record need not shrink it.
    bytes: Range<usize>,
    writers: usize,
    unordered: usize,
    unordered_bytes: Range<usize>,
    poisoned: bool,
    /// Records admitted so far, which numbers the next one.
    admitted: u64,
    /// Woken when a record leaves or the allocation is poisoned.
    waiters: Waiters,
    idle: Arc<Condvar>,
}

// SAFETY: the allocation mutex serializes every list access; linked records remain alive and fixed.
unsafe impl Send for Active {}

impl Active {
    /// Whether work admitted at once refuses `owner`'s `request` by conflicting with it, unless both
    /// are distinct ordered owners of memory they order alike, or the conflicting record is one of
    /// `own`, the request's batch's records on memory its owner partitions.
    fn refuses(&self, request: &Request<'_>, owner: Owner, own: &[Record]) -> bool {
        let overlaps = match owner {
            Owner::Ordered(_) => match request.memory {
                MemoryRef::Host(_, _) => overlap(&request.bytes, &self.bytes),
                MemoryRef::Device(_) => self.unordered != 0 && overlap(&request.bytes, &self.unordered_bytes),
            },
            Owner::Unordered => overlap(&request.bytes, &self.bytes),
        };
        let own = own.as_ptr_range();
        (request.access == Access::Write || self.writers != 0)
            && overlaps
            && self.linked(self.head).any(|record| {
                let region = record.region();
                let exempt = match (owner, region.owner.get()) {
                    (Owner::Ordered(left), Owner::Ordered(right)) => {
                        left != right && request.memory.ordered(region.memory())
                    }
                    (Owner::Unordered, _) | (_, Owner::Unordered) => false,
                };
                !exempt && !own.contains(&ptr::from_ref(record)) && region.conflicts(request)
            })
    }

    /// A queued lease admitted before `sequence`, by its batch and sequence, that holds bytes
    /// `request` conflicts with, if one does.
    fn blocker(&self, request: &Request<'_>, sequence: u64) -> Option<(u64, u64)> {
        if self.batches.is_empty()
            || (request.access == Access::Read && self.writers == 0)
            || !overlap(&request.bytes, &self.bytes)
        {
            return None;
        }
        (self.batches.iter())
            .find(|&(&(_, queued), &head)| queued < sequence && self.list(head).any(|other| other.conflicts(request)))
            .map(|(&key, _)| key)
    }

    /// Links `record`, now holding `region`, at the head of its list and widens the envelopes over
    /// it.
    fn insert(&mut self, record: &Record, region: Region) {
        self.bytes = if self.head.is_null() && self.batches.is_empty() {
            region.bytes.clone()
        } else {
            union(&self.bytes, &region.bytes)
        };
        self.unordered_bytes = if self.unordered == 0 {
            region.bytes.clone()
        } else {
            union(&self.unordered_bytes, &region.bytes)
        };
        self.writers += usize::from(region.access == Access::Write);
        self.unordered += 1;
        let head = match region.batch {
            Some(batch) => self.batches.entry((batch, region.sequence)).or_insert(ptr::null()),
            None => &mut self.head,
        };
        // SAFETY: this unused record is exclusively owned; publication uses its allocation lock.
        unsafe {
            *record.region.get() = Some(region);
            if let Some(head) = (*head).as_ref() {
                head.prev.set(ptr::from_ref(record));
            }
        }
        record.next.set(*head);
        *head = ptr::from_ref(record);
        self.admitted += 1;
    }

    /// Whether `requests`, one queued lease's regions in this allocation, wait for a conflicting
    /// region of other work admitted before them; `inspect` sees each comparison of two regions.
    /// It compares only regions whose bytes overlap.
    fn blocks(&self, requests: &[&Region], mut inspect: impl FnMut()) -> bool {
        let batch = requests[0].batch.expect("only queued work waits for readiness");
        let sequence = requests
            .iter()
            .fold(0, |sequence, request| sequence.max(request.sequence));
        let mut sorted = requests.to_vec();
        sorted.sort_unstable_by_key(|request| request.bytes.start);
        // Each sorted request's furthest end so far bounds the backward search.
        let reach = (sorted.iter())
            .scan(0, |end, request| {
                *end = request.bytes.end.max(*end);
                Some(*end)
            })
            .collect::<Vec<_>>();
        // Batches are admitted in turn, so earlier ones hold the lower numbers in every allocation.
        let earlier = self.batches.range(..(batch, 0)).map(|(_, head)| head);
        (std::iter::once(&self.head).chain(earlier))
            .flat_map(|head| self.list(*head))
            .any(|other| {
                if other.sequence >= sequence {
                    return false;
                }
                let before = sorted.partition_point(|request| request.bytes.start < other.bytes.end);
                (0..before)
                    .rev()
                    .take_while(|&at| reach[at] > other.bytes.start)
                    .any(|at| {
                        let request = sorted[at];
                        inspect();
                        other.sequence < request.sequence && other.conflicts(&request.request())
                    })
            })
    }

    /// [`Self::blocks`] comparing every pair of regions, the reference its search must match.
    #[cfg(test)]
    fn blocks_everywhere(&self, requests: &[&Region]) -> bool {
        let batch = requests[0].batch.expect("only queued work waits for readiness");
        let sequence = requests
            .iter()
            .fold(0, |sequence, request| sequence.max(request.sequence));
        let earlier = self.batches.range(..(batch, 0)).map(|(_, head)| head);
        (std::iter::once(&self.head).chain(earlier))
            .flat_map(|head| self.list(*head))
            .any(|other| {
                other.sequence < sequence
                    && requests
                        .iter()
                        .any(|request| other.sequence < request.sequence && other.conflicts(&request.request()))
            })
    }

    /// The linked records' regions: work admitted at once, then each queued lease's.
    fn regions(&self) -> impl Iterator<Item = &Region> {
        std::iter::once(&self.head)
            .chain(self.batches.values())
            .flat_map(|head| self.list(*head))
    }

    /// The regions of the records linked from `head`, newest first.
    fn list(&self, head: *const Record) -> impl Iterator<Item = &Region> {
        self.linked(head).map(Record::region)
    }

    /// The records linked from `head`, newest first.
    fn linked(&self, head: *const Record) -> impl Iterator<Item = &Record> {
        let mut next = head;
        std::iter::from_fn(move || {
            // SAFETY: the allocation lock `self` is borrowed from keeps each linked record alive.
            let record = unsafe { next.as_ref() }?;
            next = record.next.get();
            Some(record)
        })
    }
}

/// Unused records are unlinked: both neighbors are null.
struct Record {
    region: UnsafeCell<Option<Region>>,
    prev: Cell<*const Record>,
    next: Cell<*const Record>,
}

impl Record {
    /// The region of a linked record, which its allocation's lock, held by the caller, keeps.
    fn region(&self) -> &Region {
        // SAFETY: a linked record holds its region until it is unlinked under the same lock.
        unsafe { &*self.region.get() }.as_ref().expect("linked access")
    }
}

// SAFETY: records are published only in a boxed slice; moving Lease never moves a linked record.
unsafe impl Send for Record {}
// SAFETY: list access uses the allocation mutex. Only its exclusive Lease owner changes region;
// readers of that region finish under the same mutex before it is unlinked and cleared.
unsafe impl Sync for Record {}

/// A record's admitted request, owning the memory it holds until the record is released.
struct Region {
    allocation: Memory,
    bytes: Range<usize>,
    chips: u8,
    access: Access,
    /// The blocks of `bytes` held, if not all of them.
    blocks: Option<Blocks>,
    owner: Cell<Owner>,
    /// Records of the allocation admitted before this one; a queued lease's records there share it.
    sequence: u64,
    /// The batch that queued this region; work admitted at once has none.
    batch: Option<u64>,
}

impl Region {
    /// The memory this region holds, as a request names it.
    fn memory(&self) -> MemoryRef<'_> {
        match &self.allocation {
            Memory::Device(allocation) => MemoryRef::Device(allocation),
            Memory::Host(dmabuf, registration) => MemoryRef::Host(dmabuf, registration.as_ref()),
        }
    }

    /// The request this region admitted.
    fn request(&self) -> Request<'_> {
        Request {
            memory: self.memory(),
            bytes: self.bytes.clone(),
            chips: self.chips,
            access: self.access,
            blocks: self.blocks.as_ref(),
        }
    }

    /// Makes the allocation refuse every later access, and fails the waits on it.
    fn poison(&self) {
        let mut active = self.memory().active().lock().unwrap_or_else(PoisonError::into_inner);
        active.poisoned = true;
        active.idle.notify_all();
        let waiters = active.waiters.take();
        drop(active);
        waiters.wake();
    }

    /// Whether this region's access and `request`'s race: either writes, on a shared chip, at a
    /// byte both hold.
    fn conflicts(&self, request: &Request<'_>) -> bool {
        let common = self.bytes.start.max(request.bytes.start)..self.bytes.end.min(request.bytes.end);
        if (self.access == Access::Read && request.access == Access::Read)
            || self.chips & request.chips == 0
            || common.is_empty()
        {
            return false;
        }
        match (&self.blocks, request.blocks) {
            (None, None) => true,
            (Some(blocks), None) => blocks.reach(self.bytes.start, &common),
            (None, Some(blocks)) => blocks.reach(request.bytes.start, &common),
            (Some(left), Some(right)) => left.meets(self.bytes.start, right, request.bytes.start, &common),
        }
    }
}

/// One contiguous access a batch asks for, borrowing the memory it names from the caller.
pub(crate) struct Request<'a> {
    memory: MemoryRef<'a>,
    bytes: Range<usize>,
    chips: u8,
    access: Access,
    /// The blocks of `bytes` asked for, if not all of them.
    blocks: Option<&'a Blocks>,
}

impl<'a> Request<'a> {
    pub(crate) fn host(backing: crate::pinned::Backing<'a>, len: usize, access: Access) -> Self {
        Self {
            memory: MemoryRef::Host(backing.dmabuf, backing.registration),
            bytes: backing.offset..backing.offset + len,
            chips: 1,
            access,
            blocks: None,
        }
    }

    /// Blocks the CPU until no admitted work holds bytes this access conflicts with;
    /// [`Error::Poisoned`] once the memory is poisoned, since its contents are then unknown. The
    /// CPU holds nothing after the wait: the borrow its access comes from keeps new device work off
    /// the bytes.
    pub(crate) fn wait(&self) -> Result<()> {
        let mut active = self.memory.active().lock().unwrap_or_else(PoisonError::into_inner);
        let idle = Arc::clone(&active.idle);
        loop {
            if active.poisoned {
                return Err(Error::Poisoned);
            }
            if !active.refuses(self, Owner::Unordered, &[]) && active.blocker(self, u64::MAX).is_none() {
                return Ok(());
            }
            active = idle.wait(active).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The region a record holds for this request, as its allocation's `sequence`th record,
    /// queued by `batch` if any.
    fn region(&self, sequence: u64, batch: Option<u64>) -> Region {
        Region {
            allocation: match self.memory {
                MemoryRef::Device(allocation) => Memory::Device(Arc::clone(allocation)),
                MemoryRef::Host(dmabuf, registration) => Memory::Host(Arc::clone(dmabuf), registration.cloned()),
            },
            bytes: self.bytes.clone(),
            chips: self.chips,
            access: self.access,
            blocks: self.blocks.cloned(),
            // Batch members stay non-exempt until intra-launch aliases have been checked.
            owner: Cell::new(Owner::Unordered),
            sequence,
            batch,
        }
    }
}

/// The memory a record keeps alive.
enum Memory {
    Device(Arc<Allocation>),
    Host(Arc<DmaBuf>, Option<Arc<Registration>>),
}

/// The memory a request or record names, borrowed.
#[derive(Clone, Copy)]
enum MemoryRef<'a> {
    Device(&'a Arc<Allocation>),
    Host(&'a Arc<DmaBuf>, Option<&'a Arc<Registration>>),
}

impl<'a> MemoryRef<'a> {
    fn active(self) -> &'a Mutex<Active> {
        match self {
            Self::Device(allocation) => &allocation.active,
            Self::Host(allocation, _) => &allocation.active,
        }
    }

    fn same(self, other: MemoryRef<'_>) -> bool {
        match (self, other) {
            (Self::Device(left), MemoryRef::Device(right)) => Arc::ptr_eq(left, right),
            (Self::Host(left, _), MemoryRef::Host(right, _)) => Arc::ptr_eq(left, right),
            (Self::Device(_), MemoryRef::Host(_, _)) | (Self::Host(_, _), MemoryRef::Device(_)) => false,
        }
    }

    /// Whether the memory's owner keeps one launch's views of it apart.
    fn partitioned(self) -> bool {
        match self {
            Self::Device(allocation) => allocation.partitioned.load(Ordering::Relaxed),
            Self::Host(_, _) => false,
        }
    }

    fn ordered(self, other: MemoryRef<'_>) -> bool {
        match (self, other) {
            (Self::Device(_), MemoryRef::Device(_)) => true,
            (Self::Host(_, Some(left)), MemoryRef::Host(_, Some(right))) => Arc::ptr_eq(left, right),
            (Self::Host(_, None), _)
            | (_, MemoryRef::Host(_, None))
            | (Self::Device(_), MemoryRef::Host(_, Some(_)))
            | (Self::Host(_, Some(_)), MemoryRef::Device(_)) => false,
        }
    }
}

/// A request may borrow no longer than the requests it is admitted beside.
impl<'a: 'b, 'b> From<Hold<'a>> for Request<'b> {
    fn from(Hold { view, access, blocks }: Hold<'a>) -> Self {
        let start = view.buffer.offset + view.offset;
        Self {
            memory: MemoryRef::Device(&view.buffer.allocation),
            bytes: start..start + view.len,
            chips: view.chips,
            access,
            blocks,
        }
    }
}

impl<'a> From<(BufferSlice<'a>, Access)> for Request<'a> {
    fn from(pair: (BufferSlice<'a>, Access)) -> Self {
        Hold::from(pair).into()
    }
}

/// Memory a lease holds: a view with its access, every byte of it or only some equal blocks of it.
#[derive(Clone, Copy, Debug)]
pub struct Hold<'a> {
    view: BufferSlice<'a>,
    access: Access,
    blocks: Option<&'a Blocks>,
}

impl<'a> Hold<'a> {
    /// Only the `blocks` of `view`, which must tile it exactly; [`Error::Invalid`] otherwise.
    pub fn blocks(view: BufferSlice<'a>, access: Access, blocks: &'a Blocks) -> Result<Self> {
        if blocks.size.checked_mul(blocks.count) != Some(view.len) {
            return Err(Error::Invalid(format!(
                "{} blocks of {} bytes do not tile a view of {} bytes",
                blocks.count, blocks.size, view.len
            )));
        }
        Ok(Self {
            view,
            access,
            blocks: Some(blocks),
        })
    }

    pub(crate) fn view(&self) -> BufferSlice<'a> {
        self.view
    }
}

/// Every byte of the view.
impl<'a> From<(BufferSlice<'a>, Access)> for Hold<'a> {
    fn from((view, access): (BufferSlice<'a>, Access)) -> Self {
        Self {
            view,
            access,
            blocks: None,
        }
    }
}

/// Some of `count` equal blocks of `size` bytes, which a [`Hold`] names in a view they tile:
/// block `i` is the view's bytes `i * size..(i + 1) * size`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blocks {
    size: usize,
    count: usize,
    /// The blocks of a period that `members` and `parts` name, repeating to `count`; zero when `members` names
    /// every block.
    period: usize,
    /// One bit per block, or per block of a period: block `i` at bit `i % 64` of word `i / 64`.
    members: Arc<[u64]>,
    /// Blocks of a period held in part, ascending, none of them a member: each one's [`PARTS`] equal parts as a
    /// mask, part `j` at bit `j`, neither empty nor full.
    parts: Arc<[(usize, u32)]>,
}

/// Equal parts of a block that [`Blocks::parted`] names one by one.
const PARTS: usize = 32;

impl Blocks {
    /// The blocks each of `runs` covers, among `count` blocks of `size` bytes; [`Error::Invalid`]
    /// for blocks of no bytes or a run past `count`. Empty runs name nothing.
    pub fn new(size: usize, count: usize, runs: impl IntoIterator<Item = Range<usize>>) -> Result<Self> {
        if size == 0 {
            return Err(Error::Invalid("blocks must hold bytes".into()));
        }
        let mut members = vec![0u64; count.div_ceil(64)];
        for run in runs.into_iter().filter(|run| !run.is_empty()) {
            if run.end > count {
                return Err(Error::Invalid(format!("blocks {run:?} are not among {count} blocks")));
            }
            for (word, mask) in Self::words(run) {
                members[word] |= mask;
            }
        }
        Ok(Self {
            size,
            count,
            members: members.into(),
            period: 0,
            parts: Arc::from([]),
        })
    }

    /// The blocks each of `runs` covers in every `period` blocks, runs among the first `period`, of `count` blocks
    /// of `size` bytes; [`Error::Invalid`] unless `period` divides `count` or for a run past `period`.
    pub fn repeated(
        size: usize,
        count: usize,
        period: usize,
        runs: impl IntoIterator<Item = Range<usize>>,
    ) -> Result<Self> {
        if period == 0 || !count.is_multiple_of(period) {
            return Err(Error::Invalid(format!(
                "runs of {period} blocks do not repeat over {count}"
            )));
        }
        let pattern = Self::new(size, period, runs)?;
        Ok(Self {
            size,
            count,
            members: Self::tile(&pattern.members, period, count).into(),
            period: 0,
            parts: Arc::from([]),
        })
    }

    /// The blocks each of `runs` covers and the parts of the blocks `parts` names, both among the first `period`
    /// blocks, in every `period` blocks of `count` blocks of `size` bytes, the last period cut at `count`. A part
    /// names a block and a mask of its 32 equal parts, part `j` at bit `j`; a block named more than once holds every
    /// part named. [`Error::Invalid`] for no `period`, a run or a block past `period`, and unless 32 divides `size`
    /// when a part is named.
    pub fn parted(
        size: usize,
        count: usize,
        period: usize,
        runs: impl IntoIterator<Item = Range<usize>>,
        parts: impl IntoIterator<Item = (usize, u32)>,
    ) -> Result<Self> {
        if period == 0 {
            return Err(Error::Invalid(format!("runs of no blocks do not repeat over {count}")));
        }
        let pattern = Self::new(size, period, runs)?;
        let mut named = parts.into_iter().filter(|&(_, mask)| mask != 0).collect::<Vec<_>>();
        if !named.is_empty() && !size.is_multiple_of(PARTS) {
            return Err(Error::Invalid(format!(
                "{PARTS} parts do not divide blocks of {size} bytes"
            )));
        }
        if let Some(&(block, _)) = named.iter().find(|&&(block, _)| block >= period) {
            return Err(Error::Invalid(format!(
                "block {block} is not among the {period} blocks of a period"
            )));
        }
        named.sort_unstable_by_key(|&(block, _)| block);
        let mut members = pattern.members.to_vec();
        let mut kept: Vec<(usize, u32)> = Vec::with_capacity(named.len());
        for (block, mask) in named {
            match kept.last_mut() {
                Some((last, held)) if *last == block => *held |= mask,
                _ => kept.push((block, mask)),
            }
        }
        // A block a run covers or whose every part is named is a member, and one past `count` is none.
        kept.retain(|&(block, mask)| {
            if mask == u32::MAX {
                members[block / 64] |= 1 << (block % 64);
            }
            mask != u32::MAX && !pattern.contains(block) && block < count
        });
        Ok(Self::periodic(size, count, period, members, kept))
    }

    /// The blocks of `members` and `parts`, both of one period, repeating to `count`.
    fn periodic(size: usize, count: usize, period: usize, mut members: Vec<u64>, parts: Vec<(usize, u32)>) -> Self {
        // A period longer than `count` holds no block past it.
        for block in count..period {
            members[block / 64] &= !(1 << (block % 64));
        }
        Self {
            size,
            count,
            period,
            members: members.into(),
            parts: parts.into(),
        }
    }

    /// These blocks without those of `other`; [`Error::Invalid`] unless both divide the same bytes and, when either
    /// repeats a period, both repeat it.
    pub fn difference(&self, other: &Self) -> Result<Self> {
        self.alike(other)?;
        let period = self.period.max(other.period);
        if period == 0 {
            let members = (self.members.iter().zip(other.members.iter())).map(|(own, theirs)| own & !theirs);
            return Ok(Self {
                size: self.size,
                count: self.count,
                period: 0,
                members: members.collect(),
                parts: Arc::from([]),
            });
        }
        let (Some(own), Some(theirs)) = (self.repeating(period), other.repeating(period)) else {
            return Err(Error::Invalid(format!(
                "blocks that do not both repeat over {period} blocks"
            )));
        };
        let mut members = (own.iter().zip(&theirs))
            .map(|(own, theirs)| own & !theirs)
            .collect::<Vec<_>>();
        let mut places = (self.parts.iter().chain(other.parts.iter()))
            .map(|&(place, _)| place)
            .collect::<Vec<_>>();
        places.sort_unstable();
        places.dedup();
        let mut parts = Vec::with_capacity(places.len());
        for place in places {
            let kept = self.mask(place) & !other.mask(place);
            if kept != u32::MAX {
                members[place / 64] &= !(1 << (place % 64));
            }
            if kept != 0 && kept != u32::MAX {
                parts.push((place, kept));
            }
        }
        Ok(Self::periodic(self.size, self.count, period, members, parts))
    }

    /// The members of the first `period` blocks, when every period repeats them.
    fn repeating(&self, period: usize) -> Option<Vec<u64>> {
        match self.period {
            0 => {
                let first = (0..period.div_ceil(64))
                    .map(|word| self.window(word * 64) & (u64::MAX >> (64 - (period - word * 64).min(64))))
                    .collect::<Vec<_>>();
                (*Self::tile(&first, period, self.count) == *self.members).then_some(first)
            }
            own => (own == period).then(|| self.members.to_vec()),
        }
    }

    /// Whether these blocks and those of `other` hold a byte in common; [`Error::Invalid`] unless both divide the
    /// same bytes.
    pub(crate) fn overlaps(&self, other: &Self) -> Result<bool> {
        self.alike(other)?;
        Ok(self.meets(0, other, 0, &(0..self.size * self.count)))
    }

    /// [`Error::Invalid`] unless `other` divides the same bytes into blocks of the same size.
    fn alike(&self, other: &Self) -> Result<()> {
        if (self.size, self.count) != (other.size, other.count) {
            return Err(Error::Invalid(format!(
                "{} blocks of {} bytes and {} blocks of {} bytes",
                self.count, self.size, other.count, other.size
            )));
        }
        Ok(())
    }

    /// The membership of `count` blocks that repeats `pattern`'s of `period` blocks, the last period cut.
    fn tile(pattern: &[u64], period: usize, count: usize) -> Vec<u64> {
        let mut members = vec![0u64; count.div_ceil(64)];
        for start in (0..count).step_by(period) {
            let (word, shift) = (start / 64, start % 64);
            for (at, &bits) in pattern.iter().enumerate() {
                if let Some(low) = members.get_mut(word + at) {
                    *low |= bits << shift;
                }
                if shift != 0
                    && bits >> (64 - shift) != 0
                    && let Some(high) = members.get_mut(word + at + 1)
                {
                    *high |= bits >> (64 - shift);
                }
            }
        }
        if let Some(last) = members.last_mut()
            && !count.is_multiple_of(64)
        {
            *last &= u64::MAX >> (64 - count % 64);
        }
        members
    }

    fn contains(&self, block: usize) -> bool {
        let at = match self.period {
            0 => block,
            period => block % period,
        };
        self.members[at / 64] >> (at % 64) & 1 != 0
    }

    /// The parts held of `block`, every part of a member.
    fn mask(&self, block: usize) -> u32 {
        if self.contains(block) {
            return u32::MAX;
        }
        if self.parts.is_empty() {
            return 0;
        }
        let place = block % self.period;
        (self.parts.binary_search_by_key(&place, |&(place, _)| place)).map_or(0, |at| self.parts[at].1)
    }

    /// Whether these blocks and `other`'s, repeating one period, hold a part in common at one place of it, place `p`
    /// here lying over place `p + turn` of `other`'s.
    fn shares(&self, other: &Self, turn: usize) -> bool {
        let period = self.period;
        // Their places from `turn` on, then those before it, each as the place here it lies under.
        let from = other.parts.partition_point(|&(place, _)| place < turn);
        let turned = (other.parts[from..].iter().chain(&other.parts[..from]))
            .map(|&(place, mask)| ((place + period - turn) % period, mask));
        let (mut own, mut theirs) = (self.parts.iter().copied().peekable(), turned.peekable());
        while let (Some(&(mine, held)), Some(&(place, taken))) = (own.peek(), theirs.peek()) {
            if mine == place && held & taken != 0 {
                return true;
            }
            if mine <= place {
                own.next();
            }
            if place <= mine {
                theirs.next();
            }
        }
        false
    }

    /// Whether no block is a member, wholly or in part.
    pub(crate) fn is_empty(&self) -> bool {
        self.members.iter().all(|&word| word == 0) && self.parts.is_empty()
    }

    /// The blocks covering `bytes`, which lie inside the blocks starting at byte `start`.
    fn covering(&self, start: usize, bytes: &Range<usize>) -> Range<usize> {
        (bytes.start - start) / self.size..(bytes.end - start).div_ceil(self.size)
    }

    /// Whether a member or a held part covers a byte of `bytes`, the blocks starting at byte `start`.
    fn reach(&self, start: usize, bytes: &Range<usize>) -> bool {
        Self::words(self.covering(start, bytes)).any(|(word, mask)| self.window(word * 64) & mask != 0)
            || self.partial(start, bytes).next().is_some()
    }

    /// Each block held in part with a held part covering a byte of `bytes`, with the parts that do, the blocks
    /// starting at byte `start`.
    fn partial(&self, start: usize, bytes: &Range<usize>) -> impl Iterator<Item = (usize, u32)> {
        let (bytes, size, part, period) = (bytes.clone(), self.size, self.size / PARTS, self.period.max(1));
        let blocks = self.covering(start, &bytes);
        let periods = match self.parts.is_empty() {
            true => 0..0,
            false => blocks.start / period..blocks.end.div_ceil(period),
        };
        (periods.flat_map(move |at| {
            let first = at * period;
            let places = blocks.start.max(first) - first..blocks.end.min(first + period) - first;
            let from = self.parts.partition_point(|&(place, _)| place < places.start);
            (self.parts[from..].iter())
                .take_while(move |&&(place, _)| place < places.end)
                .map(move |&(place, mask)| (first + place, mask))
        }))
        .filter(|&(block, _)| !self.contains(block))
        .map(move |(block, mask)| {
            let at = start + block * size;
            let low = bytes.start.saturating_sub(at) / part;
            let high = (bytes.end - at).min(size).div_ceil(part);
            (block, mask & (u32::MAX >> (PARTS - high)) & (u32::MAX << low))
        })
        .filter(|&(_, mask)| mask != 0)
    }

    /// Whether a member or held part of these blocks, starting at byte `start`, and one of `other`, starting at
    /// byte `from`, cover a byte of `bytes`, which lies inside both.
    fn meets(&self, start: usize, other: &Blocks, from: usize, bytes: &Range<usize>) -> bool {
        if start < from {
            return other.meets(from, self, start, bytes);
        }
        if self.size != other.size || !(start - from).is_multiple_of(self.size) {
            // ponytail: blocks on different grids walk one side's members, O(blocks).
            return self.held(start, bytes).any(|bytes| other.reach(from, &bytes));
        }
        // Block `i` here is block `i + shift` of `other`.
        let shift = (start - from) / self.size;
        // Blocks of one period compare by one period over whole blocks of a period or more.
        let whole = [bytes.start, bytes.end]
            .iter()
            .all(|&at| (at - start).is_multiple_of(self.size));
        if self.period != 0 && self.period == other.period && whole && self.covering(start, bytes).len() >= self.period
        {
            return self.intersects(other, shift % self.period);
        }
        Self::words(self.covering(start, bytes))
            .any(|(word, mask)| self.window(word * 64) & mask & other.window(word * 64 + shift) != 0)
            || self
                .partial(start, bytes)
                .any(|(block, mask)| other.mask(block + shift) & mask != 0)
            || other
                .partial(from, bytes)
                .any(|(block, _)| self.contains(block - shift))
    }

    /// Whether these blocks and `other`'s, repeating one period, hold a byte in common at one place of it, place `p`
    /// here lying over place `p + turn` of `other`'s.
    fn intersects(&self, other: &Self, turn: usize) -> bool {
        let period = self.period;
        let members = (0..period.div_ceil(64)).any(|word| {
            let places = u64::MAX >> (64 - (period - 64 * word).min(64));
            self.members[word] & other.turned(64 * word + turn) & places != 0
        });
        let own = (self.parts.iter()).any(|&(place, _)| other.contains((place + turn) % period));
        let theirs = (other.parts.iter()).any(|&(place, _)| self.contains((place + period - turn) % period));
        members || own || theirs || self.shares(other, turn)
    }

    /// The membership of 64 places of a period from place `first % period` on, wrapping at its end.
    fn turned(&self, first: usize) -> u64 {
        let (mut turned, mut at) = (0, 0);
        while at < 64 {
            let place = (first + at) % self.period;
            let take = (self.period - place).min(64 - at);
            turned |= (self.bits(place) & (u64::MAX >> (64 - take))) << at;
            at += take;
        }
        turned
    }

    /// The 64 bits of `members` from bit `first` on.
    fn bits(&self, first: usize) -> u64 {
        let word = |index: usize| self.members.get(index).copied().unwrap_or(0);
        match (first / 64, first % 64) {
            (index, 0) => word(index),
            (index, offset) => word(index) >> offset | word(index + 1) << (64 - offset),
        }
    }

    /// The membership of the 64 blocks from block `first` on, `first` in the lowest bit.
    fn window(&self, first: usize) -> u64 {
        match (self.period, self.count.saturating_sub(first)) {
            (0, _) => self.bits(first),
            (_, 0) => 0,
            (_, left) => self.turned(first) & (u64::MAX >> (64 - left.min(64))),
        }
    }

    /// The bytes of each member and each held part inside `bytes`, the blocks starting at byte `start`.
    fn held(&self, start: usize, bytes: &Range<usize>) -> impl Iterator<Item = Range<usize>> {
        let (size, part) = (self.size, self.size / PARTS);
        let members = (self.covering(start, bytes))
            .filter(|&block| self.contains(block))
            .map(move |block| {
                let at = start + block * size;
                at..at + size
            });
        let parts = self.partial(start, bytes).flat_map(move |(block, mask)| {
            let at = start + block * size;
            (0..PARTS)
                .filter(move |j| mask >> j & 1 != 0)
                .map(move |j| at + j * part..at + (j + 1) * part)
        });
        let bytes = bytes.clone();
        (members.chain(parts)).map(move |held| held.start.max(bytes.start)..held.end.min(bytes.end))
    }

    /// The membership words that hold `blocks`, each with the bits of `blocks` it holds.
    fn words(blocks: Range<usize>) -> impl Iterator<Item = (usize, u64)> {
        (blocks.start / 64..blocks.end.div_ceil(64)).map(move |word| {
            let low = blocks.start.max(word * 64) - word * 64;
            let high = blocks.end.min(word * 64 + 64) - word * 64;
            (word, (u64::MAX >> (64 - high)) & (u64::MAX << low))
        })
    }
}

fn coalesce<'a>(requests: impl IntoIterator<Item = Request<'a>>) -> impl Iterator<Item = Request<'a>> {
    let mut requests = requests.into_iter().peekable();
    std::iter::from_fn(move || {
        let mut request = requests.next()?;
        while let Some(next) = requests.next_if(|next| {
            request.blocks.is_none()
                && next.blocks.is_none()
                && next.memory.same(request.memory)
                && next.chips == request.chips
                && next.access == request.access
                && next.bytes.start == request.bytes.end
        }) {
            request.bytes.end = next.bytes.end;
        }
        Some(request)
    })
}

fn overlap(left: &Range<usize>, right: &Range<usize>) -> bool {
    left.start < right.end && right.start < left.end
}

fn union(left: &Range<usize>, right: &Range<usize>) -> Range<usize> {
    left.start.min(right.start)..left.end.max(right.end)
}

#[cfg(test)]
mod tests {
    use Access::{Read, Write};

    use super::*;
    use crate::buffer::Buffer;
    use crate::memory::Kind;
    use crate::test::{Wakes, poll, woken};

    fn view(buffer: &Buffer, bytes: Range<usize>, chips: u8) -> BufferSlice<'_> {
        BufferSlice {
            chips,
            ..buffer.slice(bytes).unwrap()
        }
    }

    fn allocation(bytes: usize) -> Buffer {
        crate::test::allocator(0..bytes.next_multiple_of(512), bytes.next_multiple_of(512))
            .alloc(Kind::Dram, bytes)
            .unwrap()
    }

    /// Readiness compares a fragment of a transfer only with the earlier regions of other work in
    /// its allocation that overlap it: fragments beside disjoint regions cost no comparison.
    #[test]
    fn compares_fragments_with_other_work() {
        let buffer = allocation(8192);
        // Separate fragments, so none coalesce; other work holds later bytes, conflicting with none.
        let fragment = |index: usize| Request::from((buffer.slice(8 * index..8 * index + 4).unwrap(), Write));
        let other = |index: usize| (buffer.slice(4096 + 64 * index..4096 + 64 * index + 32).unwrap(), Write);
        let wakes = Arc::new(Wakes::default());
        // Fragments, regions of other work admitted before them, fragments of the transfer's other slot.
        let cases = [(1, 0, 0), (64, 0, 64), (64, 3, 0), (256, 3, 64)];
        let comparisons = cases.map(|(fragments, earlier, slot)| {
            let held = (0..earlier)
                .map(|index| match index {
                    0 => {
                        let mut lease = Lease::new(1);
                        lease
                            .enqueue(&Admission::begin(), [Request::from(other(index))])
                            .unwrap();
                        lease
                    }
                    _ => Lease::acquire([other(index)]).unwrap(),
                })
                .collect::<Vec<_>>();
            let admission = Admission::begin();
            let mut previous = Lease::new(slot);
            previous
                .enqueue(&admission, (0..slot).map(|index| fragment(256 + index)))
                .unwrap();
            let mut lease = Lease::new(fragments);
            lease.enqueue(&admission, (0..fragments).map(fragment)).unwrap();
            drop(admission);
            let later = Lease::acquire([other(earlier)]).unwrap();
            let requests = lease.regions().collect::<Vec<_>>();
            let active = requests[0].memory().active().lock().unwrap();
            let mut count = 0;
            assert!(!active.blocks(&requests, || count += 1));
            drop(active);
            assert_eq!(poll(&mut lease.ready(), &wakes), Poll::Ready(Ok(())));
            drop((held, previous, later));
            count
        });
        assert_eq!(comparisons, [0, 0, 0, 0]);
    }

    /// An earlier region is compared with exactly the fragments it overlaps.
    #[test]
    fn compares_only_overlapping_fragments() {
        let buffer = allocation(8192);
        let fragment = |index: usize| Request::from((buffer.slice(8 * index..8 * index + 4).unwrap(), Read));
        let held = Lease::acquire([(buffer.slice(0..800).unwrap(), Read)]).unwrap();
        let mut lease = Lease::new(256);
        lease.enqueue(&Admission::begin(), (0..256).map(fragment)).unwrap();
        let requests = lease.regions().collect::<Vec<_>>();
        let active = requests[0].memory().active().lock().unwrap();
        let mut count = 0;
        assert!(!active.blocks(&requests, || count += 1));
        drop(active);
        assert_eq!(count, 100);
        drop((lease, held));
    }

    /// A small deterministic generator for the property tests.
    struct Draw(u64);

    impl Draw {
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % bound as u64) as usize
        }

        fn access(&mut self) -> Access {
            if self.below(3) == 0 { Write } else { Read }
        }

        fn chips(&mut self) -> u8 {
            1 + self.below(3) as u8
        }
    }

    /// Pieces of one queued copy, in a random order: runs of adjacent pieces, overlapping and repeated
    /// ones, mostly of one access, in either of two allocations.
    fn pieces(draw: &mut Draw, buffers: &[Buffer; 2]) -> Vec<(usize, Range<usize>, u8, Access)> {
        let (access, chips) = (draw.access(), draw.chips());
        let mut pieces = Vec::new();
        for _ in 0..1 + draw.below(6) {
            let (memory, size) = (draw.below(2), 8 * (1 + draw.below(4)));
            let start = 8 * draw.below(48);
            for at in 0..1 + draw.below(5) {
                let bytes = start + at * size..start + (at + 1) * size;
                if bytes.end <= buffers[memory].len() {
                    let piece_access = if draw.below(8) == 0 { draw.access() } else { access };
                    let piece_chips = if draw.below(8) == 0 { draw.chips() } else { chips };
                    pieces.push((memory, bytes, piece_chips, piece_access));
                }
            }
        }
        for index in (1..pieces.len()).rev() {
            pieces.swap(index, draw.below(index + 1));
        }
        pieces
    }

    /// Whether `lease`'s queued regions wait for earlier work, in each of `buffers` and as its
    /// readiness resolves.
    fn waits(lease: &Lease, buffers: &[Buffer; 2], wakes: &Arc<Wakes>) -> ([bool; 2], bool) {
        let regions = lease.regions().collect::<Vec<_>>();
        let blocked = std::array::from_fn(|memory| {
            let mine = (regions.iter().copied())
                .filter(|region| region.memory().same(MemoryRef::Device(&buffers[memory].allocation)))
                .collect::<Vec<_>>();
            !mine.is_empty() && mine[0].memory().active().lock().unwrap().blocks(&mine, || {})
        });
        (blocked, poll(&mut lease.ready(), wakes).is_pending())
    }

    /// A copy whose pieces coalesce waits for exactly the earlier work it would wait for piece by
    /// piece: same answers in every allocation, on random pieces and random earlier work.
    #[test]
    fn coalesced_pieces_wait_as_pieces_do() {
        let buffers = [allocation(512), allocation(512)];
        let wakes = Arc::new(Wakes::default());
        let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
        let (mut merged, mut blocked) = (0, 0);
        for _ in 0..2000 {
            // Earlier work: queued copies and work admitted at once, of random access and chips.
            let mut earlier = Vec::new();
            for _ in 0..draw.below(4) {
                let pieces = pieces(&mut draw, &buffers);
                let mut lease = Lease::new(pieces.len());
                let requests = (pieces.iter()).map(|(memory, bytes, chips, access)| {
                    Request::from((view(&buffers[*memory], bytes.clone(), *chips), *access))
                });
                lease.enqueue(&Admission::begin(), requests).unwrap();
                earlier.push(lease);
            }
            for _ in 0..draw.below(3) {
                let (memory, start) = (draw.below(2), 8 * draw.below(60));
                let bytes = start..start + 8 * (1 + draw.below(4));
                if let Ok(lease) = Lease::acquire([(view(&buffers[memory], bytes, draw.chips()), draw.access())]) {
                    earlier.push(lease);
                }
            }
            let pieces = pieces(&mut draw, &buffers);
            let request = |(memory, bytes, chips, access): &(usize, Range<usize>, u8, Access)| {
                Request::from((view(&buffers[*memory], bytes.clone(), *chips), *access))
            };
            let admission = Admission::begin();
            let mut whole = Lease::new(pieces.len());
            whole.enqueue(&admission, pieces.iter().map(request)).unwrap();
            let mut single = Lease::new(pieces.len());
            for piece in &pieces {
                single.enqueue(&admission, [request(piece)]).unwrap();
            }
            drop(admission);
            assert!(whole.len <= single.len);
            let answer = waits(&whole, &buffers, &wakes);
            assert_eq!(answer, waits(&single, &buffers, &wakes), "{pieces:?}");
            merged += usize::from(whole.len < single.len);
            blocked += usize::from(answer.1);
            drop((whole, single, earlier));
        }
        // The draws cover both outcomes often: coalesced copies, and copies that wait.
        assert!(merged > 500 && blocked > 200, "merged {merged}, blocked {blocked}");
    }

    /// Readiness's search over overlapping regions answers as comparing every pair does, on random
    /// queued copies beside random earlier work, in each allocation.
    #[test]
    fn searched_waits_match_every_pair() {
        let buffers = [allocation(512), allocation(512)];
        let mut draw = Draw(0x2545_f491_4f6c_dd1d);
        let (mut checked, mut blocked) = (0, 0);
        for _ in 0..2000 {
            let mut leases = Vec::new();
            for _ in 0..1 + draw.below(5) {
                if draw.below(3) == 0 {
                    let (memory, start) = (draw.below(2), 8 * draw.below(60));
                    let bytes = start..start + 8 * (1 + draw.below(4));
                    if let Ok(lease) = Lease::acquire([(view(&buffers[memory], bytes, draw.chips()), draw.access())]) {
                        leases.push(lease);
                    }
                    continue;
                }
                let pieces = pieces(&mut draw, &buffers);
                let mut lease = Lease::new(pieces.len());
                let requests = (pieces.iter()).map(|(memory, bytes, chips, access)| {
                    Request::from((view(&buffers[*memory], bytes.clone(), *chips), *access))
                });
                lease.enqueue(&Admission::begin(), requests).unwrap();
                leases.push(lease);
            }
            for lease in leases
                .iter()
                .filter(|lease| lease.regions().any(|region| region.batch.is_some()))
            {
                let regions = lease.regions().collect::<Vec<_>>();
                for buffer in &buffers {
                    let mine = (regions.iter().copied())
                        .filter(|region| region.memory().same(MemoryRef::Device(&buffer.allocation)))
                        .collect::<Vec<_>>();
                    if mine.is_empty() {
                        continue;
                    }
                    let active = mine[0].memory().active().lock().unwrap();
                    let answer = active.blocks(&mine, || {});
                    assert_eq!(answer, active.blocks_everywhere(&mine));
                    checked += 1;
                    blocked += usize::from(answer);
                }
            }
            drop(leases);
        }
        // The draws cover both answers often.
        assert!(checked > 4000 && blocked > 500, "checked {checked}, blocked {blocked}");
    }

    /// A slot waits for the conflicting work admitted before it, launches between its transfer's
    /// slots and earlier transfers included, but not for its transfer's other slots or later work.
    #[test]
    fn waits_for_earlier_work_of_others() {
        let buffer = allocation(512);
        let write = |bytes: Range<usize>| Request::from((buffer.slice(bytes).unwrap(), Write));
        let wakes = Arc::new(Wakes::default());
        let admission = Admission::begin();
        let mut first = Lease::new(2);
        first.enqueue(&admission, [write(0..64), write(256..320)]).unwrap();
        let launch = Lease::acquire([(buffer.slice(128..192).unwrap(), Read)]).unwrap();
        let mut second = Lease::new(2);
        second.enqueue(&admission, [write(128..192), write(0..64)]).unwrap();
        drop(admission);
        let admission = Admission::begin();
        let mut later = Lease::new(2);
        later.enqueue(&admission, [write(256..320), write(0..64)]).unwrap();
        drop(admission);

        assert_eq!(poll(&mut first.ready(), &wakes), Poll::Ready(Ok(())));
        assert!(poll(&mut second.ready(), &wakes).is_pending());
        assert!(poll(&mut later.ready(), &wakes).is_pending());
        let wakeups = woken(&wakes);
        drop(launch);
        assert!(woken(&wakes) > wakeups);
        assert_eq!(poll(&mut second.ready(), &wakes), Poll::Ready(Ok(())));
        drop(first);
        assert!(poll(&mut later.ready(), &wakes).is_pending());
        drop(second);
        assert_eq!(poll(&mut later.ready(), &wakes), Poll::Ready(Ok(())));
    }

    /// Queued leases released in any order leave the rest waited for, and a released lease queues
    /// again behind the work queued meanwhile.
    #[test]
    fn releases_queued_leases() {
        let buffer = allocation(512);
        let write = |bytes: Range<usize>| Request::from((buffer.slice(bytes).unwrap(), Write));
        // Two separate fragments, so each slot links two records.
        let slot = |index: usize| {
            [
                write(128 * index..128 * index + 16),
                write(128 * index + 32..128 * index + 48),
            ]
        };
        let wakes = Arc::new(Wakes::default());
        let admission = Admission::begin();
        let mut slots = [0, 1, 2].map(|index| {
            let mut lease = Lease::new(2);
            lease.enqueue(&admission, slot(index)).unwrap();
            lease
        });
        drop(admission);
        let admission = Admission::begin();
        let mut later = Lease::new(3);
        later
            .enqueue(
                &admission,
                [0, 1, 2].map(|index| write(128 * index + 32..128 * index + 48)),
            )
            .unwrap();
        drop(admission);

        slots[1].clear();
        assert!(poll(&mut later.ready(), &wakes).is_pending());
        slots[0].clear();
        assert!(poll(&mut later.ready(), &wakes).is_pending());
        let admission = Admission::begin();
        slots[0].enqueue(&admission, slot(0)).unwrap();
        drop(admission);
        slots[2].clear();
        assert_eq!(poll(&mut later.ready(), &wakes), Poll::Ready(Ok(())));
        assert!(poll(&mut slots[0].ready(), &wakes).is_pending());
        later.clear();
        assert_eq!(poll(&mut slots[0].ready(), &wakes), Poll::Ready(Ok(())));
        slots[0].clear();
        Lease::acquire([(buffer.slice(..).unwrap(), Write)]).unwrap();
    }

    /// A queued lease without records for all its regions holds none of them.
    #[test]
    fn rolls_back_queued_overflow() {
        let buffers = [allocation(256), allocation(256)];
        let regions = buffers
            .iter()
            .flat_map(|buffer| [0..16, 32..48].map(|bytes| Request::from((buffer.slice(bytes).unwrap(), Write))));
        let mut lease = Lease::new(3);
        assert_eq!(lease.enqueue(&Admission::begin(), regions), Err(Error::Capacity));
        let whole = buffers.each_ref().map(|buffer| (buffer.slice(..).unwrap(), Write));
        Lease::acquire(whole).unwrap();
    }

    /// A queued access waits exactly for the earlier work it races with in its allocation: a shared
    /// byte on a shared chip, with a write on either side.
    #[test]
    fn waits_for_racing_work() {
        let buffer = allocation(256);
        let wakes = Arc::new(Wakes::default());
        // Earlier work's (bytes, chips, access), then the queued one's, and whether it waits.
        for (held, queued, waits) in [
            ((0..64, 1, Write), (0..64, 1, Read), true),
            ((0..64, 1, Read), (32..96, 1, Write), true),
            ((0..64, 1, Read), (0..64, 1, Read), false),
            ((0..64, 1, Write), (63..64, 1, Read), true),
            ((0..64, 1, Write), (64..128, 1, Write), false),
            ((0..64, 3, Write), (0..64, 2, Read), true),
            ((0..64, 2, Write), (0..64, 1, Write), false),
            ((0..64, 1, Write), (32..32, 1, Write), false),
            ((0..64, 1, Write), (0..64, 0, Write), false),
        ] {
            let (bytes, chips, access) = held.clone();
            let _held = Lease::acquire([(view(&buffer, bytes, chips), access)]).unwrap();
            let (bytes, chips, access) = queued.clone();
            let mut lease = Lease::new(1);
            let region = Request::from((view(&buffer, bytes, chips), access));
            lease.enqueue(&Admission::begin(), [region]).unwrap();
            assert_eq!(
                poll(&mut lease.ready(), &wakes).is_pending(),
                waits,
                "{held:?} {queued:?}"
            );
        }

        // Fragments alternating between two allocations at the same offsets wait in each only for
        // that allocation's earlier work.
        let (left, right) = (allocation(256), allocation(256));
        fn write(buffer: &Buffer, bytes: Range<usize>) -> Request<'_> {
            Request::from((buffer.slice(bytes).unwrap(), Write))
        }
        let earlier = Lease::acquire([(right.slice(64..80).unwrap(), Read)]).unwrap();
        let mut lease = Lease::new(4);
        let fragments = [(&left, 0..16), (&right, 0..16), (&left, 64..80), (&right, 64..80)];
        lease
            .enqueue(
                &Admission::begin(),
                fragments.map(|(buffer, bytes)| write(buffer, bytes)),
            )
            .unwrap();
        let mut later = Lease::new(1);
        later.enqueue(&Admission::begin(), [write(&left, 0..16)]).unwrap();
        assert!(poll(&mut lease.ready(), &wakes).is_pending());
        drop(earlier);
        assert_eq!(poll(&mut lease.ready(), &wakes), Poll::Ready(Ok(())));
        assert!(poll(&mut later.ready(), &wakes).is_pending());
        drop(lease);
        assert_eq!(poll(&mut later.ready(), &wakes), Poll::Ready(Ok(())));
    }

    /// Two batches that queue the same two allocations in opposite orders, at the same time, wait
    /// one for the other and never each for the other.
    #[test]
    fn orders_concurrent_batches() {
        let (left, right) = (allocation(256), allocation(256));
        fn region(buffer: &Buffer) -> Request<'_> {
            Request::from((buffer.slice(..).unwrap(), Write))
        }
        let batch = |first: &Buffer, second: &Buffer| {
            let admission = Admission::begin();
            let mut lease = Lease::new(2);
            lease.enqueue(&admission, [region(first)]).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            lease.enqueue(&admission, [region(second)]).unwrap();
            lease
        };
        let (forward, backward) = std::thread::scope(|scope| {
            let forward = scope.spawn(|| batch(&left, &right));
            std::thread::sleep(std::time::Duration::from_millis(5));
            let backward = scope.spawn(|| batch(&right, &left));
            (forward.join().unwrap(), backward.join().unwrap())
        });
        let wakes = Arc::new(Wakes::default());
        let (mut forward_ready, mut backward_ready) = (forward.ready(), backward.ready());
        let ready = [poll(&mut forward_ready, &wakes), poll(&mut backward_ready, &wakes)];
        assert_eq!(ready.iter().filter(|ready| ready.is_ready()).count(), 1, "{ready:?}");
        drop((forward_ready, backward_ready));
        let (earlier, mut later) = if ready[0].is_ready() {
            (forward, backward)
        } else {
            (backward, forward)
        };
        drop(earlier);
        assert_eq!(poll(&mut later.ready(), &wakes), Poll::Ready(Ok(())));
        later.clear();
    }

    /// A write excludes any overlapping access on a shared chip, however earlier ones ended, and
    /// coalescing views never widens or narrows what is held.
    #[test]
    fn excludes_overlapping_writes() {
        let buffer = allocation(256);
        let first = buffer.slice(..128).unwrap();
        for (bytes, chips, access, conflict) in [
            (0..128, 1, Read, true),
            (0..128, 1, Write, true),
            (127..256, 3, Read, true),
            (128..256, 1, Write, false),
            (0..128, 2, Write, false),
            (128..128, 1, Write, false),
        ] {
            let mut held = Lease::new(1);
            let mut next = Lease::new(1);
            held.extend([(first, Write)]).unwrap();
            assert_eq!(
                next.extend([(view(&buffer, bytes, chips), access)]),
                if conflict { Err(Error::Busy) } else { Ok(()) },
            );
        }
        let mut readers = Lease::new(2);
        readers
            .extend([(view(&buffer, 0..256, 1), Read), (view(&buffer, 0..256, 3), Read)])
            .unwrap();
        readers.clear();
        let [left, middle, right] = [0..64, 64..128, 128..192].map(|bytes| buffer.slice(bytes).unwrap());
        let (mut outer, mut reader, mut next) = (Lease::new(2), Lease::new(1), Lease::new(1));
        outer.extend([(left, Write), (right, Write)]).unwrap();
        reader.extend([(middle, Read)]).unwrap();
        outer.clear();
        next.extend([(middle, Read)]).unwrap();
        outer.extend([(right, Write), (left, Write)]).unwrap();
        next.clear();
        assert_eq!(next.extend([(middle, Write)]), Err(Error::Busy));
        reader.clear();
        next.extend([(middle, Write)]).unwrap();
        outer.clear();
        assert_eq!(reader.extend([(middle, Read)]), Err(Error::Busy));
        next.clear();
        reader.extend([(buffer.slice(..).unwrap(), Write)]).unwrap();

        // Contiguous views of one allocation hold one record that guards their whole span.
        {
            let buffer = allocation(256);
            let [left, right] = [0..64, 64..128].map(|bytes| buffer.slice(bytes).unwrap());
            let mut held = Lease::new(1);
            held.extend([(left, Write), (right, Write)]).unwrap();
            let mut next = Lease::new(1);
            assert_eq!(next.extend([(view(&buffer, 100..110, 1), Read)]), Err(Error::Busy));
            next.extend([(view(&buffer, 128..256, 1), Write)]).unwrap();
        }

        // Adjacent independent allocations keep separate ownership and access lists.
        {
            let space = crate::test::allocator(0..4096, 4096);
            let first = space.alloc(Kind::Dram, 512).unwrap();
            let second = space.alloc(Kind::Dram, 512).unwrap();
            let (first, second) = if first.addr() < second.addr() {
                (&first, &second)
            } else {
                (&second, &first)
            };
            assert_eq!(first.addr() + first.len(), second.addr());
            let _first = Lease::acquire([(first.slice(..).unwrap(), Write)]).unwrap();
            assert!(Lease::acquire([(second.slice(..).unwrap(), Write)]).is_ok());
        }

        // A launch holding adjacent blocks: a transfer into a covered block is Busy, one into the
        // gap between blocks is admitted, and the launch's own overlapping alias of the blocks is Busy.
        let buffer = allocation(4096);
        for (blocks, transfer, admitted) in [
            ([0..512, 512..1024], 700..800, false),
            ([0..512, 1024..1536], 512..1024, true),
        ] {
            let behind = blocks.map(|block| buffer.alias(block).unwrap());
            let _launch = Lease::acquire(behind.iter().map(|buffer| (buffer.slice(..).unwrap(), Write))).unwrap();
            let transfer = Lease::acquire([(buffer.slice(transfer).unwrap(), Write)]);
            assert_eq!(transfer.err(), (!admitted).then_some(Error::Busy));
        }
        let behind = [
            buffer.alias(..512).unwrap(),
            buffer.alias(512..1024).unwrap(),
            buffer.alias(256..768).unwrap(),
        ];
        let launch = Lease::acquire(behind.iter().map(|buffer| (buffer.slice(..).unwrap(), Write)));
        assert!(matches!(launch, Err(Error::Busy)));
    }

    /// A lease holds its own overlapping views of memory its owner partitions, and other work still
    /// conflicts with every byte they cover; unpartitioned, the overlap is Busy.
    #[test]
    fn holds_its_own_overlapping_views_of_partitioned_memory() {
        let buffer = allocation(1024);
        let views = [0..512, 256..768].map(|bytes| buffer.alias(bytes).unwrap());
        let launch = || Lease::acquire(views.iter().map(|view| (view.slice(..).unwrap(), Write)));
        assert!(matches!(launch(), Err(Error::Busy)));
        // SAFETY: no device code reaches the views.
        unsafe { buffer.partition() };
        let held = launch().unwrap();
        let other = |bytes, access| Lease::acquire([(buffer.slice(bytes).unwrap(), access)]);
        assert!(matches!(other(700..800, Read), Err(Error::Busy)));
        assert!(other(768..1024, Write).is_ok());
        drop(held);
        assert!(other(0..1024, Write).is_ok());
    }

    /// Runs name every block they cover, across word edges, and nothing else; a difference keeps the
    /// blocks the other set lacks; runs past the blocks and sets of other geometry are refused.
    #[test]
    fn blocks_cover_their_runs() {
        let runs = [0..1, 3..5, 60..70, 127..129, 190..200, 9..9];
        let blocks = Blocks::new(64, 200, runs.clone()).unwrap();
        assert!((0..200).all(|block| blocks.contains(block) == runs.iter().any(|run| run.contains(&block))));
        assert!(matches!(
            Blocks::new(64, 200, std::iter::once(199..201)),
            Err(Error::Invalid(_))
        ));
        assert!(Blocks::new(64, 200, std::iter::once(250..250)).is_ok());
        assert!(matches!(Blocks::new(0, 200, []), Err(Error::Invalid(_))));

        let other = Blocks::new(64, 200, [4..64, 195..196]).unwrap();
        assert_eq!(
            blocks.difference(&other).unwrap(),
            Blocks::new(64, 200, [0..1, 3..4, 64..70, 127..129, 190..195, 196..200]).unwrap()
        );
        for geometry in [Blocks::new(64, 199, []), Blocks::new(32, 200, [])] {
            assert!(matches!(blocks.difference(&geometry.unwrap()), Err(Error::Invalid(_))));
        }
    }

    /// Runs repeated every period cover the blocks the same runs shifted to each period's start cover.
    #[test]
    fn repeated_runs_cover_every_period() {
        for (period, count) in [(70, 280), (64, 192), (1, 5), (130, 130)] {
            let runs = [0..1, 3..5, (period / 2)..period, 9..9];
            let runs: Vec<Range<usize>> = runs
                .into_iter()
                .map(|run| run.start.min(period)..run.end.min(period))
                .collect();
            let shifted = (0..count)
                .step_by(period)
                .flat_map(|start| runs.iter().map(move |run| start + run.start..start + run.end));
            assert_eq!(
                Blocks::repeated(64, count, period, runs.clone()).unwrap(),
                Blocks::new(64, count, shifted).unwrap(),
                "period {period}"
            );
        }
        assert!(matches!(Blocks::repeated(64, 200, 70, []), Err(Error::Invalid(_))));
        assert!(matches!(
            Blocks::repeated(64, 140, 70, std::iter::once(69..71)),
            Err(Error::Invalid(_))
        ));
    }

    /// A lease holding some blocks of a view excludes, by each one's access, only accesses reaching
    /// them, admitted at once or queued; its own holds of disjoint blocks do not conflict.
    #[test]
    fn holds_only_named_blocks() {
        let buffer = allocation(1024);
        let span = buffer.slice(..512).unwrap();
        let written = Blocks::new(64, 8, [1..2, 3..4]).unwrap();
        let read = Blocks::new(64, 8, std::iter::once(5..7)).unwrap();
        // The view after the span, with the same access, which a hold of blocks must not absorb.
        let after = (buffer.slice(512..576).unwrap(), Write).into();
        let _held = Lease::acquire([
            Hold::blocks(span, Write, &written).unwrap(),
            after,
            Hold::blocks(span, Read, &read).unwrap(),
        ])
        .unwrap();
        let wakes = Arc::new(Wakes::default());
        for (bytes, access, conflict) in [
            (0..64, Write, false),
            (128..192, Write, false),
            (320..384, Read, false),
            (448..512, Write, false),
            (576..1024, Write, false),
            (0..65, Read, true),
            (200..201, Read, true),
            (256..321, Write, true),
            (384..448, Write, true),
            (512..513, Read, true),
        ] {
            let view = buffer.slice(bytes.clone()).unwrap();
            let refused = if conflict { Err(Error::Busy) } else { Ok(()) };
            assert_eq!(
                Lease::new(1).extend([(view, access)]),
                refused,
                "at once: {bytes:?} {access:?}"
            );
            assert_eq!(
                poll(&mut view.ready(access), &wakes).is_pending(),
                conflict,
                "{bytes:?} {access:?}"
            );
            let mut queued = Lease::new(1);
            queued
                .enqueue(&Admission::begin(), [Request::from((view, access))])
                .unwrap();
            assert_eq!(
                poll(&mut queued.ready(), &wakes).is_pending(),
                conflict,
                "queued: {bytes:?}"
            );
        }

        // Holds of blocks compare block by block, within one lease and across leases.
        let other = allocation(512);
        let span = other.slice(..).unwrap();
        let [first, second] = [1..2, 2..3].map(|run| Blocks::new(64, 8, [run]).unwrap());
        let same = [
            Hold::blocks(span, Write, &first).unwrap(),
            Hold::blocks(span, Read, &first).unwrap(),
        ];
        assert_eq!(Lease::acquire(same).err(), Some(Error::Busy));
        let _first = Lease::acquire([Hold::blocks(span, Write, &first).unwrap()]).unwrap();
        assert!(Lease::acquire([Hold::blocks(span, Write, &second).unwrap()]).is_ok());
        assert_eq!(
            Lease::acquire([Hold::blocks(span, Read, &first).unwrap()]).err(),
            Some(Error::Busy)
        );
        assert!(matches!(
            Hold::blocks(span, Read, &Blocks::new(64, 4, []).unwrap()),
            Err(Error::Invalid(_))
        ));
    }

    /// Two holds of blocks race exactly where a member of each covers a common byte, whatever the
    /// offset between their views and whether their blocks have one size on one grid.
    #[test]
    fn masked_holds_race_where_members_share_a_byte() {
        let len = 8 * 640;
        let buffer = allocation(len);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state % u64::try_from(bound).unwrap()).unwrap()
        };
        let trials = 2000;
        let races = (0..trials)
            .filter(|trial| {
                // Some pairs differ in block size, or shift one view by part of a block.
                let [first, second] = [0, 1].map(|side| {
                    let size = if side == 1 && trial % 8 == 5 { 16 } else { 8 };
                    let skew = if side == 1 && trial % 4 == 3 { 1 + next(7) } else { 0 };
                    let count = 1 + next(200);
                    let start = next((len - count * size - 8) / 8) * 8 + skew;
                    let density = 1 + next(120);
                    let members = (0..count).filter(|_| next(400) < density).collect::<Vec<_>>();
                    let blocks = Blocks::new(size, count, members.iter().map(|&block| block..block + 1)).unwrap();
                    let bytes = members
                        .iter()
                        .map(|block| start + block * size..start + (block + 1) * size);
                    (start, blocks, bytes.collect::<Vec<_>>())
                });
                let race = (first.2.iter())
                    .any(|left| (second.2.iter()).any(|right| left.start < right.end && right.start < left.end));
                let [left, right] = [&first, &second]
                    .map(|(start, blocks, _)| buffer.slice(*start..*start + blocks.count * blocks.size).unwrap());
                let holds = [
                    Hold::blocks(left, Write, &first.1).unwrap(),
                    Hold::blocks(right, Read, &second.1).unwrap(),
                ];
                assert_eq!(Lease::acquire(holds).is_err(), race, "one lease: {first:?} {second:?}");
                let held = Lease::acquire([holds[0]]).unwrap();
                assert_eq!(
                    Lease::acquire([holds[1]]).is_err(),
                    race,
                    "two leases: {first:?} {second:?}"
                );
                let mut queued = Lease::new(1);
                queued.enqueue(&Admission::begin(), [Request::from(holds[1])]).unwrap();
                let wakes = Arc::new(Wakes::default());
                assert_eq!(poll(&mut queued.ready(), &wakes).is_pending(), race, "queued");
                drop((queued, held));
                race
            })
            .count();
        assert!(
            (trials / 10..trials * 9 / 10).contains(&races),
            "{races} races in {trials} trials"
        );
    }

    /// Holds of blocks held in part race, refuse other work and subtract exactly where the bytes they hold meet,
    /// against a byte-level reference on random runs, parts, periods, block sizes and offsets.
    #[test]
    fn parted_holds_race_where_held_bytes_meet() {
        let invalid = |blocks: Result<Blocks>| matches!(blocks, Err(Error::Invalid(_)));
        assert!(invalid(Blocks::parted(64, 8, 0, [], [])));
        assert!(invalid(Blocks::parted(64, 8, 4, [], [(4, 1)])));
        assert!(invalid(Blocks::parted(48, 4, 4, [], [(0, 1)])));
        // Blocks of one period and blocks named one by one hold the same when neither holds more.
        let same = |own: Blocks, other: Blocks| {
            own.difference(&other).unwrap().is_empty() && other.difference(&own).unwrap().is_empty()
        };
        // The cut of the last period leaves out what it names past `count`.
        assert!(same(
            Blocks::parted(48, 10, 4, [1..2, 3..4], [(0, 0)]).unwrap(),
            Blocks::new(48, 10, [1..2, 3..4, 5..6, 7..8, 9..10]).unwrap()
        ));
        assert!(same(
            Blocks::parted(64, 2, 4, [], [(3, 1)]).unwrap(),
            Blocks::new(64, 2, []).unwrap()
        ));
        assert!(!same(
            Blocks::parted(64, 8, 4, [], [(3, 1)]).unwrap(),
            Blocks::new(64, 8, []).unwrap()
        ));
        assert_eq!(
            Blocks::parted(64, 2, 4, std::iter::once(3..4), [(0, 1)]).unwrap(),
            Blocks::parted(64, 2, 4, [], [(0, 1)]).unwrap()
        );
        // Whole parts fold into runs, and parts of a run are its own.
        assert_eq!(
            Blocks::parted(64, 8, 4, std::iter::once(1..2), [(2, u32::MAX), (3, 3), (1, 4)]).unwrap(),
            Blocks::parted(64, 8, 4, std::iter::once(1..3), [(3, 1), (3, 2)]).unwrap()
        );
        let part = |period, parts| Blocks::parted(64, 8, period, [], parts).unwrap();
        assert!(invalid(part(4, [(0, 1)]).difference(&part(2, [(0, 2)]))));
        assert!(invalid(
            part(4, [(0, 1)]).difference(&Blocks::new(64, 8, std::iter::once(4..5)).unwrap())
        ));
        let len = 8192;
        let buffer = allocation(len);
        let mut draw = Draw(0x51_7cc1_b727_220a);
        // A side: its view's start, its blocks and period, and the buffer bytes they hold.
        let side = |draw: &mut Draw, size: usize, skew: usize, shape: Option<(usize, usize)>| {
            let (period, count) = shape.unwrap_or_else(|| {
                let period = 1 + draw.below(8);
                (period, period * (1 + draw.below(4)) + draw.below(period))
            });
            let start = 8 * draw.below((len - count * size) / 8) + skew;
            let runs = (0..draw.below(3))
                .map(|_| {
                    let from = draw.below(period);
                    from..from + 1 + draw.below(period - from)
                })
                .collect::<Vec<_>>();
            let parts = (0..draw.below(6))
                .map(|_| {
                    let mask = match draw.below(6) {
                        0 => u32::MAX,
                        1 => 0,
                        _ => (0..1 + draw.below(4)).fold(0, |mask, _| mask | (1 << draw.below(32))),
                    };
                    (draw.below(period), mask)
                })
                .collect::<Vec<_>>();
            let blocks = Blocks::parted(size, count, period, runs.clone(), parts.clone()).unwrap();
            let mut held = vec![false; len];
            for block in 0..count {
                let place = block % period;
                let whole = runs.iter().any(|run| run.contains(&place));
                let mask = (parts.iter())
                    .filter(|&&(named, _)| named == place)
                    .fold(0, |mask, &(_, bits)| mask | bits);
                for byte in 0..size {
                    held[start + block * size + byte] = whole || mask >> (byte / (size / 32)) & 1 != 0;
                }
            }
            (start, blocks, period, held)
        };
        let wakes = Arc::new(Wakes::default());
        let trials = 2000;
        let races = (0..trials)
            .filter(|trial| {
                // Some pairs differ in block size, or shift one view by part of a block.
                let first = side(&mut draw, 64, 0, None);
                let size = if trial % 8 == 5 { 128 } else { 64 };
                let second = side(&mut draw, size, usize::from(trial % 4 == 3) * 3, None);
                let race = (first.3.iter().zip(&second.3)).any(|(&left, &right)| left && right);
                let [left, right] = [&first, &second]
                    .map(|(start, blocks, ..)| buffer.slice(*start..*start + blocks.count * blocks.size).unwrap());
                let holds = [
                    Hold::blocks(left, Write, &first.1).unwrap(),
                    Hold::blocks(right, Read, &second.1).unwrap(),
                ];
                assert_eq!(
                    Lease::acquire(holds).is_err(),
                    race,
                    "one lease: {:?} {:?}",
                    first.1,
                    second.1
                );
                let held = Lease::acquire([holds[0]]).unwrap();
                assert_eq!(Lease::acquire([holds[1]]).is_err(), race, "two leases");
                let mut queued = Lease::new(1);
                queued.enqueue(&Admission::begin(), [Request::from(holds[1])]).unwrap();
                assert_eq!(poll(&mut queued.ready(), &wakes).is_pending(), race, "queued");
                // A transfer meets the hold exactly where it covers a byte the hold holds.
                let from = draw.below(len - 1);
                let bytes = from..from + 1 + draw.below((len - from).min(200));
                let reached = first.3[bytes.clone()].iter().any(|&held| held);
                let view = buffer.slice(bytes.clone()).unwrap();
                assert_eq!(
                    Lease::new(1).extend([(view, Read)]).is_err(),
                    reached,
                    "transfer {bytes:?}"
                );
                let mut transfer = Lease::new(1);
                transfer
                    .enqueue(&Admission::begin(), [Request::from((view, Read))])
                    .unwrap();
                assert_eq!(
                    poll(&mut transfer.ready(), &wakes).is_pending(),
                    reached,
                    "queued transfer"
                );
                drop((transfer, queued, held));
                // Of one geometry and period, a difference keeps exactly the bytes the other side does not hold.
                let (count, period) = (first.1.count, first.2);
                let other = side(&mut draw, 64, 0, Some((period, count)));
                let own = |side: &(usize, Blocks, usize, Vec<bool>)| side.3[side.0..side.0 + count * 64].to_vec();
                let kept = (own(&first).iter().zip(own(&other)))
                    .map(|(&left, right)| left && !right)
                    .collect::<Vec<_>>();
                let places = kept.chunks(64).take(period).enumerate();
                let runs = places.clone().filter(|(_, bytes)| bytes.iter().all(|&kept| kept));
                let masks = places.map(|(place, bytes)| {
                    (
                        place,
                        (0..32).filter(|&j| bytes[2 * j]).fold(0, |mask, j| mask | 1 << j),
                    )
                });
                let expected = Blocks::parted(64, count, period, runs.map(|(place, _)| place..place + 1), masks);
                assert_eq!(first.1.difference(&other.1).unwrap(), expected.unwrap(), "difference");
                let overlap = kept != own(&first);
                assert_eq!(first.1.overlaps(&other.1).unwrap(), overlap, "overlaps");
                let view = buffer.slice(first.0..first.0 + count * 64).unwrap();
                let one = [
                    Hold::blocks(view, Write, &first.1).unwrap(),
                    Hold::blocks(view, Read, &other.1).unwrap(),
                ];
                assert_eq!(Lease::acquire(one).is_err(), overlap, "one view");
                // Over views shifted by some blocks, the shift turns one period over the other.
                let turn = draw.below(count);
                let met = (own(&first).iter().skip(turn * 64).zip(own(&other))).any(|(&left, right)| left && right);
                let views = [0, turn].map(|block| buffer.slice(block * 64..(block + count) * 64).unwrap());
                let turned = [
                    Hold::blocks(views[0], Write, &first.1).unwrap(),
                    Hold::blocks(views[1], Read, &other.1).unwrap(),
                ];
                assert_eq!(Lease::acquire(turned).is_err(), met, "turned by {turn}");
                race
            })
            .count();
        assert!(
            (trials / 10..trials * 9 / 10).contains(&races),
            "{races} races in {trials} trials"
        );
    }

    /// A refused batch holds none of its regions and keeps those acquired before it.
    #[test]
    fn rolls_back_rejected_batches() {
        let buffers = [allocation(256), allocation(256)];
        let [first, second] = buffers.each_ref().map(|buffer| buffer.slice(..).unwrap());
        let mut held = Lease::new(1);
        held.extend([(second, Write)]).unwrap();
        let mut next = Lease::new(2);
        next.extend([(first, Write)]).unwrap();
        assert_eq!(next.extend([(second, Read)]), Err(Error::Busy));
        next.extend(std::iter::empty::<Request>()).unwrap();
        let mut probe = Lease::new(1);
        assert_eq!(probe.extend([(first, Read)]), Err(Error::Busy));
        next.clear();
        held.clear();
        assert_eq!(probe.extend([(first, Read), (second, Read)]), Err(Error::Capacity),);
        next.extend([(first, Write)]).unwrap();
        next.extend([(second, Write)]).unwrap();
        next.clear();
        assert_eq!(next.extend([(first, Read), (first, Write)]), Err(Error::Busy),);
        probe.extend([(first, Write)]).unwrap();
    }

    /// Once work fails, the memory it held refuses every access and wait with `Poisoned`, and its
    /// device refuses later launches and transfers; other allocations stay usable.
    #[tokio::test]
    async fn poisons_memory_held_by_failed_work() {
        let buffer = allocation(256);
        let other = allocation(256);
        let mut held = Lease::new(1);
        held.extend([(buffer.slice(..128).unwrap(), Write)]).unwrap();
        held.poison();
        held.clear();
        let mut next = Lease::new(1);
        assert_eq!(next.extend([(view(&buffer, 128..256, 2), Read)]), Err(Error::Poisoned));
        next.extend([(other.slice(..).unwrap(), Write)]).unwrap();

        // Poisoning wakes the waits on its allocation, which then fail, as later ones do at once.
        {
            let buffer = allocation(256);
            let wakes = Arc::new(Wakes::default());
            let mut held = Lease::new(1);
            held.extend([(buffer.slice(..).unwrap(), Write)]).unwrap();
            let mut read = buffer.ready(Read);
            assert!(poll(&mut read, &wakes).is_pending());
            held.poison();
            assert_eq!(woken(&wakes), 1);
            assert_eq!(poll(&mut read, &wakes), Poll::Ready(Err(Error::Poisoned)));
            held.clear();
            assert_eq!(poll(&mut buffer.ready(Read), &wakes), Poll::Ready(Err(Error::Poisoned)));
        }

        // A hardware failure poisons an ordered launch's device and host operands, and the device
        // refuses later launches with that failure.
        {
            use crate::Argument;
            use crate::device::Contention;
            let (device, _) = crate::test::running(&[0], 8);
            // SAFETY: the stub has no memory accesses on any cluster.
            let function = unsafe { crate::test::function(&device).ordered() };
            let buffer = device.alloc(Kind::Dram, 256).unwrap();
            let mut host = crate::test::mapped(&device, vec![0], 4096);
            drop(
                function
                    .launch([
                        Argument::Write(buffer.slice(..).unwrap()),
                        Argument::Host(host.slice_mut(..)),
                    ])
                    .unwrap(),
            );
            let error = Error::Device("lost completion".into());
            device.driver.poison.set(error.clone());
            device.launches.complete(Contention::Skip);
            assert_eq!(function.launch([]).err(), Some(error));
            assert_eq!(
                crate::Lease::acquire([(buffer.slice(..).unwrap(), Access::Read)]).err(),
                Some(Error::Poisoned)
            );
            assert_eq!(
                Lease::new(1)
                    .extend([Request::host(host.slice(..).pinned.unwrap(), host.len(), Access::Read)])
                    .err(),
                Some(Error::Poisoned)
            );
            device.driver.stop();
        }

        // A failed transfer answers its observer with the failure, and its queue refuses reuse.
        {
            use crate::driver::dma::fixture::{finish, push, tag};
            use crate::driver::dma::{DmaQueue, Transport, fake::Fake};
            use std::task::Context;
            let buffer = allocation(1);
            let host = crate::test::pinned();
            let queue = DmaQueue::new(Transport::Fake(Fake::default()), Arc::default(), Waker::noop().clone());
            let mut transfer = queue.acquire().await.unwrap();
            push(&mut transfer, &buffer, Some(&host));
            let tag = tag(&transfer);
            let mut observer = std::pin::pin!(transfer.submit());
            let mut context = Context::from_waker(Waker::noop());
            assert_eq!(observer.as_mut().poll(&mut context), Poll::Pending);
            assert!(
                finish(&queue, tag, Err(Error::Poisoned)).is_some(),
                "completion wakes the observer"
            );
            assert!(queue.acquire().await.is_err());
            assert!(finish(&queue, tag, Ok(())).is_none());
            assert!(queue.poison().get().is_some());
            assert_eq!(observer.as_mut().poll(&mut context), Poll::Ready(Err(Error::Poisoned)));
        }
    }
}
