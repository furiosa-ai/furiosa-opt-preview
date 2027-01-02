# Changelog

All notable changes to `furiosa-opt` are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/).

How entries are written:

- **Reader**: someone writing programs against `cargo-furiosa-opt` and `furiosa-opt-std`, including
  what std re-exports. Other crates are internal; their changes appear as the std behavior they
  change.
- **Grouping**: by kind (Changed, Added, Removed, Fixed).
- **Entry**: one observable change, named as the user writes it.
- **Breaking**: what changed, `Why:` what it gives or prevents, `Migrate:` the code to write now.
- **Addition**: what it does and when to use it, not how it works.
- **Timeless**: no PR numbers, people, dates or review history.

## [Unreleased]

### Added

- `Device::tu::<T>()` is the Tensor Unit `T`, for a pass generic over `const T: Tu`. The function
  bounds `Device: AsMut<TuContext<T>>`. `Tu` is `Copy`.
- `M::CONST` is a mapping as a value that a `const` block can ask: a `ConstMapping` of `Factor`s that
  splits (`try_split_tail`, `try_prefix`), compares (`eq`, `contains_map`, `disjoint`, `shares_axis`)
  and lists its `factors`. Use it to choose a layout or refuse one at compile time, where
  `M::to_value` answers at run time. `Factor::Padding` counts the `live` parts of its `extent`, so
  `m![A # 8]` with an `A` of 3 is 3 parts of 8, and `Factor::end` places it. Cells that are no product
  of digits, such as `m![[A, B] = 6]` with a `B` of 4, are `Factor::Opaque`, which equals and contains
  nothing. `Ident::as_str` is `const`.
- `m!` and `i!` take an axis type with generic arguments wherever they take an axis:
  `m![Chunks<Windows<A, 8>>, B / Packet<D>]`, `i![Chunks<A>: at]`. Write it in place of
  `{ Symbol<Chunks<A>> }`.
- `Tiled<Index, Element, LEN, HOLE_FILL>` is the mapping of a tile, for a function that names the type
  of a view that `tile` returns. Its `CONST` proves a `relabel` of the tile.
- `relabel` on DM and HBM tensors, their views and VRF tensors is the safe `reshape`: it compiles
  where the two mappings prove that every element keeps its place and value. A transpose, a read of
  padding, or a mapping that cuts its digits, such as `m![[A, B] = 6]` with a `B` of 4, still needs
  `reshape` and a reason.
- The Vector Engine's stages have methods named for what they compute, on a stream
  (`x.narrow().mul(&gain).exp().widen()`) and on a pair (`x.mul(a, b).zip_add()`). They are the
  `vector_*` stages, and both spellings mix in one pass.
- `reduce`, `reduce_slices` and `reduce_span` take a `ReduceOp` and reduce `i32` and `f32` alike, for
  a pass generic over `D: VeScalar`. A sum of `i32` saturates.
- `ReduceSlices::reduce_slices::<OutTime>(ReduceOp::Sum)` takes its operator as an argument, which the
  kernel compiler must know at compile time, and its slices from where the result goes. Leave out
  `OutTime` too where the context fixes it, such as a return type.
- `CommitScalar` lets a pass end in a scalar that its caller chooses, of those that the lanes hold or
  the Cast Engine rounds them to, except `i4`: `trim_as`, `pack_as` and `turn_as` cast where the
  scalar is narrower than the lanes, and `DmTensor::round_to` rounds a tensor. `D::Word` counts its
  values in eight bytes. `commit_to` ends the pass where the caller says: `()` for a new tensor, a
  view, or a view and the `Leading` rows of it to write.
- `MaterializableScalar::ZERO` is the zero of a tensor's scalar as a constant, for a `memset` in a
  function generic over it.
- `Memory::alignment()` is the bytes per chip each allocation takes a whole multiple of. Round a
  buffer's size up to it to count what the buffer takes from `usage().available`.
- A remainder counts as a factor: with `type Local = m![A % (A / 2)]`, `m![A / ({ Local })]` names
  the quotient that completes `A`, where dividing by a remainder failed to compile.
- `runtime::IntoOutput<Target>` lets work defined outside `furiosa-opt-std` support
  `Prepared::output(target)`. `Prepared::output` takes its target by value, so a `&mut` variable
  used again afterwards is passed as `&mut *target`. This replaces `Prepared::into_work`.
- `HbmBuffer::copy`, `HbmBufferSlice::copy` and `device.pdma.copy(pairs)` copy device memory to
  device memory on the same chips without passing through the host. The first two return a fresh
  buffer, or write an existing one with `.output(to)`; the last runs a batch of slice pairs in one
  copy. Overlapping pairs are refused with `Busy`. On a kernel driver that reserves no PDMA channels
  (`NPU_PDMA_CAPS_RESERVE`), the bytes pass through a bounded host buffer instead.

### Changed

- `tile` on HBM and DM views takes the index and the length, `tile::<Index, LEN>(start)`, and returns
  a view of `Tiled<Index, Element, LEN, _>`. Why: the third argument could only repeat what the
  source mapping and the other two decide. Migrate: drop it, and where a signature names the view's
  mapping, add `.relabel::<Chip, Element2>()` on HBM or
  `.relabel::<Chip, Cluster, Slice, Element2>()` on DM.
- `HostBuffer::zero(len)` and `HostBuffer::copy(bytes)` (replacing `From<&T>`) return
  `Result<HostBuffer, Error>` and fail with `Error::Device` when page-locked allocation fails
  instead of silently falling back to pageable memory; `ToHost` on the NPU backend propagates the
  same error, and `HostBuffer::pin` and `HostBuffer::try_clone` are public. Why: silent pageable
  fallback degrades PCIe DMA throughput and forces synchronous transfers without surfacing fd-limit
  or dma-heap permission errors. Migrate: handle the `Result` with `?`, or opt into pageable memory
  explicitly at the application boundary via `HostBuffer::from_vec`.
- On the host, the padding of `m![1 # N]` holds no copy of the live cells, as on a device: a tensor
  placed on `Chip = m![1 # 2]` reaches chip 0 only. Why: a program that read a padded chip passed
  its host tests and read garbage on the NPU. Migrate: write `m![N]` where every chip, cluster or
  slice reads its own copy.
- `AxisName` and `M` no longer require `Debug` and `Clone`, so a hand-written axis name implements
  neither. Mappings and tensors are `Debug` (and `Clone` where they were) over any mapping; generic
  code that prints or clones a value of an `M` or `AxisName` parameter itself names that bound.
- A build reads a kernel that any earlier build compiled from the same request, also after a
  build of other sources: `<FURIOSA_OPT_OUT_DIR>/shared` keeps each compiled request under a name
  made from its content. Builds of different source trees that share a kernel directory, such
  as a cache that several branches restore and save, no longer compile each other's kernels
  again. The directory grows until it is deleted, as `cargo clean` does for the default one. A
  stored kernel that a build reads is marked as modified, at most once a day, so a store that
  drops files by age keeps the kernels still in use.
- Large kernels compile faster with unchanged emitted images: padded destination masks are read
  directly from tensor mappings, core routines share their statements across operator copies,
  unused-element pruning visits each loop level once, the scheduler moves operators instead of
  copying them, structure inspection runs in parallel with EDF generation using a sweep-line
  overlap pass, and PE C compilation emits constant byte tables as sized string literals with
  GCC's `strlen` pass disabled.
- The crates of a package share its compiled kernels: a kernel that the package's library, unit
  tests, integration tests and binaries launch with the same arguments compiles once, and each
  crate then reads it. A change to a kernel used by many test binaries recompiled it once per
  binary. A kernel whose arguments name a crate's own types still compiles in that crate.
- Kernel compilation runs within cargo's job limit: the workers of every crate that cargo builds at
  once together take at most `-j` jobs, as rustc's own code generation does. Each crate ran as many
  workers as the machine has CPUs, so a build that changed most kernels could run out of memory.
- A function whose deepest chain of task calls needs more stack than the firmware's task stack fails
  to compile, naming the chain, instead of overwriting the firmware's memory when it runs: the
  driver bounds the chain, a call through a pointer counted at its reserve, where it bounded each
  frame alone. The task library no longer formats floats, which no task does.
- A function runs as one chunk while its task code takes up to 2,621,440 B a cluster, up from
  2,162,688 B: the firmware keeps its task stack, TUC profile queue and translation tables below the
  task library's shared fields, and task code takes the scratchpad from them to its end. A function
  between the two sizes no longer splits into chunks that the firmware copies around each launch.
  The task stack is 128 KiB, of which the deepest task measured takes 30 KB.
- Kernels with thousands of DMAs compile faster: the completion-id analysis, which reruns once per
  coloring round, no longer redoes work an earlier test decides, lowers no code on its visits and
  keeps the DMA-holding entries indexed. The emitted images are unchanged.
- Inserting an impl above the impls a kernel reaches, or adding a written impl to a module whose
  other impls macros make, no longer recompiles the kernel to the same image: its cache key names
  each input by what it is, not by its position among the module's impls. Editing an impl body still
  recompiles exactly the kernels that reach it.
- On the fixed schedule a kernel's compile-time constant loads (staged snoop bitmaps, fetch bases,
  decode tables) issue before its other transfers, so the reader of one no longer waits for every
  transfer queued ahead of it.
- A transfer that a loop of runtime count issues every trip into the tile at the loop's counter,
  reading memory no trip writes, no longer waits for its previous trip: its trips take up to four
  windows of completion ids, a trip waits only for its own window, and a reader after the loop
  waits for all of them.
- On the fixed schedule the cluster sync that publishes a gather's or scatter's output waits for the
  first operator that uses that output, as a tensor DMA's already did. It sat right behind the
  transfer, so every later command of the cluster waited for the transfer and for each transfer
  queued before it.
- A PE core that waits for a PCIe copy first hands the TUC the commands queued before the wait, up
  to the first sync not yet met. An acquire still pending when the wait began held the TUC until
  the copy landed, though its partner had released long before.
- The DRAM a transfer reads stays allocated until the first command that waits for the transfer.
  A later tensor could take that storage at the transfer's estimated end, and its writer then
  waited for the whole transfer in the middle of the command stream. Kernels may use more DRAM.
- A gather or scatter whose offsets the engine copies into each PE's index area copies them to lists
  that no transfer in flight still reads, where the area has such lists, and waits for an earlier
  such transfer only where it takes that transfer's lists: it waited for every earlier one still in
  flight. A windowed slice gather that a pass issues after its other gathers and scatters no longer
  first waits on each of their completion ids.
- On the fixed schedule a command waits for a Main or Sub command only where it reads or reuses
  what that command holds. A command whose estimated end had passed was waited ahead of the next
  instruction's own waits, so a DMA wait, the core's read of a landed value and the cluster
  releases after them waited as long as the command ran past its estimate.
- A gather or scatter whose byte offsets fill more index lists a PE than one descriptor names
  (2,048 offsets) copies every segment's list before its payloads run, and the commands after it
  issue once those copies land. Each segment's copy waited for the previous segment's payload, so
  the commands after the transfer issued only when all its segments but the last had completed. A
  PE's index area holds 96 lists of 64 offsets, and a cluster 40 DMA descriptor slots (64 before).
- A gather or scatter copies each PE's index list in the order its index tensor stores the list: a
  gather read the list in the order of the slices it fills, and a scatter whose tensor stores a
  dimension's positions apart read it against that order. A list stored row by row, such as a
  windowed slice gather's rows of a paging table, now copies in runs instead of one offset at a
  time: at 64 to 256 offsets a PE the gather lands 3.2-5.8 us sooner and lets the next command
  issue 2.4-5.3 us sooner. Every gather and scatter moves the same bytes to the same places.
- A gather or scatter whose index list a PE issues as several requests, such as a windowed slice
  gather under `prefix`, lands every request's offsets first, each in lists of its own, then issues
  the requests' payloads back to back: each payload waits for its own offsets, no longer for the
  payload before it, and no request's offsets overwrite a list an earlier request still reads.
- A run of DMA waits that a kernel queues back to back costs the core one call for up to eight
  completion ids, and none for an id with no transfer in flight, where it made one call an id.
- A wait for a DMA's result ends with that DMA, or at once where it landed already or never ran:
  after a runtime branch or a 0/1-trip loop, a path that skipped the DMA, or already waited for it,
  no longer waits for whichever transfer has taken its completion ids since. A branch whose arm
  issues a DMA on the id of an older one no longer makes the other arm wait for the older one
  where it ends, and a read of the older one's result after the branch waits for it only on the
  path that still has it in flight. A DMA waited for on an id that another DMA may hold then costs
  the core a few instructions where it issues and one check a run of waits for it.
- A store to HBM from one cluster's DM, such as a gather's index list the kernel stores before the
  gather, that only that cluster's DMAs read back is no longer published to the other cluster: its
  reader waits for the store on its own cluster, and neither cluster stops at a cluster sync for it.
  A store that the other cluster reads, or whose bytes a core reads where they lie (a gather's
  `prefix` counts or checked slice offsets), stays published.
- A gather by byte offsets and a `prefix` count that the kernel stored, such as a step's block
  table, reads them where they lie once their store is published, as it reads a launch input's:
  the core syncs on the table once, before its first reader, instead of before every gather, and a
  gather no longer copies its counts into SPM. The core then sizes and checks a gather while the
  one before it lands, so back-to-back gathers by such a table run as fast as by an input table.
- A transfer of more than eight DMA requests queues them in blocks of at most half the TUC's
  registers. A block of sixteen requests took all of them, so the core filled it only after the
  TUC had run every command before it, the wait right before the transfer included, and the
  transfer's first requests waited for the core: such a transfer now takes as long as the DMA
  engine does, up to a quarter less.
- A data-memory tile at a constant start, such as `view().tile::<A, 1>(1)`, is addressed at a
  static offset of its tensor: the core no longer computes its index and the address of each
  command that reads it, which a loop reading the tile paid on every trip. A tile the kernel writes
  keeps its index.
- A DMA that writes another cluster's DM through a view (`cluster_tile`, `slice_tile`) is published
  where its data is first read, so the DMAs and loops issued between the write and that read no
  longer wait for it. The view's write-back counted as a read and held the publication, and the
  copying cluster's wait for the DMA, right behind the write.
- A second gather or scatter by the same SPM positions (`by_positions`), such as an expert's codes
  after its scales, issues right after the first one instead of after the first one's transfer
  lands. The core copies the positions into each payload descriptor as it issues the transfer, so
  nothing later waits for that transfer to read them, and the commands queued meanwhile run.
- A `DmTensor` value a loop carries from trip to trip, which the body reads and then replaces with
  a tensor of its own, lends its data memory to the loops nested in the body between its last read
  and its replacement, so their tensors fit where they were refused. A value written in place
  keeps its memory for the whole trip, as before.
- A kernel's core code issues a transfer of many DMA requests from a table of them, about 13 to 16
  bytes a descriptor instead of about 50 bytes of code a descriptor, so kernels with large
  transfers fit the core's code region beside other kernels where they did not; the requests,
  their order, waits and completion ids are unchanged.
- A kernel's core code compiles without the C compiler's loop vectorizer. The bounds scan of a
  slice gather's indices runs a few indices a call, where its vector loop cost more than the
  scalar trips it replaced, so a decode step over many rows runs faster.
- Kernels whose loops issue many DMAs into DRAM compile in less time. The check that a kernel's
  memory accesses are synchronized runs several times faster and beside code generation instead
  of before it; it accepts and refuses the same kernels, with the same messages.
- `fetch_table_lookup` stages and banks each table once a kernel, with one DMA and one StoTab, and
  every lookup of that table reads the banked copy, whatever loops, branch arms or scopes the
  lookups sit in. Each lookup staged the table again before, on every trip of a loop.
- `to_dm` of an `HbmTensor` whose mapping holds copies (`Broadcast` terms) into a `DmTensor` that
  broadcasts it reads a different copy for each slice, as far as the copies reach. Every slice read
  the same copy before, and many reads of one small part of HBM are slow. A tensor that holds one
  copy lands as before.
- A tile of a DM tensor's clusters or slices that starts past the first (`cluster_tile`,
  `slice_tile`) and that only DMAs read or write is addressed where its cells lie. It was copied to
  a scratch at the first cluster or slice and back, each copy between cluster syncs.
- `#[device(chip = ..., pe = ...)]` accepts usize constant expressions evaluated for each
  launched specialization through the required `DeviceFn<Args>::TOPOLOGY` constant.
  The inherent `topology()` method exists only when neither expression names a generic
  parameter. Unknown or repeated keys and counts that do not fit u8 are rejected.
- An `#[unroll]` loop over an empty constant range expands to nothing, as the same loop without
  `#[unroll]` does; it was rejected before.
- Large kernels compile in less time, and the compiled images are byte-identical.
- A kernel's PCIe DMA copy that waits for a free DMA channel starts as soon as one frees, while
  the kernel keeps running; it started only when the kernel next waited for a copy, usually at its
  first reader.
- Kernels whose DMA completion ids take many rounds to settle in a late loop compile in less time:
  each round analyzes the kernel again only from the first block whose DMAs took other ids. The
  compiled images are byte-identical.
- A DMA after a runtime branch that reuses a completion id of an older DMA no longer waits for a
  DMA that one arm issued on another of the older DMA's ids, and the path that skips the arm no
  longer waits for the older DMA where the arm ends: the reusing DMA waits only on the older DMA's
  ids that no arm's DMA may hold. A loop whose last trip lands a transfer on such an id no longer
  holds its other trips behind the transfers they just issued. Every DMA keeps its completion ids.
- A multi-chip or multi-cluster kernel waits less around a transfer. A transfer's publication
  (data sync, returning syncs, cluster sync) moves from right after the transfer toward the first
  use of its result, also when a loop carries the result to the next trip; a remote write's
  destination is released right after its owner last touches it; and an indirect DMA releases its
  slice entry once it is issued. Independent work issues while the transfer runs.
- A gather with a runtime prefix issues one descriptor per run of index positions on a PE, and
  one per PE once the prefix reaches its later runs; it split every digit above the innermost
  into single positions.
- Equal constants that several scopes stage share one SRAM slot after hoisting.
- A loop's next trip issues beside the previous trip's last command on the main or sub context: a
  `DmTensor` that command uses no longer shares data memory or a virtual page with one the next
  trip uses before its first command on that context, where data memory holds both apart. The
  commands of a loop nested in the body count where its trips issue them.
- A loop of one trip frees a `DmTensor` it reads from before it, which nothing after the loop
  reads, after the trip's last read of it: the rest of the trip, a loop nested in it included,
  can take its data memory. It stayed held for the whole trip unless the trip did not fit
  otherwise, so a nested loop that needed it could not compile.
- A DMA into a fresh `DmTensor` that a kernel issues while commands before it still run, behind
  other DMAs or right after a loop, takes data memory those commands no longer use, where some is
  free. It could take theirs: it then waited for them where it was issued, and every command after
  it waited too.
- A gather in a loop whose runtime prefix reads its lengths from a tensor the loop captures stages
  the length table into SPM once, in the outermost enclosing scope whose SPM still holds it,
  instead of on every trip; the transfer issues as soon as the table's source exists.
- A loop whose gathers read their runtime prefixes from a tile of a length table a trip stages its
  first trip's tile as soon as the table and the tile's start exist, ahead of the transfers issued
  before the loop: the loop's first gather no longer waits for a gather before the loop to land.
  With a runtime trip count the tile is staged even when the loop runs no trip.
- The two arms of a runtime branch, written as loops whose trip counts are never both nonzero
  (`for _ in 0..s` and `for _ in 0..1 - s`), share data memory: a loop body may use the pages of
  a `DmTensor` that only the other arm writes or reads, or that is first written after the loop.
  A kernel whose arms together need more data memory than a slice holds compiles; it stopped with
  `Insufficient resources` for `Sram`.
- `Device::new` takes a `Topology`, which opens the first free placement of that shape, or a
  `Placement`, which opens exactly there; `device.placement()` tells where it opened.
- `cargo furiosa-opt` writes a new compiler image format. Recompile programs with this SDK.
- Linking a binary no longer compiles code for its kernels: the binary carries each kernel's
  image as data, and `furiosa-opt-rt`'s `registry` loads it.
- Switching kernels avoids the code copy at launch when the next launch is already submitted
  and its first chunk can be prefetched while the current launch runs.
- A function's profile is fixed when it first loads on a device: set `FURIOSA_OPT_PROFILE` and
  install the `span::npu` subscriber before its first launch.
- A launch may run until one second before the kernel driver's IPC deadline (`pe_ipc_timeout_ms`,
  60 s by default) instead of 5 s; past it, it fails with `Status::TimedOut`. Raise the driver's
  deadline to allow longer launches.
- A submitted launch runs to completion even when its Future is dropped or forgotten, and its
  memory stays in use until the device finishes. Why: the runtime, not the Future, owns the work.
  Compiled launches reuse chip-local memory in submission order; multi-chip peer memory and
  generic tasks stay exclusive. A host transfer waits for the launches and transfers submitted
  before it on its bytes.
  Exhausted launch identities fail with `Error::Device(DeviceError::Capacity)` rather than wrapping.
- A hand-written `DeviceSend` implements `arguments(&self, access)` instead of `bind`, yielding
  `(HbmBufferSlice, Access)` pairs in declaration order. `#[derive(DeviceSend)]` needs no change.
- `Device::memory()` returns `Memory` on both backends: `capacity()` is the DRAM bytes per chip it
  can allocate and `usage()` a snapshot of what is free. Migrate: use `memory().usage().available`.
  CPU memory is placed by the NPU runtime's allocator, so addresses, alignment, fragmentation
  (`usage().largest`), `OutOfMemory` and the chip-local / shared split match a device's. It starts
  from fixed upper bounds of the ranges a device of the topology learns when it boots.
- CPU HBM tensors and views share their buffer's bytes instead of copying them. Launch writes
  reach every alias; conflicts and foreign buffers fail as they do on the NPU.
- `HbmTensor::new()` is for device functions. Allocate host-side tensors with `HbmTensor::alloc(&device)`.
- `HbmBuffer::alloc` and `HbmTensor::alloc` place chip-local DRAM, all of each chip, and `memory()`
  counts all of it. Why: a chip sees its peers' DRAM through (16 - chips) / chips windows of 4 GiB,
  28 GiB of each chip at two chips, and every allocation used to sit in that window. A function
  writing a caller's buffer from another chip declares that argument peer-written, and binding
  chip-local memory there is refused. Migrate: allocate such a buffer with `HbmBuffer::alloc_shared`;
  a launch's own returns are already shared. Chip-local DRAM fills upward from the window's end, as
  shared DRAM fills the window, so buffers allocated back to back stay in ascending order.
- Replace `scalar.write(value, dma)` with `HbmScalar::from_host(value, dma).output(&mut scalar)`.
- The prelude exports runtime API items rather than every runtime and backend item.
  Import plumbing types explicitly from `furiosa_opt_std::runtime` or `furiosa_opt_std::backend`.
- `Kernel<F>` becomes `Kernel<F, Args>`: a kernel launches only with the arguments `Args` it was
  loaded for, and another instantiation's arguments are a compile error, not an `Error::Invalid`
  launch. Instantiations whose axes differ in type but not in size are separate kernels: load each.
- `chip_tile` on an HBM view returns `HbmTensorView<.., SomeChips>` (or the `Mut` form): device DMA
  takes it, and a launch refuses it at compile time, since a launch binds every chip of an argument.
- `to_hbm_view` and `hbm_chip_shuffle` with `&mut device.pdma` send the parts of the transfer that
  cross chips by PCIe DMA; the engine was ignored and every part went by tensor DMA.
- A PCIe DMA copy publishes at the first use of its result, as a tensor DMA does, so independent
  work issues while the copy runs; the in-order command processor waited out the copy right after
  issuing it.
- A cross-chip tensor DMA issues while a PCIe DMA copy of other data runs; it waited for the copy to
  finish.
- A PCIe DMA transfer that also copies within a chip, such as a gather that includes each chip's
  own part, copies that part by tensor DMA before the PCIe copy; written after it, the part waited
  for the whole copy.
- A kernel whose PCIe DMA copy is first read after a runtime guard or loop compiles; it stopped with
  an internal compiler error (`called Option::unwrap() on a None value`).
- `HbmTensor::size()` is a `const fn`, so a constant can hold the byte size of an HBM tensor type.
- A host transfer through the kernel driver moves its pieces between one chip and one host
  allocation, or pageable memory, as one request of up to 4 GiB, so a fragmented copy takes a
  request per chip and allocation instead of one per fragment.
- A host transfer's wait for earlier work no longer compares the transfer's fragments with each
  other: F fragments in an allocation where other work holds M regions cost O(F·M + F log F)
  instead of O(F² + F·M).
- `furiosa-opt-rt`'s `Function::launch_holding` takes `&[Hold]`, and `Lease::acquire` takes holds.
  Migrate: a `(BufferSlice, Access)` pair converts with `.into()` into a hold of every byte.
- A launch on bytes that a host transfer submitted before it moves waits for that transfer instead
  of failing with `DeviceError::Busy`, and a transfer submitted after the launch waits for it in
  turn. A launch still fails with `Busy` on bytes another launch or a lease holds, and when two of
  its own arguments conflict.
- A submitted host transfer borrows neither its DMA context nor the host bytes it copies from:
  `.submit()` hands pinned bytes to the runtime, which keeps them leased until the copy ends, and
  copies other bytes before it returns. Launches and other transfers may follow at once; a typed
  read relaid out into an existing host tensor keeps only that tensor borrowed until it ends.
  `furiosa-opt-rt`'s `Device::write` and `read` submit when called, not at their first poll, and
  return a `Transfer` that owns what the copy still needs.
- `furiosa-opt-rt`'s `HostBufferSlice::bytes` and `HostBufferSliceMut::into_bytes` return
  `Error::Poisoned` once failed device work left the memory unknown, instead of panicking. CPU
  access to `Pinned` through `Deref` still panics.
- `HbmTensor::to_host(..).output(host)` takes a `HostTensorViewMut`, which `&mut HostTensor`
  converts into. A read relaid out into a host tensor now writes the tensor's own memory instead of
  replacing it, so a pinned tensor stays pinned.
- A tensor DMA between two data-memory tensors whose slices are padded alike, such as a
  `chip_shuffle` or `cluster_swap` redistribution or a `to_dm_view` copy, moves only the live
  slices: the PE where the live slices end moves its live part, and a PE holding only padding
  issues nothing. It moved the whole padded extent, so 160 live slices of 256 cost as much as 256.
- A command over a group of tiles that a loop lands one a trip, such as `tile::<m![T / 4], 1>(g)`
  of a table landed by `tile::<m![T], 1>(t)`, waits only for the landings of its own tiles,
  when the landing's completion windows divide into the groups. It waited for every landing.

### Added

- `HbmTensorView::to_dm_prefix::<Row, ..>(dma, dst, count)`, `DmTensorView::to_hbm_prefix` and
  `DmTensorView::to_dm_prefix` move positions `[0, count)` of the axis `Row` into a view and leave
  the view's other positions as they were, `count` a value known only at run time (a launch count
  or an expression of it): a landing, store or copy of the live rows costs their bytes, not the
  tensor's. `Row` must not be the innermost run of contiguous cells, and the transfer must be
  between HBM and DM or within DM.
- `DmTensorView::reinterpret::<D2, Element2>()` reads a view's bytes as another scalar, each
  slice's laid out as `Element2`, without moving data: one landing of bytes can hold a weight's
  codes and its scales, each read as its own scalar. The two layouts must span the same bytes of a
  slice; the view must be its whole tensor's, and a tile of the result picks the cells to read.
- A task chunk may span up to the device's 2-MiB task code region (`TASK_CODE`), so an instruction
  whose code alone exceeds the 1-MiB chunk the compiler splits at, such as a loop with a long
  body, compiles into a chunk of its own instead of stopping the compile. Two consecutive chunks run
  from the two ends of the region; an older runtime refuses such an image at parse.
- `Slice::gather_window::<Axis, LEN, Window, Indexed, Payload>(start)` gathers one field of each
  block of a slice of HBM tensors, such as one of two E4M3 fields in a 4096-byte block; the
  gathered rows keep their byte offsets within the block.
- `GatherPlan::to_dm_view(&mut device.tdma, destination)` gathers into a region of an existing
  data-memory tensor and leaves the rest of it unchanged. After `sparse_prefix` it writes only the
  runtime prefix, so a gather under a runtime guard can land in a buffer declared outside the
  guard.
- `vector_cumsum(op, read, write)` carries each lane's running `op` in the operand register from
  one element of the stream to the next, for `i32` and `f32`. With a branch log that marks the
  first and last element of each span, it computes a prefix sum per span.
- `vector_scale(Branched::imm(guard, factor))` on a tagged vector scales only the elements whose
  tag matches `guard` and keeps the others.
- A `&DmTensor` that holds one scalar per slice is a vector-engine register operand: each slice
  reads its own value from SRAM, without a register-file transfer.
- `ContractPacketTensor::contract_time_prefix::<OutTime, Depth>(count)` reduces `Depth`, an axis of
  `Time` that `OutTime` drops, over its first `count` units, clamped to `1..=Depth::SIZE`, with
  `count` known at run time: the fetch and the accumulation stop after the live units, so a value
  product over a window of keys sums only the valid ones.
- `Device` implements `AsMut<DmaContext<{ Dma::Tensor }>>` and `AsMut<DmaContext<{ Dma::Pcie }>>`,
  so an operation generic over `const DMA: Dma` bounds `Device: AsMut<DmaContext<DMA>>` and
  transfers on `device.as_mut()`, in device code as on the host.
- `device.pdma.to_host(pairs)` copies a batch of HBM slices into host bytes in one runtime read, on
  the terms of `to_hbm(pairs)`; `HostBufferSliceMut::split_at` divides one host buffer among its
  pairs.
- `furiosa-opt-rt`'s `Hold::blocks(view, access, &blocks)` holds only some equal blocks of a view,
  which `Blocks::new(size, count, runs)` names by runs; `Blocks::difference` removes one set from
  another. A lease, or a launch through `launch_holding`, then excludes only the work that reaches
  those blocks, by each one's access, so a transfer into another block of the allocation neither
  waits for it nor is refused. Two holds of blocks of one size on one grid compare 64 blocks a word.
- `HostBufferSlice::chunks` and `HostBufferSliceMut::chunks` split host bytes into consecutive
  pieces that keep their place in the memory, so the rows of one host buffer pair apart in a batch.
  A slice's `bytes()` / `into_bytes()` give the CPU its bytes once the transfers on them ended,
  without waiting for transfers on the rest of the buffer, and return `DeviceError::Poisoned`
  instead of panicking.
- `HbmBufferSlice::from(&tensor)` and `HbmBufferSliceMut::from(&mut tensor)` give a typed tensor's
  memory, its cells in `m![Chip, Element]` order, to the batched `to_host(pairs)` and
  `to_hbm(pairs)`. `same_layout::<A, B>()` says whether two mappings lay their cells out alike, so
  bytes in one order need no relayout into the other.
- `HostTensorView` and `HostTensorViewMut` type host bytes, such as one row of a larger
  `HostBuffer`, as a tensor; `try_from(slice)` checks their length. `view.to_hbm::<Chip, Element>`
  copies them as `HostTensor::to_hbm` does, `.output(&mut hbm)` included, and
  `hbm.to_host(..).output(view)` reads into them, relaid out where their order is not the device's.
- `unsafe { blocks.pick(&indices) }` aliases the blocks of a `Slice` of HBM tensors that `indices`
  names, in that order and repeats included, as `alias` aliases a range of them; an index past the
  end is `Error::Invalid`.
- `HbmBuffer::alloc(&device, Layout::new(bytes, alignment))` starts the buffer on a multiple of a
  power of two, whatever earlier allocations left: a buffer whose device time follows its address
  (pages many rows gather at once) can sit at one place. A size alone keeps the allocator's grain.
- A transfer into or out of a data-memory tile of slices at a runtime index, such as
  `rows.view_mut().slice_tile::<A, 1, _>(g)` in `for g in 0..count`, compiles: the core reads the
  index as it issues the transfer, and the PE of each block of the tiled axis that holds the tile
  moves its descriptor there. Use it to fill or read a tensor's slices a tile at a time from a loop
  of runtime count; the tiled axis steps by a divisor of a PE's 64 slices, in blocks that divide a
  PE or fill whole PEs. It failed with `a Partitioning tile requires a constant physical offset`.
- A loop of static count whose vector pass reads a loop-carried value in the vector registers as
  its register operand and writes the next version compiles: its trips alternate two register
  areas. It failed with an allocation that waited for the current version to die.


### Fixed

- On the host, a tile of a view keeps its place through a `reshape` that renames its axes, and so
  does a view that `pad` or `unpad` gave another extent. A tile under the new names read and wrote
  the first row of the old tile, and a renamed `unpad` read one row for all.
- On the host, `chip_shuffle`, `chip_slice`, `hbm_chip_shuffle`, `asymmetric_chip_slice`, their
  cluster forms and `chip_tile` / `cluster_tile` give each chip or cluster of an `m![N]` factor its
  own copy, as the device does. Every position read and wrote the first copy, so the others stayed
  zero.
- `vector_log` configures the sub context's registers for its own write, as a VRF store from the main
  context does, and waits for a sub-context command still using them. It ran on the registers that
  the last sub-context command left, also one of an earlier launch, so a log after a vector pass on
  `device.sub` could store wrong tags.
- A kernel that writes blocks of a `&mut Slice` and reads a scalar of another launch input, such as
  a second slice's `len()`, compiles. It failed with "neither an unwritten launch input nor synced
  to the core", as if a block could overlap the other input, which a launch refuses.
- A gather by SPM positions takes a runtime prefix, `by_positions::<..>(&positions).prefix::<..>(
  &lengths, offset)` with or without `overfetch()`, as a gather by byte offsets does: it lands the
  entries the positions below each batch's length name. It failed to compile, expecting byte offsets.
- A gather or scatter of a slice by byte offsets, checked or `unchecked`, waits for its index list
  to land before its payload reads it, as a gather of a tensor does. It relied on the DMA queue
  running the list's copy first, which does not order the payload's read of the list after the
  copy's writes, so the payload could read the previous transfer's offsets. A checked transfer
  still checks its offsets while the list lands.
- A multi-chip kernel whose chips run different trip counts of a runtime loop whose trip holds a
  loop, such as `for _ in 0..count { for _ in 0..2 { .. } }`, or take different arms of a runtime
  branch whose arm loops, and then exchange data, runs to the end. The branch balance counted no
  loop whose trips sync, so the chips' base timestamps parted by the syncs of the trips one ran
  and the other skipped, and one waited for a release its peer never made ("rank N left request M
  unanswered"). A loop now counts its body's syncs on each trip of its limit, which the trips a
  chip skips reserve.
- An inter-slice reduce whose result keeps fewer slices than its input, the others padding, such
  as `vector_inter_slice_reduce::<m![1 # 256], _>` over slices that also hold lanes of the summed
  axis, compiles again; it stopped with "visa: while lowering TensorUnit / failed to find
  dummy(256)". The padding slices take copies of the result.
- A store after loops whose trips sync only the cores, such as a kernel's result into its output,
  compiles when nothing read the stored memory since it was last written. One cluster's DMA there
  stopped the compiler with "has inter-cluster write without reader synchronization". A store
  that follows another cluster's read of its memory still waits for the reader.
- A write through a tensor that a runtime index selects from an array, such as one layer's pool in
  a rolled loop, counts as a write of the array's tensors only. A gather whose prefix lengths are a
  tile of a parameter the kernel only reads compiles in such a kernel; it stopped with "lengths ...
  read in place are not an unwritten launch input". A gather or scatter there by a few offsets of
  such a parameter holds them in its descriptors, as it does in a kernel without the selection.
- A gather with a runtime prefix that writes into a view of a DM tensor compiles when the kernel
  wrote the prefix lengths itself, such as a tile it copied out of a length table. The lengths'
  transfer into SPM was left unlowered, and the compiler stopped with "Lowering Deadline Violation:
  TensorDmaByShapeKind() is allowed up to precommandgen, found in lir".
- A DMA through `chip_tile` views of HBM or DM tensors compiles, on one chip or from one chip to
  another, when only DMAs read or write the views; it was refused with "tiling a non-in-slice axis
  is not lowered yet". A chip tile past the first chip that another operation uses is refused with
  its own message. A load from one chip's HBM into another chip's DM, which stopped the compiler
  with an internal error, runs on the source chip's DMA engines.
- A device function that a library launches finds its kernel when the launch's type holds a slice
  of another crate's values, such as `&'static [Branch]` with `Branch` re-exported: the binary
  registered the kernel under the values' definition paths, which the library does not print, and
  the launch failed with `UncompiledInstance`. Such a launch also no longer needs
  `-Ztrim-diagnostic-paths=false` to keep rustc from aborting the build.
- A device function that always panics raises its panic at the launch also when it unrolls a
  loop with `#[unroll]`. Dead-code removal dropped the panic with the work before it, so the
  image was empty and the launch returned the output buffer's previous contents.
- A contraction that sums a Time digit up to a runtime count compiles when the fetch reads that
  digit contiguously with the digits around it, as the values of one KV head over its 32-channel
  chunks; it was refused with "no fetch iterator of [...] streams the accumulated DPE iterator".
  A fetch now steps every runtime-counted digit with an iterator of its own.
- A runtime branch that writes a `&mut` tensor through a reshape taken before the branch, which
  relabels the tensor without changing its layout, updates the tensor; the write was dropped, and a
  kernel whose only output it was stopped in LIR with "an opt Image requires exactly one NPU task".
- A contraction whose output rows run to a runtime count compiles when its row digit sits next to
  a contiguous inner digit, as with one KV head a slice; it was refused with "runtime row
  iterator cannot merge with contraction iterators".
- A Tensor Unit fetch from a tensor whose `Slice` pads an axis past its next power of two, such as
  40 heads on `m![Heads # 256]`, compiles; it stopped in LIR with an internal compiler error.
- A DMA through a padded composite axis such as `[S, Phases] #{!} 1104` copies each row from its
  own source row; it read every row from the first one without an error.
- Reading through a runtime-indexed array of references that names one tensor more than once
  (`[x; 2][index]` in a runtime loop) compiles; LIR verification stopped it with "tries to finish
  read in invalid state".
- A reduction that keeps an axis written as two adjacent digits outside the reduced axis passes
  the accumulator check; it counted every kept cell as an accumulator slot.
- A multi-chip device function compiles with more than 4 GiB of outputs that only their own chip
  writes; EDF verification counted every output against the 4-GiB peer-visible DRAM budget and
  stopped it with "dram shared size is not enough".
- On the CPU backend, `Cmp::LessUnsigned` and `Cmp::GreaterUnsigned` compare magnitudes, as the
  NPU's branch unit does: `-4 <u 7` holds. They compared raw bit patterns, so the backends disagreed
  on negative elements.
- `HbmTensorView::to_spm` of a view mapped over several chips compiles: each chip loads its own
  element into its own SPM. It stopped with `Spm remote write is not allowed`, as every chip's SPM
  was staged from chip 0.
- A gather or scatter compiles when its data-memory side spreads over a slice count that is not a
  power of two (160 of 256 slices, say), in one partition axis or several. It stopped with an
  internal compiler error in DMA segmentation.
- A data-memory copy between layouts whose per-slice runs straddle compiles, such as 20-feature
  runs copied into 16-feature runs. It stopped in the LIR check with "64 alignment is required" or
  "has an inconsistent state", which read each step to the next slice as a step within one slice.
- The CPU backend runs a relayout that no single sequencer walk addresses, such as runs that
  straddle each other's slices (20-feature runs copied into 16-feature runs), by moving each cell to
  its coordinates. It panicked with `transpose: Src must be covered by the dst stream`. A DMA of that
  kind is checked for DM write alignment on the pieces both layouts share; it was refused as a
  one-cell burst.
- A DMA into a destination that pads the inner digit of a split axis, such as
  `m![L3 % 6 # 8, K3 % 88]` loaded from `[L3, K3]`, compiles and keeps every live cell; it
  stopped in VISA lowering with "cannot factorize common axis".
- A copy that reads a high digit of a padded axis, such as `A # 8192 % 4096 / 2048` over
  `A = 7168`, reads each of its values from memory; it read the digit's first value for all of
  them.
- Reading a view redeclared without its owner's padding, such as `m![Slice, Rows # 8, Width]`
  read as `m![Slice, Rows, Width]`, returns the owner's rows on the host and in Tensor Unit
  fetches on the CPU backend; it read the padded owner as if it were compact.
- A DMA from or into a physical SRAM view that starts past the tensor's first cell, such as its
  second half, compiles and keeps every cell outside the view; translation refused it.
- A gather with a runtime prefix compiles over several batch axes, split batch digits, padded
  DRAM axes and single-position prefixes, and reads only the prefix's rows; translation refused
  several of these, for example with "gather prefix batch lengths must enumerate whole contiguous
  axes".
- An array index bounded by a runtime extent compiles; translation accepted only a plain scalar
  index. A runtime index into an array of slice tables keeps each table's descriptors; it stopped
  with "a runtime index requires HBM tensor leaves".
- A slice-tensor gather that indexes an axis inside its entry compiles, and a Tensor Unit fetch of
  a contiguous stream longer than one command's element limit is split in fetch units, so its
  fetches cover the whole stream.
- A loop whose carried values alias one input, that returns a tensor it captured, or whose
  carried states return one tensor, also when unrolled, reads the carried value in every trip.
- A contraction whose padded destination is larger than its inputs neither repeats nor truncates
  them, a slice promotion keeps its inputs' valid counts, and a contraction whose row groups each
  own an accumulator index compiles; it was refused.
- A runtime loop whose body advances a scalar by a constant step, such as a position carried to
  the next trip (`at + 1`), compiles; a runtime loop carried no scalar and refused it. An unrolled
  loop that selects physical tiles by a symbolic offset compiles.
- Guarded waves of DMAs and Tensor Unit commands pass verification; they exceeded its 16-state
  budget. Verification also accepts a page remap over a tensor that maps the page elsewhere, and
  reuse after a loop of memory the loop read; it refused both.
- Verification of a runtime branch whose arms map a tensor's pages to different physical pages
  reaches every cell the tensor may occupy after the branch. A DMA from that tensor on one arm
  finished on only some of them, so a later write or page remap of the others was refused with
  "used without wait" or "page table update while cell is in use" although the DMA was awaited.
- A runtime-span reduce's result loaded into the register file can be read by later
  vector-engine ops at each slice; they refused the operand.
- A data-memory copy that the compiler splits into several streams merges only streams whose
  combined traversal writes each destination cell once; it stopped with "destination sequencer
  overlapped".
- A cross-chip HBM shuffle publishes to every cluster of the destination chip; the LIR check
  refused any read of the shuffled tensor.
- In a multi-chip kernel, a staged scalar lookup table is staged on every chip from that chip's
  own copy; it took chip 0's copy in a one-chip shape.
- A kernel whose DMAs pending together share a completion id runs to completion; the device's DMA
  ring bookkeeping lost count of such DMAs and stopped the kernel.
- A kernel whose resource analysis exceeds its state budget is refused; it compiled without the
  check. Profile regions in the source survive parallel compilation.
- On the CPU backend, a copy into the capacity prefix of a resized axis writes each source cell
  once and keeps the rest, and a view renamed or tiled after a padded prefix keeps its
  coordinates.
- A multi-chip kernel whose chips take different arms of a runtime branch, each by its own value,
  and then exchange data runs to the end. The arm with fewer syncs advanced the chip's base
  timestamps less than the other arm, so after the branch the chips named every sync from a
  different base and one waited for a release its peer never made ("rank N left request M
  unanswered"); that arm now releases the missing timestamps as barriers of the chip's own
  clusters.
- `contract_time_prefix` over values whose reduced units the fetch streams with their flits as one
  iterator, such as each key's 32-channel chunk right after the previous key's, compiles; it stopped
  in LIR with "no fetch iterator ... streams the accumulated DPE iterator".
- NPU tensor transfers rearrange bytes on the host when host and HBM layouts differ.
- A launch of many short Tensor Unit operations no longer runs past its time limit while one
  cluster waits for the other; profiling at `info` or `debug` made this likely.
- A loop over a runtime count hands the tensor unit every command its last trip queued before
  checking the count. They were dropped when the count ended the loop before its static bound, so
  a DMA after the loop could start without the wait queued for it and read a vector engine output
  before the engine wrote it.
- A contraction committed with `commit_prefix` counts any number of rows its command holds, such as
  every row of a 384-row tile streamed against weights in the TRF: a count only shortens the
  command's iterators. It was refused above 128 rows with "runtime row capacity must be in 1..=128".
- `to_trf_prefix` over a digit that the fetch's switch brings in from Slice, such as 16-row units of
  rows landed a quarter a slice and turned by `InterTranspose`, is refused with the rule: each
  sending slice holds another count of those rows, and a count sets one limit for every slice.
  Count whole digits the fetch streams (the quarters) and count the reads of the TRF finer. It
  failed in LIR with "outermost fill iterator .. is not the 8 MAC rows".
- A contraction counted over row groups that its inter-slice reduce promotes takes a vector operand
  that is constant over the row groups and the digits beside them and changes past them, such as a
  scale a block of outputs: the count shortens that operand's iterator too. It was refused with
  "operand iterators [..] merge the 8 row groups with another digit".
- A command that only fetches, switches and commits, such as a spread of each row's scales over
  slices, takes `commit_prefix` with a runtime count. It was refused with "runtime rows require
  either a contraction or a vector pass".

## [v0.9.0]

### Changed

- Replace `dma_gather_scaled` / `dma_gather_unscaled` with
  `gather::<IndexedAxis, Payload>().by_byte_offsets(index)` / `.by_positions::<Domain>(index)`,
  followed by `.to_dm(&mut device.tdma)`.
- Replace `dma_scatter` / `dma_scatter_unscaled` with
  `dst.view_mut().scatter::<IndexedAxis, Payload>().by_byte_offsets(index)` /
  `.by_positions::<Domain>(index)`, followed by `.from_dm(&mut device.tdma, updates)`.
  `from_dm` consumes the updates; use `from_dm_view` to pass a view.
- `IndexedAxis` declares the indexed region of the table or destination; `Payload` declares
  the values transferred per index. HBM byte-offset indices infer `Domain`; SPM position
  indices require it explicitly, including any named cluster axes.
- Gather output and scatter updates may interleave domain and payload axes across their placement.
  `IndexedAxis` must still be a consecutive region.
- Low-level `Tensor::gather` is no longer public and `Tensor::scatter` no longer takes a
  `scaled: bool` argument. Use the staged HBM gather/scatter APIs above.
- NPU backend `Function::{alloc,write,write_into,read,read_into}` are no longer public.
  Use `HbmBuffer::alloc`, `HostTensor::to_hbm`, and `HbmTensor::to_host`;
  use `.output(..)` for transfers into existing tensors.
- `MappingExt::split_at` returns `Result<(Mapping, Mapping), SplitAtError>`.
  `FindAxisError::SpanExceedsMapping` and `WindowAxisError::SpanExceedsMapping` become
  `SpanDoesNotDivide`.
- Replace `Mapping::remove_padding()` with `remove_outermost_padding()`.
- `TileError::Split` becomes `SingletonLength`, `IndexNotLocated`, or `WindowDoesNotFit`.
- `furiosa-opt-lower::ElementSizeError` now has only `NotByteAligned` and `NotElementAligned`;
  update exhaustive matches accordingly.
- A submitted launch runs to completion even when its Future is dropped or forgotten, and its
  memory stays in use until the device finishes. Why: once submitted, the device reads and writes
  the launch's memory until it finishes, and dropping a Future cannot stop it. If the Future owned
  the work, dropping it would have to either block until the device finishes or free memory the
  device still uses; the runtime keeps the memory until the device reports completion instead, so
  a drop never blocks and never frees memory in use. Compiled launches on the same device may
  reuse chip-local memory in submission order; multi-chip `DramShared` and generic tasks stay
  exclusive. A host transfer waits for the launches and transfers submitted before it on its
  bytes. Exhausted launch identities fail with
  `Error::Device(DeviceError::Capacity)` rather than wrapping.
- A `DeviceSend` impl written by hand implements `arguments(&self, access)` instead of `bind`: it
  yields its memory as `(HbmBufferSlice, Access)` pairs in declaration order, each on every chip of
  its buffer, passing `access` on for memory it may write and `Access::Read` otherwise (a buffer
  field yields `buffer.slice(.., ..)?`). Why: the runtime checks each argument as a read or a
  write, so same-launch alias conflicts and conflicting transfers fail with `Error::Device(DeviceError::Busy)`,
  and one with a slice on only some chips fails with `Error::Invalid`; `&T` lowers the access to
  `Access::Read`. `#[derive(DeviceSend)]` needs no change.
- `Device::memory()` returns `Memory` on both backends: `capacity()` is the DRAM bytes per chip it
  can allocate and `usage()` a snapshot of what is free. Why: a model sized for the CPU backend is
  sized within the NPU's memory. Migrate: `Device<Npu>::memory()` returned the free bytes; use
  `memory().usage().available`. On the CPU backend, `capacity()` is the DRAM an RNGD chip offers
  the topology's PEs before the firmware's share, an upper bound of the NPU's, and allocations are
  held to it.
- An HBM tensor or view on the CPU backend is the memory it names, as on the NPU: a tensor made
  from a buffer shares its bytes with the buffer's aliases instead of copying them, a launch's
  writes reach every owner of the memory it wrote, same-launch alias conflicts are rejected,
  dependent launches run in submission order, and one given another device's memory fails
  with `Error::Device(DeviceError::ForeignBuffer)`. Why: a program that runs on the NPU runs on
  the CPU backend with the same results. Migrate: a CPU test that relied on a tensor keeping its
  own copy reads through `to_host` after the launch.
- `HbmBuffer::alloc` and `HbmTensor::alloc` place chip-local DRAM, all of each chip, and
  `memory()` counts all of it. Why: a chip sees its peers' DRAM through (16 - chips) / chips
  windows of 4 GiB, 28 GiB of each chip at two chips, and every allocation used to sit in that
  window, so a multi-chip device held no buffer past it. A function writing a caller's buffer
  from another chip declares that argument peer-written, and binding chip-local memory there is
  refused. Migrate: allocate such a buffer with `HbmBuffer::alloc_shared`; a launch's own returns
  are already shared.
- `HbmTensor::new()` is for device functions: outside one, the NPU backend panics instead of
  returning a tensor without memory. Migrate: allocate host-side tensors with
  `HbmTensor::alloc(&device)`.
- `HbmScalar::write(value, dma)` is `HbmScalar::from_host(value, dma).output(&mut scalar)`. Why:
  every host-to-HBM copy is `to_hbm`-style work that `.output` points at existing memory. Migrate:
  replace `scalar.write(value, &mut device.pdma)` with that call.
- The prelude re-exports the runtime items programs write (`launch`, `Device`, `Topology`,
  `HbmBuffer`, `HbmBufferSlice`, `HbmBufferSliceMut`, `Chips`, `HostBuffer`, `HostBufferSlice`,
  `HostBufferSliceMut`, `Kernel`, `Loadable`, `DeviceFn`, `DeviceSend`, `Access`, `DeviceError`,
  `CurrentBackend`) and the backends (`Backend`,
  `Cpu`, `Npu`, `IndexUnit`, `IndexValueError`) instead of every item of `runtime` and `backend`.
  Why: plumbing names such as `Kind`, `Memory` or `Runtime` collided with a program's own glob
  imports. Migrate: import anything else from `furiosa_opt_std::runtime` or
  `furiosa_opt_std::backend`.

### Added

- A task chunk may span up to the device's 2-MiB task code region (`TASK_CODE`), so an instruction
  whose code alone exceeds the 1-MiB chunk the compiler splits at, such as a loop with a long
  body, compiles into a chunk of its own instead of stopping the compile. Two consecutive chunks run
  from the two ends of the region; an older runtime refuses such an image at parse.
- `furiosa-opt-lower` exposes `gather_payload`, `scatter_payload`, and `validate_*` helpers
  for indirect DMA validation.
- Mapping inspection adds `MappingExt::{remove_axis,is_broadcast,has_bottom_pad,has_no_padding}`
  and `Mapping::innermost_writable_size`.
- `gather::<..>().by_byte_offsets(index).sparse_prefix(valid_length)` limits work to a runtime
  prefix, rounded up to a DMA skip-unit boundary. Every index entry must contain a valid byte
  offset, including entries beyond `valid_length`.
- `DmTensorView::to_spm` stages tiled DM windows for SPM gather, so large indices can be
  processed in bounded chunks.
- `HbmScalar<T>` passes one runtime `bool`, `i32`, `u32`, `i64`, `u64`, or 64-bit `usize` value
  from the host to every chip in a device function. Create one with `HbmScalar::from_host`, update
  its existing HBM allocation with `HbmScalar::from_host(value, dma).output(&mut scalar)`, and load
  it in device code with `to_spm`.
- Device scalar expressions support Rust integer `as` casts among `i32`, `u32`, `i64`, `u64`, and
  `usize`. Runtime `usize` values can select tensor tiles without narrowing to `i32`.
- A runtime scalar can guard work inside a statically bounded `for` loop, including an
  `#[unroll]` loop. Runtime loop bounds and `break` remain unsupported; use an `if` in each
  iteration to skip work beyond the runtime limit.
- `DmTensor::alloc(&device)` keeps SRAM across launches, borrowed through `&DmTensor` and
  `&mut DmTensor`. A launch whose compiler scratch would overlap a live `DmTensor` is refused
  instead of overwriting it.
- `HostTensor::try_from(host_buffer)` reads a `HostBuffer` of the tensor's length as a host
  tensor, and `HostTensor::into_buffer` gives it back, so host bytes and host tensors pair up as
  `HbmBuffer` and `HbmTensor` do. A page-locked buffer stays page-locked on the NPU backend.
- `HbmBuffer` holds memory whose size is known only at run time, on both backends with the same
  methods: allocate it with `HbmBuffer::alloc(&device, bytes)`, copy host bytes into it with
  `host.to_hbm(&mut device.pdma)` and out with `buffer.to_host(&mut device.pdma)`, each into fresh
  memory or with `.output(to)` into existing memory (a length mismatch is an error). `HbmTensor::try_from(buffer)`,
  `HbmTensor::alloc(&device)` and `into_buffer` convert without copying; `size()` and `addr()`
  report its bytes per chip and where it starts, `Device::topology()` the chips and PEs. It has no
  `Clone`: divide it with `split_at`; where two owners must share a range (for example, one pool
  split into per-layer parts), `HbmBuffer::alias` makes a second owner. Compiled launches may reuse
  chip-local memory through either owner in submission order, and transfers wait for earlier device
  work on their bytes; multi-chip peer-shared memory remains `Error::Device(DeviceError::Busy)`.
  `device.pdma.to_hbm(pairs)` copies many `(host bytes, HBM slice)` pairs into existing buffers in
  one runtime write, rejecting any length mismatch before copying.
- `buffer.slice(chips, bytes)` / `slice_mut` pick some chips (`..`, a range, one rank or an array
  of ranks) and a byte range of each, so a transfer can fill one chip, read one replica or skip
  padding chips; the host side is those bytes chip after chip in rank order.
  `HbmTensorView::try_from(buffer.slice(.., offset..)?)` (and `HbmTensorViewMut` from
  `slice_mut`) is a checked typed view of every chip.
- Launches and host transfers are `Prepared` until `.await` or `.submit()`; `.submit()` starts one
  at once and returns it as `Submitted`, a Future to await later, so the host can prepare the next
  step while the device runs. It applies to `device.launch(f, args)` and `launch(f, args)`, to
  `to_hbm` and `to_host` of tensors and bytes, each with or without `.output(out)`, and to
  `HbmScalar::from_host`. `.await` alone still starts the
  work when awaited. A submit of pinned memory never waits for queue space; see `HostBuffer` for
  which transfers overlap host work. `Submitted::accepted()` returns a launch's refusal at
  submission.
- `HbmBuffer::ready()` and `HbmTensor::ready()` resolve once the device work submitted before them
  that writes their bytes ended, and `Device::synchronize()` once every earlier launch and transfer
  did, without copying.
- `HostBuffer` is host memory for transfers: `HostBuffer::zero(len)`, `HostBuffer::from_vec(bytes)`
  or `HostBuffer::from(&bytes)` (a copy), read and written through `Deref`, sliced with
  `slice(bytes)` / `slice_mut(bytes)`. It is page-locked where the system allows (`is_pinned()`
  tells), and `to_hbm` / `to_host` then move it directly and asynchronously; otherwise, as with
  other host bytes (`HostBufferSlice::from(&bytes)`), the transfer completes before `.submit()`
  returns, as with pageable memory on CUDA. Use a host buffer where a transfer should overlap other
  work.
- `function.load(&device)?` finds a `#[device]` function and loads it once, returning a `Kernel`
  that launches like the function (`device.launch(kernel, args)`, `launch(kernel, args)`) without
  looking it up again. A generic function loads the instantiation its arguments select
  (`Loadable::<Args>::load(f, &device)?`), and its kernel refuses other arguments with
  `Error::Invalid`. Load before sizing other allocations, so the function's persistent memory is
  already taken. Without a kernel, the first launch of a function on a device loads it on the
  calling thread.
- `runtime::DeviceError` names the runtime's reasons inside `Error::Device` (`Busy`,
  `ForeignBuffer`, `OutOfMemory`, `Reserved`, `Panicked`, ...), so matching one needs no other
  crate; `runtime::Kind` names the memory an `OutOfMemory` ran out of.
- `Error::Invalid` reports a request the memory cannot take: a range or chips outside a buffer, a
  host length that does not match its slice, or a buffer a tensor type does not fit.

### Removed

- `DeviceFn::execute` and `DeviceFn::execute_into`. Why: the backend binds a launch's arguments
  and returns in one place, and allocates new returns itself. Migrate: replace
  `F::execute(args).await` with `launch(f, args).await` and `F::execute_into(args, &mut out).await`
  with `launch(f, args).output(&mut out).await`; code that names `DeviceFn` as a bound needs no
  change.
- `into_vec` and `to_vec` of `HbmTensor` and its views, and their `to_buf` on the NPU backend; it
  stays on the CPU backend, whose device memory is host memory. Why: on the NPU these returned
  empty data, since HBM bytes move only by DMA. Migrate:
  `hbm.to_host(&mut device.pdma).await?.into_vec()`.
- `runtime::Buffers`, `runtime::TupleApply` and the `backend::npu` module (`Function`, `function`,
  `Key`, `HostBuf`). Why: a launch binds its arguments through `DeviceSend::arguments` and finds
  its function through `launch` or a `Kernel`, so nothing outside std names them. Migrate: bind
  through `arguments`, launch with `launch(f, args)` or `f.load(&device)?`, and hold transfer bytes
  in a `HostBuffer`.
- `Error::Chips` and `Error::Poisoned`. Why: the runtime reports both failures with its own reason.
  Migrate: both failures arrive as `Error::Device`; match its `runtime::DeviceError` to tell them
  apart.

### Fixed

- `DmTensorViewMut::to_dm_view` preserves the destination mapping's `Bottom` padding.
- Vector pipelines support repeated reads of one VRF value.
- Runtime loop indices preserve their updated values across iterations in optimized builds.
- Unsupported register-file stores report compilation errors when they would discard computation.
- Inter-transpose layouts exceeding the consecutive-transfer limit fail compilation.
- Kernels exceeding `trace` profiling capacity can still run unprofiled or use `info` / `debug`.
- Launches reject conflicting argument bindings, overlapping writable buffers, and misaligned
  SRAM views. Completed launches release temporary buffers.
- `Ident::new` accepts lowercase ASCII axis names, matching identifiers parsed from strings.
- With `FURIOSA_OPT_PROFILE`, a refused capture chunk emits a `WARN` event on `span::npu` and is
  skipped. Overflowed anchors, a filled capture ring or unordered clocks no longer fail the
  launch or later launches of the function.
- On the NPU backend, `to_hbm` and `to_host` lay a tensor out as the destination type says,
  rearranging it on the host when the host and HBM layouts differ, as the CPU backend does; they
  copied the bytes unchanged.
- A Tensor Unit fetch from a tensor whose `Slice` pads an axis past its next power of two, such as
  40 heads on `m![Heads # 256]`, compiles; it stopped in LIR with an internal compiler error.
- A DMA through a padded composite axis such as `[S, Phases] #{!} 1104` copies each row from its
  own source row; it read every row from the first one without an error.
- Reading through a runtime-indexed array of references that names one tensor more than once
  (`[x; 2][index]` in a runtime loop) compiles; LIR verification stopped it with "tries to finish
  read in invalid state".
- A reduction that keeps an axis written as two adjacent digits outside the reduced axis passes
  the accumulator check; it counted every kept cell as an accumulator slot.
- A multi-chip device function compiles with more than 4 GiB of outputs that only their own chip
  writes; EDF verification counted every output against the 4-GiB peer-visible DRAM budget and
  stopped it with "dram shared size is not enough".

## [v0.8.1]

### Fixed

- Ship the production-signed bootloader in runtime packages so production devices can initialize.
- Align `furiosa-opt-rt`, `furiosa-opt-abi`, and `furiosa-opt-ipc` with the release version.

## [v0.8.0]

### Added

- `HbmTensor::hbm_chip_shuffle` and `HbmTensorView::hbm_chip_shuffle` compile; only the view API
  existed before, and it reached MIR only.
- `DmTensor` and `DmTensorView` provide `chip_shuffle`, `cluster_swap`,
  `chip_slice::<Axis, Output>`, and `cluster_slice::<Axis, Output>`. Each slice call declares its
  resulting `Element` mapping, and these methods build a redistribution that `to_dm` or
  `to_dm_view` fuses into one SRAM DMA. Repeated slice calls can remove independently located axes.
- `DmTensor::{asymmetric_chip_slice,asymmetric_cluster_slice}` select one local slice per dimension index
  through the sub-context.
- `SpmTensor<D, Chip, Cluster, Pe, Element>` places a value in scratchpad memory, with `Pe` naming
  the fused PEs a cluster's 64-slice groups form. `DmTensor::to_spm` and `SpmTensor::to_dm` move a
  dense tensor between DM and SPM through Tensor DMA, and require `Pe::SIZE == Slice::SIZE / 64`.
  `Element` must fit the 4 KiB scratchpad one PE holds, checked at compile time.
- `furiosa-opt-examples` provides separate chip- and cluster-reduction examples for ReduceScatter,
  AllGather, ring-style AllReduce, and Butterfly AllReduce.
- The fetch-size rule is published as `config_fetch_volume` / `FetchContext` in `furiosa-opt-lower`.
  A fetch narrower than one SRAM access word is legal when the cast widens the payload back to
  whole words, which the compiler used to reject.
- `furiosa-opt-rt`: `Device::open(topology)` for a set of chips and
  `Device::builder(topology)` to set the per-launch `timeout`; `Function::load` from a device
  function's image; `Function::launch(inputs, outputs)` awaiting a `Launch`; and
  `Function::profiled(level)` returning the spans of one launch. Host memory goes through
  `Pinned<[T]>` and `Device::write`/`read` over `(bytes, view)` pairs, where a `Buffer` view is
  a `slice`, the buffer `on` one chip, or `on_all`.
- `Device::launch(function, args)` launches with the context as the function's first parameter:
  `device.launch(f, (&a, &b))` is `launch(f, (&mut device, &a, &b))`.
- A task panic reports its message: the firmware sends it with the failing code, and the host error
  shows it.
- `HostTensor::pinned()` moves a tensor into page-locked memory, and `to_hbm(..).output(&mut hbm)` /
  `to_host(..).output(&mut host)` transfer into an existing tensor. A transfer to or from pinned
  memory is the DMA's direct source or destination; pageable memory has its pages pinned on every
  call, which costs a few microseconds per page.
- The firmware on each cluster logs through `log`, at the level the host process's logger allows
  for the `furiosa_opt_firmware` target; the lines appear in the driver's `pe_log` debugfs files.
  At `debug` every launch reports its setup time and its tasks' time.
- Device parameters support fixed-size arrays and borrowed, nested structs.
  Runtime loop indices can select tensor references such as `model.layers[index].weight.x`.
- Mapping factors accept generic axes and parenthesized counts, such as `m![Width / Factor]`
  and `m![Width / (Width / 256)]`.
- `#[unroll]` fully expands a static `for` loop before scheduling. See [Unroll a loop](https://developer.furiosa.ai/furiosa-opt/book/scheduling/tuning.html#unroll-a-loop).
- `DmTensorViewMut::slice_tile` creates mutable slice views.
  Indexed writes through these views are not yet supported by NPU compilation.

### Changed

Breaking changes come first, each with what to write instead.

- A chip is a chip and a device is a device. `#[device(chip, pe)]` declares chips of PEs, so the
  runtime counts `Topology { chips, pes }` where it said `devices`, ranks a `ChipRank` where it said
  `DeviceRank`, holds `CHIP_PES` where it held `DEVICE_PES`, and reads `FURIOSA_VISIBLE_CHIPS` where
  it read `FURIOSA_VISIBLE_DEVICES`.
- `Error::Chips` is what a failure to open the chips is called, where it was `Error::Group`.
- `FunctionError::WrongTopology` names its `image_chips` the chips its message already called
  chips, where the field said `image_devices`.
- `Device` is what a process opens and what a device function runs on, replacing both `Context` and
  the `DeviceGroup` that only existed because `Device` named a chip. `Device::new(topology)` opens
  chips of its own, so two devices of one topology hold different PEs, and a device function's first
  parameter is `&mut Device`. `Context` survives where it is one: the tensor-unit and DMA contexts a
  device carries, `main`, `sub`, `tdma` and `pdma`.
- One `Topology`, in `furiosa-opt-rt` and re-exported by `furiosa-opt-std`, which held a second
  copy of the same two fields. Naming exact chips is `Builder::among`'s, so the variant that
  carried a chip list is gone with the conversion that was its only constructor.
- `HbmTensor::dma_gather_unscaled` takes its raw row-position index as an `SpmTensor<i32>` instead
  of a `DmTensor<i32>`: the kernel now stages the index into SPM itself with `to_spm` rather than
  leaving the compiler to insert that transfer. The index's `Pe` must be padding-only (`m![1 # 4]`),
  since the gather reads the whole list off PE 0.
- `TuContext::{parallel_copy_chip_slice,parallel_copy_cluster_slice}` are replaced by
  `DmTensor::{asymmetric_chip_slice,asymmetric_cluster_slice}`. The input tensor is now the receiver,
  the sub-context is the first argument, and the input scalar and dimension types plus the number of
  slice indices are inferred instead of supplied as generic arguments.
- `DmTensorView::{dm_chip_shuffle,dm_cluster_swap}` are replaced by the staged
  `chip_shuffle(...).to_dm(...)` and `cluster_swap().to_dm(...)` forms. Use `to_dm_view` as the
  terminal operation to write into an existing view, and start the same operations directly from a
  `DmTensor` when no explicit view is needed.
- `VectorInitTensor::vector_intra_slice_unzip` infers the group-tiled input `Time` mapping. Calls now
  provide only the axis name and output `Time` mapping, for example
  `vector_intra_slice_unzip::<I, m![R]>()` instead of
  `vector_intra_slice_unzip::<I, m![R, 1 # 2], m![R]>()`.
- `DmTensor::to_dm` can relayout every DM dimension. Its generic arguments are now
  `<Chip2, Cluster2, Slice2, Element2>` instead of `<Slice2, Element2>`; unchanged dimensions can be
  repeated explicitly or inferred with `_` from the expected output type.
- The device-call ABI now uses `Binding`, structural `Bindings`, and `DeviceOutput`; `Buffer`,
  `BufferList`, `FixedBufferList`, `KernelOutput`, and `KernelOutputDestination` are gone. Derived
  `DeviceSend` implementations update automatically. Manual implementations must return
  `impl __private::Bindings` from `bind()`, and manual `DeviceFn` output types must implement both
  `DeviceSend` and `__private::DeviceOutput`.
- A DM-producing slice now requires an 8-byte-aligned `AxisToSlice` stride. An asymmetric slice
  additionally requires that axis to be outermost in `Element`, and a chip shuffle requires a
  permutation of the tensor's chips. Redistribution source and slice indices must be compile-time
  constants. Invalid mappings no longer reach hardware as a different operation than the kernel
  declared.
- A launch and a transfer return `Result`: `launch(f, args).await`, `device.launch`, `to_hbm`,
  `to_host`, their `.output(..)` forms and `Device::acquire` are `Result<_, furiosa_opt_std::Error>`
  on every backend. A queue that is full, a device that fails or times out, memory that runs out,
  an HBM tensor never placed by `to_hbm`, or a device function the binary has no image for is an
  error the caller handles, not a panic. `#[derive(DeviceSend)]` follows: `bind` returns `Result`.
- `Device::new(function.topology())` names the device group it opens, where
  `Device::new()` returned a process-wide context and left the device to `Acquired::bind`.
  `#[device]` gives every function a `topology()`, and `Acquired` is gone with the singleton it
  guarded. Each acquisition opens a group of its own, so two contexts of one topology hold
  different PEs.
- A device function's image records the topology it was compiled for and what each argument slot
  must hold; a runtime rejects an image for another topology at load and a smaller buffer at
  launch.
- Device functions run on the standalone `furiosa-opt-rt` runtime instead of the vendored device
  runtime. Each NPU boots a signed bootloader and the runtime's own firmware, so a launch no longer
  crosses a runtime process; a launch from an idle device takes tens of microseconds.
  `furiosa-opt-rt` is a dependency of `furiosa-opt-std` on Linux NPU builds. The public runtime
  embeds the vendor-built firmware image; its source is not part of the public distribution.
- Profiling turns on with `FURIOSA_OPT_PROFILE`, not `TUC_PROFILE_LEVEL`; the `span::npu` tracing
  target is unchanged. An invalid level or one the image cannot provide emits a warning and runs
  the function unprofiled instead of panicking.
- The device function image format is ABI 1 of the new runtime: chunked tasks aligned to 256 bytes
  with a 1 MiB chunk limit, and a profile section sized by depth. `cargo furiosa-opt` lowers the
  limit with `FURIOSA_OPT_CHUNK_LIMIT` for tests that need several chunks.
- Primitive scalars no longer implement `DeviceSend`. Pass runtime data through HBM tensors
  and use const generics for compile-time values.
- `Kernel::alloc` is renamed to `alloc_binding`; use `launch` in place of `Kernel::run`.
- `Stride`, `Modulo`, `Resize`, and `Padding` take a mapping type as their factor: replace `N`
  with `Broadcast<N>`. Existing literal and escaped-constant `m!` / `i!` syntax is unchanged.
- `TableLookup` is renamed to `TableLookupCast`; update imports and trait bounds.
  Calls to `fetch_table_lookup()` are unchanged.
- Replace `commit_view::<Element>(dst)` with `commit_view::<_, Element>(dst)` or `commit_view(dst)`.
  Compatible destination slice mappings may now use different padding kinds.
- `Mapping` debug output uses the same mapping notation as `Display`.

### Fixed

- Fixed incorrect rejection of custom broadcasts with padded destination slices.
- Fixed a compilation failure during cycle estimation for some contraction kernels.
- Unsupported scalar conversions report the supported types at the call site.
- Empty or malformed `m!` and `i!` expressions report errors at the macro invocation.

## [v0.7.0]

### Changed

- `launch(function, args)` now returns a `Launch` builder that runs when awaited. Existing
  `launch(function, args).await` calls are unchanged; code that passes the un-awaited value to an
  API requiring `Future` must call `.into_future()`. `DeviceFn` implementations generated by
  `#[device]` also support `launch(function, args).output(&mut output).await`, which binds existing
  output HBM in NPU builds instead of allocating new output buffers for each launch. Manual
  `DeviceFn` implementations keep working through the default allocate-and-assign implementation.
- `vector_intra_slice_reduce` is no longer available in pair mode, before or after the `_zip`. The
  reducer takes no group condition, so it cannot fold only the group a `_zip` wrote. The call no
  longer compiles on a zipped tensor, and a stream that went through `vector_intra_slice_unzip` is
  refused when it is compiled.
- `vector_intra_slice_reduce` checks the accumulator slots it needs. The non-reduce `Time` positions
  inner to the outermost reduced axis each hold a live accumulator, and the reducer has 8; a mapping
  that asks for more is refused with the count it asked for. This is the bound the Time Reducer
  already checked, now shared between the two engines.
- `vector_intra_slice_unzip` bounds the interleaved group it forms. The volume inside the group axis
  becomes the branch group size, and one group waits in the VE register-file cache (1 KiB, 256 32-bit
  lanes) while the other streams in, so a larger group is refused with the volume it asked for. Read
  the group axis further inside the fetch/collect time to shrink it.

### Added

- Generic `#[device]` functions compile. Only a launch fixes their generic arguments, and the
  binary being linked is what knows every launch, so that is where their kernels now compile:
  a `cargo furiosa-opt` build embeds the kernels for each binary's own launches into that
  binary, and a launch finds its kernel in the running binary itself — no kernel files ship
  next to it. This covers every linked shape (a bin, an example, a test harness, and a cdylib
  such as a Python wheel's extension module), and launches of kernels another crate defines.
- `DmTensorView::dm_cluster_swap` swaps two clusters and lowers to EDF, with
  VISA/LIR/EDF regression coverage.
- The Transpose Engine accepts doubled input packing for 8-bit and 16-bit elements. A packet can
  now contribute 16 valid elements per cycle, and vISA lowering emits the corresponding
  `fetch_in_width_shift`; 4-bit and 32-bit doubled packing remain unsupported.
- `fetch_chip_lift`, `fetch_cluster_lift`, and `fetch_slice_lift` move axes that a plain `fetch`
  would traverse in `Time` onto a broadcast slot in the `Chip`, `Cluster`, or `Slice` placement.
  Each destination reads a different offset from its local copy, with no data transfer and no change
  to `OutPacket`. The source region must already be replicated.
- A lift works in either execution context and follows the source view selected at runtime. Slice
  bases combine constant offsets with the source address in that context. Lifted reads support
  custom-broadcast switches and DM, VRF, or TRF outputs.

### Removed

- `DmTensor::to_dm_pcopy` and `DmTensorView::to_dm_view_pcopy` are gone; neither ever compiled past
  MIR. Write the same DM to DM copy as a fetch/commit round trip through the Tensor Unit
  (`begin` -> `fetch` -> `collect` -> `commit_trim` -> `commit` / `commit_view`), or as
  `DmTensor::to_dm` / `DmTensorView::to_dm_view` for a DMA copy.

## [v0.6.0]

### Changed

- The `Emulation` backend type is renamed to `Cpu`: it is not a mode you select but what
  running on the CPU means, and a plain `cargo build`/`cargo test` is that build.

### Removed

- The `typecheck` backend is gone: the `Typecheck` backend type, its `PhantomStorage`, the
  `--cfg backend="typecheck"` world, and `cargo furiosa-opt --backend typecheck`. Its two jobs
  moved to their proper homes: mapping and shape validation of a kernel body is
  `cargo furiosa-opt compile` (the translator verifies every selected kernel statically, and
  catches device constraints phantom execution never could), and value validation is a CPU
  test. The `backend` cfg is now npu-only: a build without the cfg IS the CPU build, so a
  plain `cargo build`/`cargo test` and a proxy-less invocation are the same build, byte for
  byte.
- Every API that took a raw address is gone: `HbmTensor::from_addr`, `TrfTensor::from_addr`,
  `VrfTensor::from_addr`, the `TrfAddress` enum, and the `*_at` variants (`to_dm_at`,
  `to_dm_pcopy_at`, `dma_gather_scaled_at`, `to_trf_at`, `to_vrf_at`, `commit_at`). An address was
  never the caller's to pick: the compiler places a kernel's own tensors, the scheduler assigns the
  register-file regions, and the runtime allocates what the host uploads. Write the address-free
  call instead, and where a device function needs an output, `HbmTensor::new()` (the HBM peer of
  `DmTensor::new()`) takes an allocation from whichever of the two is in charge.
- `f16` is no longer a vISA scalar, and leaves the DMA dtype listing with the rest. RNGD has no
  native arithmetic on it, only a fetch widen and a cast narrow, so a kernel could name the type but
  never compute with it.

### Changed

Breaking changes come first, each with what to write instead.

- `cargo furiosa-opt compile` refuses a filter that names a generic fn, per fn: a generic fn
  has no instantiation to compile on its own. Launch it from a target and build that target
  (`cargo furiosa-opt build`/`test`); `compile` stays the direct artifact tool for concrete fns.

- `furiosa-opt-examples` now holds only kernels that compile end to end, plus a `negative` module of
  fixtures that must be refused. Legal functions the compiler cannot lower to an EDF yet (`matmul`,
  `attention`, `vrf_add`, the value-form `runtime_if`, and the parallel-copy and shuffle transfers)
  moved out of the crate, so an example you find here compiles unless it is under `negative`.

- A VE operand that applies to only some elements is written through `Branched`, which opens at the kind of hardware slot it drives and can drive several: `Branched::imm(guard, 100).imm(other, 200).rf(rest, &vrf)`. `imm` takes the next of a pass's three immediate registers, `rf` its one register-file port, once and last. An unconditional operand is still written bare (`.vector_fxp(op, 16384i32)`), and `VeOperand` is gone as a name a kernel writes.
- `TagFilter` is `TagGuard`, and constrains the execution id bit by bit rather than only by group. Write `TagGuard::all()` for `TagFilter::All` and `TagGuard::group(id)` for `TagFilter::Group { id }`. `TagGuard::matches([BitReq; 4])` and `not_matches` are new, taking one `BitReq` per tag bit: `One`, `Zero` or `Ignore`.
- Guards that admit the same execution ids are now the same value, so comparing guards compares predicates: `matches([Ignore; 4])` is `all()`, and `not_matches` of a pattern constraining bit 3 alone is that `group()`.
- A comparison is `Cmp<D>`, typed by the stream's scalar and carrying its boundary positionally, replacing `InputCmp` and its `InputCmpI32`/`InputCmpF32` halves: `Cmp::Less(0)` in place of `InputCmp::I32(InputCmpI32::Less { boundary: 0 })`. `TagMode` is `TagMode<D>` to match.
- `TagMode::ValidCount` and `TagMode::Vrf` are withheld. Neither ran on the host, and `ValidCount` compiled for the device, so a kernel naming it failed only once it ran.
- A guard that could never fire is refused instead of compiled: `not_matches([Ignore; 4])`, which no execution id satisfies, and any slot after an unconditional one, which already claims every element left over.
- One `Cast` no longer stands for four hardware conversion sets. `Cast` is the host-side functional model, and each stage names its own set: `FetchCast` for the Fetch Adapter, `CastEngineCast` for the Cast Engine, `CommitCast` for the Commit Adapter. `commit_cast` used to take anything with a `Cast` impl while the commit unit performs exactly `f32 -> bf16`.
- `commit_cast` and `commit_cast_relu` are two methods, and the `Activation` argument they shared is gone. The hardware has no mode to select, so the choice is the method name rather than a value the compiler must const-evaluate.
- `ContractionCast` is now the seven operand types the multiplier actually accepts: `i4`, `i5`, `i8`, `i9`, `f8e4m3`, `f8e5m2`, `bf16`. `i16`, `u8`, `i32` and `f32` are gone from it; route those through the Vector Engine's Intra-Slice Reduce. The accumulation width moved to its own `ContractionAccumulator` (`i32`, `f32`). On a stream of an unsupported type the contraction method is not offered at all, rather than compiling and failing later.
- A DM `reshape` must preserve its `Element` partition, and an HBM `reshape` its whole size. `reshape` relabels axes over an unchanged buffer, and a resize used to slip through under the same name. Where you meant to change an extent, write `pad` / `unpad` or `tile`.
- A vector stash is read at the scalar and the way it was written. Reinterpret before the write if you want another scalar, and cross-way stash still needs a buffering split. In pair mode a stash is a compile error rather than a run-time panic under `emulation`.
- `dma_tails` reports the largest burst the DMA can actually issue. A packed sub-byte transfer used to come back with a tail of 8 elements where 128 move in one burst.
- A `SwitchConfig` that broadcasts one part of a slice while walking an axis in another compiles, where it used to be refused as a whole. A configuration that is still wrong now names the axis at fault instead of failing as one opaque mapping.
- An unscaled gather refuses an index tensor larger than the hardware allows, instead of lowering something the engine cannot run. The two ways out are in the examples: switch to the scaled gather, or split the index with a loop into smaller unscaled gathers.
- The book is one path for a kernel author: Quick Start is a thin index over Setup and Tooling, Tensor and Contraction, Kernel Design, and Kernel Validation, and the tutorial material lives beside the reference chapter it belongs to.

### Added

- `pad` and `unpad` views, the extent re-declaration a tile could not express: the same cells, declared at a wider or narrower extent, on the DM and HBM views alike. Padding an axis boundary is a re-declaration and is allowed; padding an inner digit of a split axis is not, and narrowing is `tile`'s direction rather than a silent drop.
- `vector_reinterpret::<D2>()` reads the VE's 32-bit stream as another scalar, bit for bit: `1.0f32` becomes `0x3f80_0000`, not `1`. It costs no hardware, so it goes anywhere in a chain and keeps the stage, `Way`, filter context and stash typestate, on `VectorTensor` and `VectorTensorPair` both. The use is f32 bit manipulation, since shift and the Fxp cluster take only `i32`.
- Mapping cells are public. `Cell` says what a position holds, a live index, a padding kind, or out of bounds, and `CellExt` reads them off a mapping.
- All four baked table-lookup conversions work: `f4e2m1` to `f8e4m3` or `f8e5m2`, and `f8e4m3` to `bf16` or `f8e5m2` to `f32`. Two of the four used to fail to compile.
- `FetchCast` gains `i16 -> i32` and `f32 -> bf16`.
- `Tensor::contraction_prewidened`, for writing a host answer key whose operands are already at the accumulator width. `Tensor::contraction` still takes operand-width input and accumulates at `ContractionCast::Output`.
- `FURIOSA_VISIBLE_CHIPS` (comma-separated chip ids) restricts which chips a process will acquire, so two runs can pin disjoint chips instead of racing for the lowest free one. Unset or empty keeps every exposed chip a candidate.

### Fixed

- A conditional operand's slots fire in the order they are written: an element takes the first slot whose guard it satisfies, so a trailing `TagGuard::all()` is the pass's `else`. Software execution had applied every matching slot in turn, disagreeing with the device.
- Unsupported shapes are refused against the kernel's own span instead of panicking inside the compiler: a `TagMode::AxisToggle` pass, a stash read guarded on the group bit alone, and chaining more ops than a VE cluster holds.
- A tiled view built on the host arrived at the NPU as tile 0. `tile` recorded its offset in the view's mapping only, and the Npu backend reads the address, so every host-side tile named the base tensor. The offset now rides the address, and it may be a run-time value, which is what a per-token embedding lookup needs. `emulation` was never affected.
- An HBM view tile naming an inner digit of an axis windowed the whole axis instead. Tiling an `m![H]` argument with `m![H % 120]` dropped the outer repetition from the view, so the tile read one window spanning all of `H` rather than the digit it named. The window now falls where the tile says, on the `to_hbm_view` write path as well as the read.
- `HbmTensor::reshape` freed the device allocation it was supposed to keep alive, so the handle it returned could name freed HBM.
- A kernel argument typed `f4e2m1` or `i4` panicked with `size_in_bytes of f4e2m1 should not be used` while loading its EDF, before any tensor was uploaded. The width travels in bits, and a 4-bit tensor keeps its packed size on the device.
- An `i4` by `i4` contraction failed to compile to EDF with `unsupported types (input: ..., rf: ...)`. A TRF holds `i4` weights promoted to `i5`, and that promotion was left out of the loads the compiler accepted, so no int4 weight contraction reached the device.
- A kernel that scatters into an HBM tensor and then reads it back observed the pre-scatter contents: the read was scheduled before the scatter.
- A stash write placed after a `vector_reinterpret` silently moved to the branch stage and stashed the pass input, so `|x| + |x|` gave `0.0` on negative input.
- `VectorTensorPair::vector_logic` had no vISA translation and died with `Unknown primitive`.
- An operand write to a cluster with no VRF write port, the concat layer for one, was silently moved to another stage instead of being refused.
- The host model of `bf16` matches the hardware: RNGD has no subnormal in `f32` or `bf16` and canonicalizes NaN, where the host did plain IEEE. An answer key can now carry subnormals and NaN payloads and still match the device bit for bit.

### Known issues

- A stash read guarded on the group bit alone does not lower. A cached read needs two things the compiler keeps apart -- which elements the operand applies to, and which group wrote the slice being read -- and a group-shaped guard cannot be told from a zip's read. Constrain another bit as well, or drop the guard.
- `TagMode::AxisToggle` does not lower. `vector_intra_slice_unzip()` is the supported route to a group split.
- A DMA cannot place a tile whose padded axis is an inner digit of a split. The reduced case is pinned in the examples as `mre/dma_padded_inner_digit`.
- An inner-digit tile is supported on an axis the HBM argument names directly. A tile reaching into an axis nested under another is still refused at compile time.

## [v0.5.1]

### Changed

- `compile` names the filter that excluded the kernels it skipped, and says nothing when none was given.

### Fixed

- `cargo-furiosa-opt --version` reported the compiler crate's own version instead of the release it shipped in.

## [v0.5.0]

### Changed
Breaking changes come first, each with what to write instead.

- Transfers no longer take an address. Call `to_hbm` and `to_dm` without one, and reach for `to_hbm_at` or `to_dm_at` only when the address matters. Build a DM tensor with `DmTensor::new` in place of `DmTensor::from_addr`. The runtime allocator places what `to_hbm` produces.
- Host buffers convert through `from_vec` and `into_vec`, replacing `from_buf` and `into_buf`.
- `Tensor::reshape` consumes the tensor it reshapes, on owned tensors and on views alike, and a size mismatch now fails to compile instead of at run time.
- Reading a vector stash twice no longer compiles. The operand type carries the read-once rule that was previously a convention.
- `furiosa-mapping`: `replace_padding` is gone. Write `padding(_, Top)` for the same result.
- A dense contraction no longer materializes the broadcast of its operands, which dominated wide-output GEMM on the host. Output is byte for byte what it was.
- Host to HBM and HBM to host transfers on the NPU backend go through the DMA heap without a staging copy.
- A binary built for `backend="npu"` carries its compiled kernels, so it runs on a machine that has no compiler installed.
- The vendored device runtime moves to a revision whose `furiosa_kernel_run` and `furiosa_profiled_run` take the runtime by mutable pointer.
- A vISA scalar constant carries its domain, integer or float, instead of one shared representation.
- `tracing-subscriber` is taken with the `fmt`, `std`, `env-filter` and `json` features.
- `x86_64-unknown-linux-gnu` is the only host the published artifacts cover; the README says so and points macOS at a container.

### Added
- A kernel can return several HBM tensors as a tuple, in the order it returns them.
- Profiling a run on the device. Install a `tracing` subscriber on the `span::npu` target and each launch reports its spans with their cycle windows. Recording is off until `TUC_PROFILE_LEVEL` names `info` or higher, so a subscriber alone sees nothing. `furiosa-opt-examples` has a minimal example.
- Gathering and scattering DRAM rows through an index tensor: `dma_gather_scaled`, `dma_gather_unscaled`, and `dma_scatter`, with the `dma_tails` mapping primitive to describe the burst packet's tail axis.
- Filling a DM tensor view with a typed constant: `memset(value)`.
- Baked table lookup as a fetch adapter, `fetch_table_lookup`, covering paired nibbles and a non-paired `f8e4m3` to `bf16` table, plus `fetch_zero_point_sub` for zero-point subtraction on fetch.
- Device scalar types `i5`, `i9`, and `f8e5m2`. A 4-bit tensor packs two codes per byte.
- A tile offset can be an expression, such as `tile(i * 2)`.
- Engine configurations report what is wrong before a run rather than producing a bad result. `furiosa-opt-lower` publishes the verifications, and the switch engine checks a named `SwitchConfig` and its custom-broadcast snoop bitmap through a structured `SwitchError`.
- The `emulation` backend runs clip, float, floating-point divide, and local reduce vector nodes, which it used to reject.
- The book has an appendix on the `cargo furiosa-opt` CLI.
- A runtime `if` over a non-unrolled loop index, branching on any comparison of runtime scalars. The statement form, where each arm writes its own output, compiles through to EDF; a value `if` that merges a tensor lowers through vISA and runs under `emulation`, but the scheduler cannot lower the merge yet, so it stops at the vISA stage. `furiosa-opt-examples` covers both shapes.
- A kernel per supported chip and PE topology, so a device config wired wrong shows up as a layout mismatch rather than a bad result.

### Removed
- The `simulation` backend and its `MathStorage` interpreter. `emulation` replaces it and is what a plain `cargo build` or `cargo test` now uses.

### Fixed
- A `tile` start offset on the fetch path counted bytes instead of elements, so a `bf16` tile that asked for element 16 landed on element 8; it now counts elements, as the commit side and the DMA path always did, and the `commit_view_tile` example guards it.
- A tensor that a nested loop body read or aliased from an enclosing scope produced a wrong result; it now lowers as written.
- A write through an `HbmTensorViewMut` covering a whole parameter never reached the caller's tensor; it now lands in place.
- A valid Time Reducer fold with a `Sequential` accumulator was rejected for exceeding the accumulator buffer; the bound now counts only the axis each mode pads, and the error spells out the product it checked.
- A device call the compiler could not translate, a generic `#[device]` entrypoint, and a scalar cast it could not evaluate each surfaced as an internal compiler error; they now report what is wrong.
- A process could not start while chip 0 was busy, even with every other chip idle; it now takes the first free NPU among the chips the host exposes.
- An indirect DMA rejected a multidimensional `validlen`.
- A DSL tactic context was not materialized on a single-chip device.
- The scheduler allocated provenance tensors statically, spending memory nothing read.
- A scalar DRAM to SRAM bias transfer is staged as an aligned single-cell tail, which the DMA engine accepts.

## [v0.4.0]

### Changed
- HBM, DM, and TU tensors now carry an optional address; explicit-address transfers moved to dedicated `*_at` methods (`to_trf_at`, `to_vrf_at`, `to_dm_at`, `to_hbm_at`, `to_dm_pcopy_at`, `commit_at`).

### Added
- `furiosa-mapping`: escaped constant numbers in `m!` and `i!`.

### Fixed
- Fixed secure boot support.

## [v0.3.0]

### Added
- Added `simulation` and `typecheck` backends.

### Changed
- Revised some APIs of virtual ISA.
- `Tensor::reshape` reworked as a `RawTensor` primitive in `furiosa-visa-std`.

### Fixed
- Fixed the binary path to download in `cargo-furiosa-opt`.

## [v0.2.0] - Initial release
