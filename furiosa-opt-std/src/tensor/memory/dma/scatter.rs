//! Builds deferred DRAM scatters by declaring the indexed axis, payload, and index domain.
//!
//! A `ScatterPlan` carries its stage in a type parameter, the same shape as [`super::gather`].
//! Each block below lists every outgoing edge from that stage. The set is normative: it must equal
//! the `ScatterPlan<.., Stage, ..>` impl targets below.
//!
//! # Stage graph
//!
//! ```text
//! DramTensorViewMut
//!     └── scatter::<IndexedAxis, Payload>  →  AwaitingIndex
//!
//! AwaitingIndex
//!     ├── by_dram_byte_offsets::<Domain>   →  WithByteOffsets   (index in DRAM)
//!     ├── by_spm_byte_offsets::<Domain>    →  WithSpmIndex      (index in SPM)
//!     └── by_spm_positions::<Domain>       →  WithSpmIndex      (index in SPM)
//!
//! WithByteOffsets, WithSpmIndex            (every IndexedScatter stage)
//!     ├── from_dm                          →  runs the scatter, consuming the DM tensor
//!     └── from_dm_view                     →  runs the scatter from a DM view
//! ```
//!
//! `AwaitingIndex` is [`super::gather`]'s: an index is supplied once, and nothing returns
//! to that stage.
//! A scatter has no prefix step. It reads DM and writes DRAM, and takes no DM destination, so
//! [`super::layout`]'s DM write rule does not apply to it.

use super::indirect::{
    AwaitingIndex, IndexSource, IndexTensor, dm_mapping, dram_index, dram_mapping, index_unit, spm_index, spm_kind,
    spm_mapping,
};
use std::marker::PhantomData;

use furiosa_mapping::*;
use furiosa_opt_macro::primitive;

use crate::backend::Backend;
use crate::context::*;
use crate::scalar::*;
use crate::tensor::*;

use crate::tensor::memory::*;
use furiosa_opt_common_ir::DmMapping;
use furiosa_opt_lower::{
    IndexKind, IndexMapping, ScatterPayload, SpmIndexKind, scatter_payload, validate_index_chip,
    validate_scatter_payload, validate_scatter_updates,
};
use std::num::NonZeroUsize;

/// A deferred scatter whose `Stage` determines whether an index is available.
#[primitive(ScatterPlan)]
#[derive(Debug)]
pub struct ScatterPlan<
    'd,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    Stage,
    B: Backend = CurrentBackend,
> where
    Stage: ScatterStage<B>,
{
    /// Written by device DMA alone, so it need not span every chip.
    destination: DramTensorViewMut<'d, D, Chip, DstElement, B, SomeChips>,
    /// The destination payload and indexed-axis stride.
    payload: ScatterPayload,
    index: Stage::Index<'d>,
    _marker: PhantomData<(IndexedAxis, Payload)>,
}

/// Values available at each scatter stage.
#[doc(hidden)]
pub trait ScatterStage<B: Backend> {
    /// The index tensor this stage reads for `'l`, or `()` before one is supplied.
    type Index<'l>;
}

/// A stage with an index, ready to run over `Domain`.
#[doc(hidden)]
pub trait IndexedScatter<B: Backend>: ScatterStage<B> {
    /// The index domain, which determines how updates are grouped.
    type Domain: M;

    /// Checks that `updates` supply `payload` once per entry of this stage's index, which holds
    /// `kind`.
    fn validate_updates(kind: IndexKind, updates: &DmMapping, payload: &Mapping);
}

/// An SPM index over `Domain` (see `IndexMapping::domain`), holding positions or byte offsets.
#[doc(hidden)]
#[derive(Debug)]
pub struct WithSpmIndex<IdxD: IndirectIndexScalar, IdxChip, IdxCluster, IdxPe, IdxElement, Domain>(
    PhantomData<(IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, Domain)>,
);

/// Byte offsets held in DRAM; the index's own mapping is the domain.
#[doc(hidden)]
#[derive(Debug)]
pub struct WithByteOffsets<IdxD: IndexByteOffsetScalar, IdxChip, Domain>(PhantomData<(IdxD, IdxChip, Domain)>);

impl<B: Backend> ScatterStage<B> for AwaitingIndex {
    type Index<'l> = ();
}

impl<IdxD: IndirectIndexScalar, IdxChip: M, IdxCluster: M, IdxPe: M, IdxElement: M, Domain: M, B: Backend>
    ScatterStage<B> for WithSpmIndex<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, Domain>
{
    type Index<'l> = IndexTensor<Tensor<IdxD, Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, B>>;
}

impl<IdxD: IndexByteOffsetScalar, IdxChip: M, Domain: M, B: Backend> ScatterStage<B>
    for WithByteOffsets<IdxD, IdxChip, Domain>
{
    type Index<'l> = IndexTensor<DramTensorView<'l, IdxD, IdxChip, Domain, B>>;
}

impl<IdxD: IndirectIndexScalar, IdxChip: M, IdxCluster: M, IdxPe: M, IdxElement: M, Domain: M, B: Backend>
    IndexedScatter<B> for WithSpmIndex<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, Domain>
{
    type Domain = Domain;

    fn validate_updates(kind: IndexKind, updates: &DmMapping, payload: &Mapping) {
        let index = spm_mapping::<IdxChip, IdxCluster, IdxPe, IdxElement>();
        validate_scatter_updates(updates, payload, IndexMapping::spm(spm_kind(kind), &index))
            .unwrap_or_else(|error| panic!("{error}"));
    }
}

impl<IdxD: IndexByteOffsetScalar, IdxChip: M, Domain: M, B: Backend> IndexedScatter<B>
    for WithByteOffsets<IdxD, IdxChip, Domain>
{
    type Domain = Domain;

    fn validate_updates(kind: IndexKind, updates: &DmMapping, payload: &Mapping) {
        assert_eq!(kind, IndexKind::DramByteOffsets, "a DRAM index holds byte offsets");
        let index = dram_mapping::<IdxChip, Domain>();
        validate_scatter_updates(updates, payload, IndexMapping::DramByteOffsets(&index))
            .unwrap_or_else(|error| panic!("{error}"));
    }
}

impl<D: MaterializableScalar, Chip: M, DstElement: M, B: Backend> DramTensor<D, Chip, DstElement, B> {
    /// Starts a scatter through `IndexedAxis`, writing `Payload` per index entry.
    /// `Payload` describes one update entry, including padding. Takes the whole tensor: today's
    /// lowering writes from the start of it, a limit that a DMA from a tile's start can lift.
    #[primitive(DramTensor::scatter)]
    pub fn scatter<IndexedAxis: M, Payload: M>(
        &mut self,
    ) -> ScatterPlan<'_, D, Chip, DstElement, IndexedAxis, Payload, AwaitingIndex, B> {
        let payload = scatter_payload(&DstElement::to_value(), &IndexedAxis::to_value())
            .unwrap_or_else(|error| panic!("{error}"));
        validate_scatter_payload(&Payload::to_value(), &payload).unwrap_or_else(|error| panic!("{error}"));
        ScatterPlan {
            destination: DramTensorViewMut {
                inner: self.view_mut().inner,
                chips: PhantomData,
            },
            payload,
            index: (),
            _marker: PhantomData,
        }
    }
}

impl<'d, D: Scalar, Chip: M, DstElement: M, IndexedAxis: M, Payload: M, Domain: M, Source, Stage, B: Backend>
    ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Stage, B>
where
    Stage: IndexedScatter<B, Domain = Domain, Index<'d> = IndexTensor<Source>>,
    Source: IndexSource<B>,
{
    /// Runs the scatter, consuming the DM tensor it takes the values from.
    #[primitive(ScatterPlan::from_dm)]
    pub fn from_dm<Cluster: M, Slice: M, Element: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        updates: DmTensor<D, Chip, Cluster, Slice, Element, B>,
    ) where
        D: MaterializableScalar,
    {
        self.from_dm_view(dma, updates.view());
    }

    /// Runs the scatter from a DM view, checking that it supplies `Payload` once per domain entry.
    #[primitive(ScatterPlan::from_dm_view)]
    pub fn from_dm_view<'u, Cluster: M, Slice: M, Element: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        updates: DmTensorView<'u, D, Chip, Cluster, Slice, Element, B>,
    ) where
        D: MaterializableScalar,
    {
        let declared_payload = Payload::to_value();
        Stage::validate_updates(
            self.index.kind,
            &dm_mapping::<Chip, Cluster, Slice, Element>(),
            &declared_payload,
        );

        let unit = index_unit(self.index.kind, indexed_axis_stride::<D>(&self.payload));
        let updates = updates.inner.read();
        let index = self.index.tensor.read(dma);
        self.destination.write(dma, |mut destination| {
            let mut output = destination.read();
            updates.scatter::<Domain, IndexedAxis, _, _, _>(&mut output, &index, &Chip::to_value(), unit);
            destination.transpose(output.view(), false);
        });
    }
}

/// Adds SPM positions to a scatter, inferring placement from the index tensor.
#[doc(hidden)]
pub trait ScatterSpmPositions<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxD: IndexPositionScalar,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
>
{
    /// Supplies unscaled positions over `Domain`: the named cluster axes followed by the list.
    /// A cluster placement holding one copy, broadcast or padded, does not join `Domain`.
    ///
    /// The index holds `i8`, `u8`, `i16`, `u16`, `i32` or `u32`, at that type's size in SPM. An `i8`
    /// names 128 rows, a `u8` 256, an `i16` 32,768 and a `u16` 65,536, and the rows must start
    /// within 4 GiB. No position may be negative: the device checks every `i8` or `i16` entry and
    /// stops on a negative one, but does not check an `i32`.
    #[furiosa_opt::primitive = "ScatterPlan::by_spm_positions"]
    fn by_spm_positions<Domain: M>(
        self,
        indices: &'i SpmTensor<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithSpmIndex<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, Domain>,
        B,
    >;
}

impl<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxD: IndexPositionScalar,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
>
    ScatterSpmPositions<
        'd,
        'i,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        IdxD,
        IdxChip,
        IdxCluster,
        IdxPe,
        IdxElement,
        B,
    > for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, AwaitingIndex, B>
{
    #[furiosa_opt::primitive = "ScatterPlan::by_spm_positions"]
    fn by_spm_positions<Domain: M>(
        self,
        indices: &'i SpmTensor<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithSpmIndex<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, Domain>,
        B,
    > {
        ScatterPlan {
            destination: self.destination,
            payload: self.payload,
            index: spm_index::<Chip, _, _, _, _, _, Domain, _>(indices, SpmIndexKind::Positions),
            _marker: PhantomData,
        }
    }
}

/// Adds byte offsets held in DRAM to a scatter.
#[doc(hidden)]
pub trait ScatterDramByteOffsets<
    'd,
    'i: 'd,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxD: IndexByteOffsetScalar,
    IdxChip: M,
    B: Backend,
>
{
    /// Supplies byte offsets into the destination, with `Domain` inferred from the index mapping.
    /// The index chip mapping must match the destination's or broadcast across it.
    ///
    /// The index holds `i32` or `u32`, and the DMA reads each offset as a `u32`, up to 4 GiB. An
    /// `i32` offset must not be negative: the device does not check, and reads it as 2 GiB or more.
    /// `by_spm_positions` takes narrower integers.
    #[furiosa_opt::primitive = "ScatterPlan::by_dram_byte_offsets"]
    fn by_dram_byte_offsets<Domain: M>(
        self,
        offsets: DramTensorView<'i, IdxD, IdxChip, Domain, B>,
    ) -> ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, WithByteOffsets<IdxD, IdxChip, Domain>, B>;
}

impl<
    'd,
    'i: 'd,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxD: IndexByteOffsetScalar,
    IdxChip: M,
    B: Backend,
> ScatterDramByteOffsets<'d, 'i, D, Chip, DstElement, IndexedAxis, Payload, IdxD, IdxChip, B>
    for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, AwaitingIndex, B>
{
    #[furiosa_opt::primitive = "ScatterPlan::by_dram_byte_offsets"]
    fn by_dram_byte_offsets<Domain: M>(
        self,
        offsets: DramTensorView<'i, IdxD, IdxChip, Domain, B>,
    ) -> ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, WithByteOffsets<IdxD, IdxChip, Domain>, B> {
        validate_index_chip(&IdxChip::to_value(), &Chip::to_value()).unwrap_or_else(|error| panic!("{error}"));
        ScatterPlan {
            destination: self.destination,
            payload: self.payload,
            index: dram_index::<IdxChip, Domain, _>(offsets),
            _marker: PhantomData,
        }
    }
}

/// Adds byte offsets held in SPM to a scatter.
#[doc(hidden)]
pub trait ScatterSpmByteOffsets<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxD: IndexByteOffsetScalar,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
>
{
    /// Supplies byte offsets into the destination over `Domain`: the named cluster and PE axes
    /// followed by the list.
    ///
    /// The index holds `i32` or `u32`, and the DMA reads each offset as a `u32`, up to 4 GiB. An
    /// `i32` offset must not be negative: the device does not check, and reads it as 2 GiB or more.
    /// `by_spm_positions` takes narrower integers.
    #[furiosa_opt::primitive = "ScatterPlan::by_spm_byte_offsets"]
    fn by_spm_byte_offsets<Domain: M>(
        self,
        offsets: &'i SpmTensor<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithSpmIndex<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, Domain>,
        B,
    >;
}

impl<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxD: IndexByteOffsetScalar,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
>
    ScatterSpmByteOffsets<
        'd,
        'i,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        IdxD,
        IdxChip,
        IdxCluster,
        IdxPe,
        IdxElement,
        B,
    > for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, AwaitingIndex, B>
{
    #[furiosa_opt::primitive = "ScatterPlan::by_spm_byte_offsets"]
    fn by_spm_byte_offsets<Domain: M>(
        self,
        offsets: &'i SpmTensor<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithSpmIndex<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, Domain>,
        B,
    > {
        ScatterPlan {
            destination: self.destination,
            payload: self.payload,
            index: spm_index::<Chip, _, _, _, _, _, Domain, _>(offsets, SpmIndexKind::ByteOffsets),
            _marker: PhantomData,
        }
    }
}

/// The byte stride between indexed-axis positions in the destination.
fn indexed_axis_stride<D: Scalar>(payload: &ScatterPayload) -> NonZeroUsize {
    let stride = payload
        .indexed_axis_stride_bytes(D::BITS)
        .unwrap_or_else(|error| panic!("{error}"));
    NonZeroUsize::new(stride).expect("a destination stride spans at least one byte")
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::backend::{Allocation, Cpu};
    use crate::runtime::{Device, Topology};

    /// A deferred scatter reads aliased DRAM indices when its DMA executes.
    #[test]
    fn scatters_current_indices() {
        axes![W = 256, V = 2, K = 128];
        let mut device = Device::<Cpu>::new(Topology { chips: 1, pes: 8 }).unwrap();
        let mut table = DramTensor::<i32, m![1], m![W, V], Cpu>::from_value(
            &device.tdma,
            &Tensor::from_vec(std::iter::repeat_n(-1, W::SIZE * V::SIZE)),
        );
        let index = DramTensor::<i32, m![1], m![K], Cpu>::from_value(
            &device.tdma,
            &Tensor::from_vec(std::iter::repeat_n(0, K::SIZE)),
        );
        let mut alias =
            DramTensor::<i32, m![1], m![K], Cpu>::try_from(crate::DramBuffer(index.buffer.alias(..).unwrap())).unwrap();
        let updates = DmTensor::<i32, m![1], m![1], m![K / 2], m![K % 2, V], Cpu>::from_parts(Tensor::from_vec(0..256));
        let plan = table
            .scatter::<m![W], m![V]>()
            .by_dram_byte_offsets::<m![K]>(index.view());
        alias.store(&device.tdma, &Tensor::from_vec((1..=128).map(|row| row * 8)));

        plan.from_dm(&mut device.tdma, updates);

        let mut expected = vec![-1; W::SIZE * V::SIZE];
        expected[2..258].copy_from_slice(&(0..256).collect::<Vec<_>>());
        assert_eq!(table.load().into_vec(), expected);
    }
}
