//! What a gather and a scatter share: the index they read, and the mappings their tensor types
//! give it.

use furiosa_mapping::*;
use furiosa_opt_common_ir::{DmMapping, DramMapping, SpmMapping};
use furiosa_opt_lower::{IndexKind, IndexMapping, SpmIndexKind, validate_index_chip};
use std::num::NonZeroUsize;

use crate::backend::Backend;
use crate::backend::indirect::IndexUnit;
use crate::context::*;
use crate::scalar::{IndexByteOffsetScalar, IndirectIndexScalar};
use crate::tensor::memory::*;
use crate::tensor::*;

/// The payload is settled and no index has been supplied.
#[doc(hidden)]
#[derive(Debug)]
pub struct AwaitingIndex;

/// A gather or scatter index tensor, with what it holds; its type says where it sits.
#[derive(Debug)]
pub struct IndexTensor<T> {
    pub(super) tensor: T,
    pub(super) kind: IndexKind,
}

/// An index tensor that is read when the DMA using it executes.
#[doc(hidden)]
pub trait IndexSource<B: Backend> {
    /// The element type of the index values.
    type D: IndirectIndexScalar;
    /// The mapping of the index values.
    type Axes: M;

    /// Reads the index, from DRAM when it lives there.
    fn read(&self, dma: &DmaContext<{ Dma::Tensor }, B>) -> Tensor<Self::D, Self::Axes, B>;
}

impl<IdxD: IndirectIndexScalar, Axes: M, B: Backend> IndexSource<B> for Tensor<IdxD, Axes, B> {
    type D = IdxD;
    type Axes = Axes;

    fn read(&self, _: &DmaContext<{ Dma::Tensor }, B>) -> Tensor<IdxD, Axes, B> {
        self.clone()
    }
}

impl<IdxD: IndexByteOffsetScalar, Chip: M, Element: M, B: Backend> IndexSource<B>
    for DramTensorView<'_, IdxD, Chip, Element, B>
{
    type D = IdxD;
    type Axes = Pair<Chip, Element>;

    fn read(&self, dma: &DmaContext<{ Dma::Tensor }, B>) -> Tensor<IdxD, Pair<Chip, Element>, B> {
        DramTensorView::read(self, dma, |view| view.read())
    }
}

/// The mapping of a DM tensor of these types.
pub(super) fn dm_mapping<Chip: M, Cluster: M, Slice: M, Element: M>() -> DmMapping {
    DmMapping {
        chip: Chip::to_value(),
        cluster: Cluster::to_value(),
        slice: Slice::to_value(),
        element: Element::to_value(),
    }
}

/// A DRAM byte-offset index over `Domain`, its element mapping.
pub(super) fn dram_index<IdxChip: M, Domain: M, T>(tensor: T) -> IndexTensor<T> {
    let index = dram_mapping::<IdxChip, Domain>();
    ensure_domain::<Domain>(IndexMapping::DramByteOffsets(&index));
    IndexTensor {
        tensor,
        kind: IndexKind::DramByteOffsets,
    }
}

/// An SPM index over `Domain`, of the kind `kind` names, for a table on `Chip`.
pub(super) fn spm_index<
    Chip: M,
    IdxD: IndirectIndexScalar,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    Domain: M,
    B: Backend,
>(
    index: &SpmTensor<IdxD, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    kind: SpmIndexKind,
) -> IndexTensor<Tensor<IdxD, Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, B>> {
    validate_index_chip(&IdxChip::to_value(), &Chip::to_value()).unwrap_or_else(|error| panic!("{error}"));
    ensure_domain::<Domain>(IndexMapping::spm(
        kind,
        &spm_mapping::<IdxChip, IdxCluster, IdxPe, IdxElement>(),
    ));
    IndexTensor {
        tensor: index.inner.clone(),
        kind: IndexKind::Spm(kind),
    }
}

/// The SPM kind of an index this crate placed in SPM.
pub(super) fn spm_kind(kind: IndexKind) -> SpmIndexKind {
    let IndexKind::Spm(kind) = kind else {
        panic!("an SPM index holds an SPM kind, not {kind:?}");
    };
    kind
}

/// Checks that `index` carries `Domain`.
fn ensure_domain<Domain: M>(index: IndexMapping<'_>) {
    let domain = index.domain().unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        domain,
        Domain::to_value().normalize(),
        "the domain must be the one the index carries"
    );
}

/// The mapping of a DRAM tensor of these types.
pub(super) fn dram_mapping<IdxChip: M, Element: M>() -> DramMapping {
    DramMapping {
        chip: IdxChip::to_value(),
        element: Element::to_value(),
    }
}

/// The mapping of an SPM tensor of these types.
pub(super) fn spm_mapping<IdxChip: M, IdxCluster: M, IdxPe: M, IdxElement: M>() -> SpmMapping {
    SpmMapping {
        chip: IdxChip::to_value(),
        cluster: IdxCluster::to_value(),
        pe: IdxPe::to_value(),
        element: IdxElement::to_value(),
    }
}

/// What an index entry counts: positions for SPM positions, steps of `stride` bytes otherwise.
pub(super) fn index_unit(kind: IndexKind, stride: NonZeroUsize) -> IndexUnit {
    match kind {
        IndexKind::Spm(SpmIndexKind::Positions) => IndexUnit::Positions,
        IndexKind::DramByteOffsets | IndexKind::Spm(SpmIndexKind::ByteOffsets) => IndexUnit::Bytes(stride),
    }
}
