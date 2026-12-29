//! How a stream enters its operators, and how many of its lanes they take.

use furiosa_mapping::*;

use super::super::{
    ScaleOperand, VeTensorShape, VectorBranchTensor, VectorInitTensor, VectorInterSliceReduceTensor,
    VectorNarrowTensor, VectorTensor, VectorWidenTensor,
};
use crate::context::Tu;
use crate::engine::vector::branch::{Cmp, TagMode};
use crate::engine::vector::scalar::VeScalar;
use crate::engine::vector::stage::markers::VeOrder::{InterFirst, IntraFirst};
use crate::engine::vector::stage::markers::Way::{Way4, Way8};
use crate::engine::vector::stage::markers::{self as stage, CanTransitionTo, VeOrder, Way};
use crate::engine::vector::stash_slot::{Fresh, Occupied, StashState};
use crate::scalar::i4;
use crate::tensor::memory::VrfTensor;

impl<'l, const T: Tu, D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorInitTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet>
{
    /// The stream under no tag.
    pub fn plain(self) -> VectorBranchTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Fresh, { IntraFirst }> {
        self.vector_intra_slice_tag(TagMode::Zero)
    }

    /// Each value tagged by which of the four `comparisons` it passes, for guarded operands.
    pub fn compared(
        self,
        comparisons: [Cmp<D>; 4],
    ) -> VectorBranchTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Fresh, { IntraFirst }> {
        self.vector_intra_slice_tag(TagMode::Comparison(comparisons))
    }

    /// Each value under the tag that `tags` holds at its place.
    pub fn tagged<Element: M>(
        self,
        tags: &VrfTensor<i4, Chip, Cluster, Slice, Element>,
    ) -> VectorBranchTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Fresh, { IntraFirst }> {
        self.vector_tagged(tags)
    }
}

impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorInitTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet>
{
    /// Every value times `factor`, on the unit that otherwise combines slices.
    pub fn scale(
        self,
        factor: f32,
    ) -> VectorInterSliceReduceTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, { InterFirst }> {
        self.vector_scale(factor)
    }
}

/// Constant factors before a pass's other operators, on the unit that otherwise combines slices.
impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorBranchTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Fresh, { IntraFirst }>
{
    /// Every value times `factor`, or those that its [`Branched`](crate::prelude::Branched) guard
    /// matches.
    pub fn scale<By>(
        self,
        factor: By,
    ) -> VectorInterSliceReduceTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, { IntraFirst }>
    where
        By: ScaleOperand<VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
    {
        self.vector_scale(factor)
    }
}

/// Operators after the slices are combined.
impl<'l, const T: Tu, D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorInterSliceReduceTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, { InterFirst }>
{
    /// The stream under no tag.
    pub fn plain(self) -> VectorBranchTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Fresh, { InterFirst }> {
        self.vector_intra_slice_tag(TagMode::Zero)
    }

    /// Each value tagged by which of the four `comparisons` it passes, for guarded operands.
    /// The compiler refuses it after [`scale`](VectorInitTensor::scale).
    pub fn compared(
        self,
        comparisons: [Cmp<D>; 4],
    ) -> VectorBranchTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Fresh, { InterFirst }> {
        self.vector_intra_slice_tag(TagMode::Comparison(comparisons))
    }
}

impl<
    'l,
    const T: Tu,
    S: stage::Stage + CanTransitionTo<stage::Narrow>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, { Way8 }>
{
    /// Every packet in two halves, one after the other.
    pub fn narrow(
        self,
    ) -> VectorNarrowTensor<
        'l,
        T,
        D,
        Chip,
        Cluster,
        Slice,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        Stash,
        VE_ORDER,
        FS,
    > {
        self.vector_narrow_split()
    }

    /// The first four lanes of every packet, whose others are padding.
    pub fn first(
        self,
    ) -> VectorNarrowTensor<'l, T, D, Chip, Cluster, Slice, Time, m![{ Packet } % 4], Stash, VE_ORDER, FS> {
        self.vector_narrow_trim()
    }
}

impl<
    'l,
    const T: Tu,
    S: stage::Stage + CanTransitionTo<stage::Widen>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
>
    VectorTensor<
        'l,
        T,
        S,
        D,
        Chip,
        Cluster,
        Slice,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        Stash,
        VE_ORDER,
        FS,
        { Way4 },
    >
{
    /// Undoes [`narrow`](Self::narrow).
    pub fn widen(self) -> VectorWidenTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS> {
        self.vector_widen_concat()
    }
}

impl<
    'l,
    const T: Tu,
    S: stage::Stage + CanTransitionTo<stage::Widen>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, { Way4 }>
{
    /// Every packet with four lanes of padding after it, as `Packet2`: undoes [`first`](Self::first),
    /// and takes the `m![1 # 4]` of a reduction to `m![1 # 8]`.
    pub fn pad<Packet2: M>(
        self,
    ) -> VectorWidenTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet2, Stash, VE_ORDER, FS> {
        self.vector_widen_pad()
    }
}

impl<
    'l,
    const T: Tu,
    S: stage::Stashable,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    const VE_ORDER: VeOrder,
    const W: Way,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Fresh, VE_ORDER, stage::Standalone, W>
{
    /// Keeps the stream as the operand [`Stash`](crate::prelude::Stash) of one later operator.
    pub fn stash(
        self,
    ) -> VectorTensor<
        'l,
        T,
        S,
        D,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        Occupied<D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>, W>,
        VE_ORDER,
        stage::Standalone,
        W,
    > {
        self.vector_stash()
    }
}
