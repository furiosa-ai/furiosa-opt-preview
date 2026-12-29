//! Commit Engine: Tensor Unit stream to DM.
//!
//! Drains a post-Commit-Adapter `TuTensor` (from `commit_trim` onwards) into a
//! [`DmTensor`] (or an existing mutable view). `verify_commit` synthesizes the
//! write sequencer with `SMapping::sequence` (Write), the dual of the fetch read.

use std::marker::PhantomData;

use furiosa_mapping::*;
use furiosa_opt_macro::primitive;

use furiosa_opt_lower::{CommitInput, CommitPackedInput, config_commit, config_commit_packed};

use crate::backend::{Backend, Cpu, Npu};
use crate::constraints;
use crate::context::*;
use crate::engine::CanApplyCommit;
use crate::runtime::CurrentBackend;
use crate::scalar::*;
use crate::tensor::Tensor;
use crate::tensor::memory::{DmTensor, DmTensorViewMut, HbmTensor};
use crate::tensor::tu::{TuTensor, Written};

// ANCHOR: commit_impl
impl<'l, const T: Tu, P: CanApplyCommit, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, B>
{
    /// Commits to data memory.
    #[primitive(TuTensor::commit)]
    pub fn commit<Element: M>(self) -> DmTensor<D, Chip, Cluster, Slice, Element, B> {
        verify_commit_from::<P, D, Time, Packet, Element>();
        DmTensor::from_parts(self.inner.transpose(false))
    }

    /// Commits to a mutable tensor view in data memory.
    #[primitive(TuTensor::commit_view)]
    pub fn commit_view<DstSlice: M, Element: M>(
        self,
        mut dst: DmTensorViewMut<'l, D, Chip, Cluster, DstSlice, Element, B>,
    ) where
        D: MaterializableScalar,
    {
        constraints::assert_slice_preserved::<Slice, DstSlice>();
        verify_commit_from::<P, D, Time, Packet, Element>();
        let stream = match &self.written {
            None => self.inner,
            Some(Written(flits)) => {
                // A filtered slice writes its flits up to its last kept element; the rest keep the
                // destination's values.
                let current: Tensor<D, Self::Mapping, B> = dst.inner.read().transpose(false);
                let mut merged = current.into_vec();
                let per_slice = Time::SIZE * Packet::SIZE;
                let values = self.inner.into_vec();
                for (slice, &flits) in flits.iter().enumerate() {
                    let start = slice * per_slice;
                    let end = start + (flits * Packet::SIZE).min(per_slice);
                    merged[start..end].copy_from_slice(&values[start..end]);
                }
                Tensor::from_vec(merged)
            }
        };
        dst.inner.transpose(stream.view(), false);
    }

    /// Commits the live prefix of a Time axis, clamped to its static capacity.
    #[primitive(TuTensor::commit_prefix)]
    pub fn commit_prefix<Row: M, DstSlice: M, Element: M>(
        self,
        mut dst: DmTensorViewMut<'l, D, Chip, Cluster, DstSlice, Element, B>,
        count: usize,
    ) {
        constraints::assert_slice_preserved::<Slice, DstSlice>();
        assert!(
            !P::PACKED,
            "a packed stream lands whole: commit_prefix takes no packed stream"
        );
        verify_commit::<D, Time, Packet, Element>();
        for row in 0..count.min(Row::SIZE) {
            dst.inner
                .reborrow()
                .tile_derived::<Row, 1>(row)
                .transpose(self.inner.view().tile_derived::<Row, 1>(row), false);
        }
    }
}

impl<'l, const T: Tu, P: CanApplyCommit, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, Cpu>
{
    /// Commits a per-cluster live prefix of a Time axis, clamped to its static capacity.
    #[primitive(TuTensor::commit_prefix_cluster)]
    pub fn commit_prefix_cluster<Row: M, DstSlice: M, Element: M, Lengths: M>(
        self,
        mut dst: DmTensorViewMut<'l, D, Chip, Cluster, DstSlice, Element, Cpu>,
        counts: &HbmTensor<i32, Chip, Lengths, Cpu>,
    ) {
        verify_commit_prefix_cluster::<P, D, Cluster, Slice, DstSlice, Time, Packet, Element, Lengths>();
        let counts = counts.view().to_vec();
        let chip_live = Chip::SIZE > 1 && !Chip::to_value().is_broadcast();
        let chips = if chip_live { Chip::SIZE } else { 1 };
        for chip in 0..chips {
            for cluster in 0..Cluster::SIZE {
                let count = usize::try_from(counts[chip * Cluster::SIZE + cluster])
                    .unwrap_or(0)
                    .min(Row::SIZE);
                for row in 0..count {
                    match (chip_live, Cluster::SIZE > 1) {
                        (true, true) => dst
                            .inner
                            .reborrow()
                            .tile_derived::<Chip, 1>(chip)
                            .tile_derived::<Cluster, 1>(cluster)
                            .tile_derived::<Row, 1>(row)
                            .transpose(
                                self.inner
                                    .view()
                                    .tile_derived::<Chip, 1>(chip)
                                    .tile_derived::<Cluster, 1>(cluster)
                                    .tile_derived::<Row, 1>(row),
                                false,
                            ),
                        (true, false) => dst
                            .inner
                            .reborrow()
                            .tile_derived::<Chip, 1>(chip)
                            .tile_derived::<Row, 1>(row)
                            .transpose(
                                self.inner
                                    .view()
                                    .tile_derived::<Chip, 1>(chip)
                                    .tile_derived::<Row, 1>(row),
                                false,
                            ),
                        (false, true) => dst
                            .inner
                            .reborrow()
                            .tile_derived::<Cluster, 1>(cluster)
                            .tile_derived::<Row, 1>(row)
                            .transpose(
                                self.inner
                                    .view()
                                    .tile_derived::<Cluster, 1>(cluster)
                                    .tile_derived::<Row, 1>(row),
                                false,
                            ),
                        (false, false) => dst
                            .inner
                            .reborrow()
                            .tile_derived::<Row, 1>(row)
                            .transpose(self.inner.view().tile_derived::<Row, 1>(row), false),
                    }
                }
            }
        }
    }
}

impl<'l, const T: Tu, P: CanApplyCommit, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, Npu>
{
    /// Commits a per-cluster live prefix of a Time axis on the device.
    #[primitive(TuTensor::commit_prefix_cluster)]
    pub fn commit_prefix_cluster<Row: M, DstSlice: M, Element: M, Lengths: M>(
        self,
        _dst: DmTensorViewMut<'l, D, Chip, Cluster, DstSlice, Element, Npu>,
        _counts: &HbmTensor<i32, Chip, Lengths, Npu>,
    ) {
        verify_commit_prefix_cluster::<P, D, Cluster, Slice, DstSlice, Time, Packet, Element, Lengths>();
        panic!("a per-cluster prefix is read on the device, not by the host")
    }
}
// ANCHOR_END: commit_impl

/// The first positions of `Row`, a number known at run time.
#[derive(Debug)]
pub struct Leading<Row: M> {
    count: usize,
    row: PhantomData<fn() -> Row>,
}

impl<Row: M> Leading<Row> {
    /// The first `count` positions, all of them where there are fewer.
    pub const fn new(count: usize) -> Self {
        Self {
            count,
            row: PhantomData,
        }
    }
}

impl<Row: M> Clone for Leading<Row> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Row: M> Copy for Leading<Row> {}

/// The place in data memory where a pass ends, laid out as `Element` in each slice, for a caller
/// generic over it: `()` for a tensor of its own, a view to write, or a view and the [`Leading`] rows
/// of it to write, past which it keeps its values.
///
/// The register file is no such place: [`to_vrf`](TuTensor::to_vrf) takes the stream before the
/// commit adapter, on a path of its own.
pub trait CommitTarget<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Element: M, B: Backend = CurrentBackend>
{
    /// What the pass returns.
    type Output;

    /// See [`TuTensor::commit_to`].
    fn commit<const T: Tu, P: CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, T, P, D, Chip, Cluster, Slice, Time, Packet, B>,
    ) -> Self::Output;
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Element: M, B: Backend>
    CommitTarget<D, Chip, Cluster, Slice, Element, B> for ()
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Element, B>;

    fn commit<const T: Tu, P: CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, T, P, D, Chip, Cluster, Slice, Time, Packet, B>,
    ) -> Self::Output {
        stream.commit()
    }
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, DstSlice: M, Element: M, B: Backend>
    CommitTarget<D, Chip, Cluster, Slice, Element, B> for DmTensorViewMut<'_, D, Chip, Cluster, DstSlice, Element, B>
{
    type Output = ();

    fn commit<const T: Tu, P: CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, T, P, D, Chip, Cluster, Slice, Time, Packet, B>,
    ) {
        stream.commit_view(self);
    }
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, DstSlice: M, Element: M, Row: M, B: Backend>
    CommitTarget<D, Chip, Cluster, Slice, Element, B>
    for (
        DmTensorViewMut<'_, D, Chip, Cluster, DstSlice, Element, B>,
        Leading<Row>,
    )
{
    type Output = ();

    fn commit<const T: Tu, P: CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, T, P, D, Chip, Cluster, Slice, Time, Packet, B>,
    ) {
        let (view, rows) = self;
        stream.commit_prefix::<Row, _, _>(view, rows.count);
    }
}

impl<
    'l,
    const T: Tu,
    P: CanApplyCommit,
    D: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    B: Backend,
> TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, B>
{
    /// Commits to `target`; see [`CommitTarget`].
    pub fn commit_to<Element: M, Target>(self, target: Target) -> Target::Output
    where
        Target: CommitTarget<D, Chip, Cluster, Slice, Element, B>,
    {
        target.commit(self)
    }
}

fn verify_commit_prefix_cluster<
    P: CanApplyCommit,
    D: Scalar,
    Cluster: M,
    Slice: M,
    DstSlice: M,
    Time: M,
    Packet: M,
    Element: M,
    Lengths: M,
>() {
    constraints::assert_slice_preserved::<Slice, DstSlice>();
    assert!(
        !P::PACKED,
        "a packed stream lands whole: commit_prefix_cluster takes no packed stream"
    );
    assert!(
        Cluster::SIZE == 1 || !Cluster::to_value().is_broadcast(),
        "per-cluster prefix requires a non-broadcast Cluster axis"
    );
    assert!(
        Lengths::to_value().has_no_padding() && Lengths::SIZE == Cluster::SIZE,
        "per-cluster prefix counts must hold one unpadded i32 per cluster"
    );
    verify_commit::<D, Time, Packet, Element>();
}

/// Validates the Commit engine for a stream from position `P`: a packed stream lands back to back
/// ([`config_commit_packed`]), any other is placed by [`verify_commit`].
fn verify_commit_from<P: CanApplyCommit, D: Scalar, InTime: M, InPacket: M, Element: M>() {
    if P::PACKED {
        config_commit_packed(CommitPackedInput {
            in_time: InTime::to_value(),
            kept: InPacket::to_value(),
            element: Element::to_value(),
            element_bits: D::BITS,
        })
        .unwrap_or_else(|e| panic!("{e}"));
    } else {
        verify_commit::<D, InTime, InPacket, Element>();
    }
}

/// Validates the Commit engine and synthesizes the write config via [`config_commit`], panicking
/// with the commit error on failure. The resolved descriptors are not consumed yet, so they're
/// explicitly discarded. The dual of `verify_fetch`: it writes the time-ordered `(InTime, InPacket)`
/// stream into the DM `Element` layout.
pub(crate) fn verify_commit<D: Scalar, InTime: M, InPacket: M, Element: M>() {
    let _ = config_commit(CommitInput {
        in_time: InTime::to_value(),
        in_packet: InPacket::to_value(),
        element: Element::to_value(),
        element_bits: D::BITS,
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_lower::CommitError;

    /// Each accepts a commit across an orthogonal phenomenon; the matcher's write synthesis is
    /// exhaustively tested in `furiosa-mapping-impl`.
    mod commit_valid {
        use super::*;

        axes![N = 8, A = 4, B = 3, C = 4];

        /// Full trim, then a clean multi-axis commit.
        #[test]
        fn full_trim_then_commit() {
            verify_commit::<i8, m![A, B, C], m![N], m![A, B, C, N]>();
        }

        /// Packet keeps trailing flit padding (partial trim).
        #[test]
        fn partial_trim_then_commit() {
            verify_commit::<i8, m![A], m![N # 16], m![A, N # 16]>();
        }

        /// Time axes are transposed across the commit.
        #[test]
        fn time_transpose() {
            verify_commit::<i8, m![A # 32, B], m![N], m![B, A # 32, N]>();
        }

        /// The stream emits the live block four times (`1#2 ⋈ 1#2`); overlapping
        /// dummy writes collapse onto the DM's smaller dummy region — realizable
        /// even though an injective placement could not fit.
        #[test]
        fn interleaved_time_padding_overlaps_into_dm_padding() {
            verify_commit::<i8, m![1 # 2, A, 1 # 2], m![N], m![A, 1 # 3, N]>();
        }
    }
    /// One case per rejection path, checking the typed commit error directly.
    mod commit_invalid {
        use super::*;
        use furiosa_mapping::M as _;

        axes![M = 4, N = 8, X = 8, Y = 4, A = 4, B = 3];

        /// Packet byte size is not a legal flit trim (3 bytes).
        #[test]
        fn illegal_packet_size() {
            assert_eq!(
                config_commit(CommitInput {
                    in_time: <m![M]>::to_value(),
                    in_packet: <m![B]>::to_value(),
                    element: <m![M, B]>::to_value(),
                    element_bits: <i8 as Scalar>::BITS,
                }),
                Err(CommitError::IllegalPacketBytes { bytes: B::SIZE })
            );
        }

        /// Element's innermost chunk is not the input packet.
        #[test]
        fn packet_mismatch() {
            assert!(matches!(
                config_commit(CommitInput {
                    in_time: <m![M]>::to_value(),
                    in_packet: <m![N # 32]>::to_value(),
                    element: <m![M, X]>::to_value(),
                    element_bits: <i8 as Scalar>::BITS,
                }),
                Err(CommitError::PacketNotInnermost { .. })
            ));
        }

        /// Live Time terms do not correspond to the Element outer's terms.
        #[test]
        fn time_term_mismatch() {
            assert!(matches!(
                config_commit(CommitInput {
                    in_time: <m![M]>::to_value(),
                    in_packet: <m![N # 32]>::to_value(),
                    element: <m![Y, N # 32]>::to_value(),
                    element_bits: <i8 as Scalar>::BITS,
                }),
                Err(CommitError::Unwritable { .. })
            ));
        }

        /// The stream's padding over-emits beyond the DM's dummy capacity, so the matcher cannot match
        /// the over-emitting segment.
        #[test]
        fn no_affine_plan() {
            assert!(matches!(
                config_commit(CommitInput {
                    in_time: <m![A, 1 # 5]>::to_value(),
                    in_packet: <m![N]>::to_value(),
                    element: <m![A, 1 # 2, N]>::to_value(),
                    element_bits: <i8 as Scalar>::BITS,
                }),
                Err(CommitError::Unwritable { .. })
            ));
        }
    }
}
