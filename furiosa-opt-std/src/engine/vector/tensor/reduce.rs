//! Reductions of either scalar under one [`ReduceOp`], for a pass generic over its lanes.

use std::marker::ConstParamTy;

use furiosa_mapping::*;

use super::{VectorInitTensor, VectorInterSliceReduceTensor, VectorIntraSliceReduceTensor, VectorTensor};
use crate::context::Tu;
use crate::engine::vector::op::InterSliceReduceOpF32;
use crate::engine::vector::scalar::VeScalar;
use crate::engine::vector::stage::markers::VeOrder::{InterFirst, IntraFirst};
use crate::engine::vector::stage::markers::Way::{Way4, Way8};
use crate::engine::vector::stage::markers::{self as stage, CanTransitionTo, VeOrder};
use crate::engine::vector::stash_slot::StashState;

/// How a reduction combines values, in an order of the engine's own. A sum depends on that order
/// where `f32` rounds, and where `i32` reaches a bound and values of the other sign follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ConstParamTy)]
pub enum ReduceOp {
    /// The largest value.
    Max,
    /// The smallest value.
    Min,
    /// The sum. One of `i32` saturates (`AddSat`), the only sum the engine has within a slice, where
    /// [`add`](VectorTensor::add) wraps.
    Sum,
}

impl<
    'l,
    const T: Tu,
    S: stage::Stage + CanTransitionTo<stage::IntraSliceReduce>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, stage::Standalone, { Way4 }>
{
    /// The values of `Axis` within each slice combined under `BY`, to `OutTime` packets of
    /// `OutPacket`.
    pub fn reduce<const BY: ReduceOp, Axis: AxisName, OutTime: M, OutPacket: M>(
        self,
    ) -> VectorIntraSliceReduceTensor<'l, T, D, Chip, Cluster, Slice, OutTime, OutPacket, Stash, VE_ORDER> {
        D::reduce_within::<BY, _, _, _, _, _, _, _, _, _, Axis, _, _>(self)
    }
}

/// A reduction across slices. Where the result goes fixes `OutSlice`, a parameter of the trait, so a
/// call names only `OutTime`, and not even that where the context fixes it too.
pub trait ReduceSlices<OutSlice: M> {
    /// The result, a stream of `OutTime` packets.
    type Output<OutTime: M>;

    /// The slices that `OutSlice` does not tell apart combined under `by`, to `OutTime` packets.
    fn reduce_slices<OutTime: M>(self, by: ReduceOp) -> Self::Output<OutTime>;
}

impl<
    'l,
    const T: Tu,
    S: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    OutSlice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::Commitable,
> ReduceSlices<OutSlice>
    for VectorTensor<'l, T, S, D, Chip, Cluster, Slice, Time, Packet, Stash, { IntraFirst }, FS, { Way8 }>
{
    type Output<OutTime: M> =
        VectorInterSliceReduceTensor<'l, T, D, Chip, Cluster, OutSlice, OutTime, Packet, { IntraFirst }>;

    fn reduce_slices<OutTime: M>(self, by: ReduceOp) -> Self::Output<OutTime> {
        D::reduce_across(self, by)
    }
}

impl<'l, const T: Tu, D: VeScalar, Chip: M, Cluster: M, Slice: M, OutSlice: M, Time: M, Packet: M>
    ReduceSlices<OutSlice> for VectorInitTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet>
{
    type Output<OutTime: M> =
        VectorInterSliceReduceTensor<'l, T, D, Chip, Cluster, OutSlice, OutTime, Packet, { InterFirst }>;

    fn reduce_slices<OutTime: M>(self, by: ReduceOp) -> Self::Output<OutTime> {
        D::reduce_first(self, by)
    }
}

impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorInitTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet>
{
    /// Every aligned run of `2^depth` slices combined under `BY`, each slice of a run receiving the
    /// result; see [`vector_inter_slice_reduce_span`](Self::vector_inter_slice_reduce_span).
    pub fn reduce_span<const BY: ReduceOp>(
        self,
        depth: usize,
    ) -> VectorInterSliceReduceTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, { InterFirst }> {
        self.vector_inter_slice_reduce_span(
            const {
                match BY {
                    ReduceOp::Max => InterSliceReduceOpF32::Max,
                    ReduceOp::Min => InterSliceReduceOpF32::Min,
                    ReduceOp::Sum => InterSliceReduceOpF32::Add,
                }
            },
            depth,
        )
    }
}

#[cfg(all(test, not(backend = "npu")))]
mod tests {
    use super::VeOrder;
    use crate::prelude::*;

    axes![Lane = 64, Row = 4, Packet = 8];

    type Stream<'l, D, const T: Tu> = CollectTensor<'l, T, D, m![1], m![1], m![Lane], m![Row], m![Packet]>;
    type Combined<'l, D, const T: Tu, const VE_ORDER: VeOrder> =
        VectorInterSliceReduceTensor<'l, T, D, m![1], m![1], m![1 # 64], m![Row], m![Packet], VE_ORDER>;

    /// The values that each reduction leaves for its first slice: the rows of a lane combined, and the
    /// slices of a cell before and after them.
    fn reduced<D: VeScalar, const BY: ReduceOp>(values: &[D]) -> [Vec<D>; 3] {
        let mut device: Device = Device::new(Topology { chips: 1, pes: 1 }).unwrap();
        macro_rules! stream {
            () => {
                Stream::<D, _>::new(&mut device.main, Tensor::from_vec(values.to_vec())).vector_init()
            };
        }
        let rows = stream!()
            .plain()
            .narrow()
            .reduce::<BY, Row, m![1, Packet / 4], m![Packet % 4]>()
            .widen()
            .vector_final();
        let rows: Tensor<D, m![1, 1, Lane, 1, Packet]> = rows.inner.transpose(false);
        let slices: Combined<D, _, _> = stream!().plain().narrow().widen().reduce_slices(BY);
        let slices = slices.vector_final();
        let slices: Tensor<D, m![Row, Packet]> = slices.inner.transpose(true);
        let first: Combined<D, _, _> = stream!().reduce_slices(BY);
        let first = first.plain().vector_final();
        let first: Tensor<D, m![Row, Packet]> = first.inner.transpose(true);
        [rows.into_vec(), slices.into_vec(), first.into_vec()]
    }

    #[track_caller]
    fn check<D: VeScalar, const BY: ReduceOp>(values: &[D], combine: impl Fn(D, D) -> D) {
        let over = |cells: &mut dyn Iterator<Item = usize>| cells.map(|at| values[at]).reduce(&combine).unwrap();
        let rows: Vec<_> = (0..64 * 8)
            .map(|at| over(&mut (0..4).map(|row| at / 8 * 32 + row * 8 + at % 8)))
            .collect();
        let slices: Vec<_> = (0..32)
            .map(|at| over(&mut (0..64).map(|slice| slice * 32 + at)))
            .collect();
        assert_eq!(reduced::<D, BY>(values), [rows, slices.clone(), slices]);
    }

    /// A pass generic over its scalar reduces each under its own operator.
    #[test]
    fn reduces_either_scalar() {
        let words: Vec<i32> = (0..64 * 32).map(|at| at * 37 % 101 - 50).collect();
        check::<_, { ReduceOp::Max }>(&words, i32::max);
        check::<_, { ReduceOp::Min }>(&words, i32::min);
        check::<_, { ReduceOp::Sum }>(&words, i32::saturating_add);
        let floats: Vec<f32> = words.iter().map(|&word| word as f32).collect();
        check::<_, { ReduceOp::Max }>(&floats, f32::max);
        check::<_, { ReduceOp::Min }>(&floats, f32::min);
        check::<_, { ReduceOp::Sum }>(&floats, |a, b| a + b);
    }

    /// Every slice of a run holds the run's result.
    #[test]
    fn reduces_runs_of_slices() {
        let mut device: Device = Device::new(Topology { chips: 1, pes: 1 }).unwrap();
        let values = (0..64 * 32).map(|at| (at / 32) as f32);
        let stream = Stream::new(&mut device.main, Tensor::from_vec(values)).vector_init();
        let output = stream.reduce_span::<{ ReduceOp::Sum }>(2).vector_final();
        let want = (0..64 * 32).map(|at| (at / 128 * 16 + 6) as f32);
        assert_eq!(output.inner.into_vec(), want.collect::<Vec<_>>());
    }
}
