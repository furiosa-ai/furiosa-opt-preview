//! VeScalar trait for Vector Engine scalar types.

use furiosa_mapping::*;

use crate::context::Tu;
use crate::engine::vector::op::{
    InterSliceReduceOpF32, InterSliceReduceOpI32, IntraSliceReduceOpF32, IntraSliceReduceOpI32,
};
use crate::engine::vector::stage::markers::VeOrder::{InterFirst, IntraFirst};
use crate::engine::vector::stage::markers::Way::{Way4, Way8};
use crate::engine::vector::stage::markers::{self as stage, CanTransitionTo, VeOrder};
use crate::engine::vector::stash_slot::StashState;
use crate::engine::vector::tensor::{
    ReduceOp, VectorInitTensor, VectorInterSliceReduceTensor, VectorIntraSliceReduceTensor, VectorTensor,
};
use crate::scalar::MaterializableScalar;

/// Marker trait for scalar types supported by Vector Engine.
/// Only i32 and f32 are supported.
///
/// Sealed: i32 and f32 are the only VE scalars, so every impl round-trips its bits.
/// `MaterializableScalar` is a supertrait so that the VE-generic whole-tensor ops stay callable
/// under a bare `D: VeScalar` bound.
pub trait VeScalar: MaterializableScalar + sealed::Sealed {
    /// The 32 bits the Vector Engine holds for `self`.
    fn to_raw_bits(self) -> u32;

    /// The value those 32 bits stand for.
    fn from_raw_bits(bits: u32) -> Self;

    /// Ordered comparison in the scalar's own order: signed for `i32`, IEEE for `f32`. Named to avoid
    /// shadowing `PartialOrd::lt` at concrete call sites.
    fn lt_scalar(self, other: Self) -> bool;

    /// Whether `|self| < |other|`, the order the branch unit's `*Unsigned` comparisons use. An `i32`
    /// magnitude is unsigned, so `|i32::MIN|` is 2^31.
    fn lt_magnitude(self, other: Self) -> bool;

    /// Rereads `self`'s 32 bits as `D2`, leaving them untouched: the functional model of
    /// [`vector_reinterpret`](crate::prelude::VectorTensor::vector_reinterpret). A reinterpret, not a
    /// conversion: `1.0f32.reinterpret::<i32>()` is `0x3f80_0000`, not `1`. `D2 == Self` is the identity.
    fn reinterpret<D2: VeScalar>(self) -> D2 {
        D2::from_raw_bits(self.to_raw_bits())
    }

    // The engine's reductions of the scalar, which `VectorTensor::reduce` and its siblings reach from
    // a generic one.
    #[doc(hidden)]
    fn reduce_within<
        'l,
        const BY: ReduceOp,
        const T: Tu,
        S: stage::Stage + CanTransitionTo<stage::IntraSliceReduce>,
        Chip: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Packet: M,
        Stash: StashState,
        const VE_ORDER: VeOrder,
        Axis: AxisName,
        OutTime: M,
        OutPacket: M,
    >(
        stream: VectorTensor<
            'l,
            T,
            S,
            Self,
            Chip,
            Cluster,
            Slice,
            Time,
            Packet,
            Stash,
            VE_ORDER,
            stage::Standalone,
            { Way4 },
        >,
    ) -> VectorIntraSliceReduceTensor<'l, T, Self, Chip, Cluster, Slice, OutTime, OutPacket, Stash, VE_ORDER>;

    #[doc(hidden)]
    fn reduce_across<
        'l,
        const BY: ReduceOp,
        const T: Tu,
        S: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
        Chip: M,
        Cluster: M,
        Slice: M,
        OutSlice: M,
        Time: M,
        OutTime: M,
        Packet: M,
        Stash: StashState,
        FS: stage::Commitable,
    >(
        stream: VectorTensor<'l, T, S, Self, Chip, Cluster, Slice, Time, Packet, Stash, { IntraFirst }, FS, { Way8 }>,
    ) -> VectorInterSliceReduceTensor<'l, T, Self, Chip, Cluster, OutSlice, OutTime, Packet, { IntraFirst }>;

    #[doc(hidden)]
    fn reduce_first<
        'l,
        const BY: ReduceOp,
        const T: Tu,
        Chip: M,
        Cluster: M,
        Slice: M,
        OutSlice: M,
        Time: M,
        OutTime: M,
        Packet: M,
    >(
        stream: VectorInitTensor<'l, T, Self, Chip, Cluster, Slice, Time, Packet>,
    ) -> VectorInterSliceReduceTensor<'l, T, Self, Chip, Cluster, OutSlice, OutTime, Packet, { InterFirst }>;
}

mod sealed {
    /// Private supertrait of [`VeScalar`](super::VeScalar): a third VE scalar cannot be declared
    /// outside this module.
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for f32 {}
}

/// The reductions of a scalar by its own operators, `$sum` the one that adds.
macro_rules! reductions {
    ($within:ident, $across:ident, $sum:ident) => {
        fn reduce_within<
            'l,
            const BY: ReduceOp,
            const T: Tu,
            S: stage::Stage + CanTransitionTo<stage::IntraSliceReduce>,
            Chip: M,
            Cluster: M,
            Slice: M,
            Time: M,
            Packet: M,
            Stash: StashState,
            const VE_ORDER: VeOrder,
            Axis: AxisName,
            OutTime: M,
            OutPacket: M,
        >(
            stream: VectorTensor<
                'l,
                T,
                S,
                Self,
                Chip,
                Cluster,
                Slice,
                Time,
                Packet,
                Stash,
                VE_ORDER,
                stage::Standalone,
                { Way4 },
            >,
        ) -> VectorIntraSliceReduceTensor<'l, T, Self, Chip, Cluster, Slice, OutTime, OutPacket, Stash, VE_ORDER> {
            stream.vector_intra_slice_reduce::<Axis, OutTime, OutPacket>(
                const {
                    match BY {
                        ReduceOp::Max => $within::Max,
                        ReduceOp::Min => $within::Min,
                        ReduceOp::Sum => $within::$sum,
                    }
                },
            )
        }

        fn reduce_across<
            'l,
            const BY: ReduceOp,
            const T: Tu,
            S: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
            Chip: M,
            Cluster: M,
            Slice: M,
            OutSlice: M,
            Time: M,
            OutTime: M,
            Packet: M,
            Stash: StashState,
            FS: stage::Commitable,
        >(
            stream: VectorTensor<
                'l,
                T,
                S,
                Self,
                Chip,
                Cluster,
                Slice,
                Time,
                Packet,
                Stash,
                { IntraFirst },
                FS,
                { Way8 },
            >,
        ) -> VectorInterSliceReduceTensor<'l, T, Self, Chip, Cluster, OutSlice, OutTime, Packet, { IntraFirst }> {
            stream.vector_inter_slice_reduce::<OutSlice, OutTime>(
                const {
                    match BY {
                        ReduceOp::Max => $across::Max,
                        ReduceOp::Min => $across::Min,
                        ReduceOp::Sum => $across::$sum,
                    }
                },
            )
        }

        fn reduce_first<
            'l,
            const BY: ReduceOp,
            const T: Tu,
            Chip: M,
            Cluster: M,
            Slice: M,
            OutSlice: M,
            Time: M,
            OutTime: M,
            Packet: M,
        >(
            stream: VectorInitTensor<'l, T, Self, Chip, Cluster, Slice, Time, Packet>,
        ) -> VectorInterSliceReduceTensor<'l, T, Self, Chip, Cluster, OutSlice, OutTime, Packet, { InterFirst }> {
            stream.vector_inter_slice_reduce::<OutSlice, OutTime>(
                const {
                    match BY {
                        ReduceOp::Max => $across::Max,
                        ReduceOp::Min => $across::Min,
                        ReduceOp::Sum => $across::$sum,
                    }
                },
            )
        }
    };
}

impl VeScalar for i32 {
    fn to_raw_bits(self) -> u32 {
        self as u32
    }

    fn from_raw_bits(bits: u32) -> Self {
        bits as i32
    }

    fn lt_scalar(self, other: Self) -> bool {
        self < other
    }

    fn lt_magnitude(self, other: Self) -> bool {
        self.unsigned_abs() < other.unsigned_abs()
    }

    reductions!(IntraSliceReduceOpI32, InterSliceReduceOpI32, AddSat);
}

impl VeScalar for f32 {
    fn to_raw_bits(self) -> u32 {
        self.to_bits()
    }

    fn from_raw_bits(bits: u32) -> Self {
        Self::from_bits(bits)
    }

    fn lt_scalar(self, other: Self) -> bool {
        self < other
    }

    fn lt_magnitude(self, other: Self) -> bool {
        self.abs() < other.abs()
    }

    reductions!(IntraSliceReduceOpF32, InterSliceReduceOpF32, Add);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bits survive a reinterpret in both directions, and a reinterpret to the same scalar is the
    /// identity (the `D == D2` case `HasConversionOp for Reinterpret` admits).
    #[test]
    fn reinterpret_preserves_the_bits() {
        // ±0.0, the sign-bit boundary, the smallest normal, the smallest denormal, a quiet NaN.
        for bits in [0u32, 0x8000_0000, 0x7fff_ffff, 0x0080_0000, 1, 0x7fc0_0000] {
            let x = f32::from_raw_bits(bits);
            assert_eq!(x.reinterpret::<i32>(), bits as i32);
            assert_eq!(x.reinterpret::<i32>().reinterpret::<f32>().to_raw_bits(), bits);
            assert_eq!(x.reinterpret::<f32>().to_raw_bits(), bits);
        }
        assert_eq!(i32::MIN.reinterpret::<f32>().to_raw_bits(), 0x8000_0000);
        assert_eq!((-1i32).reinterpret::<f32>().to_raw_bits(), u32::MAX);
    }
}
