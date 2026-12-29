//! Operators on two streams of one pass, and those that join them.
//!
//! An operator takes an operand for each stream, `()` to leave one as it is.

use furiosa_mapping::*;

use super::super::{VeTensorShape, VectorTensor, VectorTensorPair};
use crate::context::Tu;
use crate::engine::vector::alu::FpMulAlu;
use crate::engine::vector::op::{ClipBinaryOpF32, FpBinaryOp, FxpBinaryOp, LogicBinaryOpF32, LogicBinaryOpI32};
use crate::engine::vector::operand::IntoGroupOperand;
use crate::engine::vector::scalar::VeScalar;
use crate::engine::vector::stage::markers::VeOrder::IntraFirst;
use crate::engine::vector::stage::markers::Way::{Way4, Way8};
use crate::engine::vector::stage::markers::{self as stage, CanTransitionTo};
use crate::engine::vector::stash_slot::Fresh;

/// Operators that take an operand for each stream.
macro_rules! both {
    ($D:ident, $W:ident; $($(#[$doc:meta])* $name:ident: $Next:ident = $stage:ident($op:expr);)+) => {$(
        $(#[$doc])*
        pub fn $name(
            self,
            first: impl IntoGroupOperand<$D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
            second: impl IntoGroupOperand<$D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>,
        ) -> VectorTensorPair<'l, T, $D, stage::$Next, Chip, Cluster, Slice, Time, Packet, { $W }>
        where
            S: CanTransitionTo<stage::$Next>,
        {
            self.$stage($op, first, second)
        }
    )+};
}

/// Operators that join the two streams in one.
macro_rules! zip {
    ($D:ident, $W:ident; $($(#[$doc:meta])* $name:ident: $Next:ident = $stage:ident($op:expr);)+) => {$(
        $(#[$doc])*
        pub fn $name(
            self,
        ) -> VectorTensor<
            'l, T, stage::$Next, $D, Chip, Cluster, Slice, Time, Packet, Fresh, { IntraFirst }, stage::Zipped, { $W },
        >
        where
            S: CanTransitionTo<stage::$Next>,
        {
            self.$stage($op)
        }
    )+};
}

impl<'l, const T: Tu, S: stage::Stage, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorTensorPair<'l, T, f32, S, Chip, Cluster, Slice, Time, Packet, { Way4 }>
{
    both! { f32, Way4;
        /// Each stream times its operand.
        mul: Fp = vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0));
        /// [`mul`](Self::mul) on the second multiplier.
        mul1: Fp = vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1));
    }

    zip! { f32, Way4;
        /// The first stream plus the second.
        zip_add: Fp = vector_fp_zip(FpBinaryOp::AddF);
        /// The first stream less the second.
        zip_sub: Fp = vector_fp_zip(FpBinaryOp::SubF);
        /// The first stream times the second.
        zip_mul: Fp = vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0));
        /// The first stream over the second.
        zip_div: Fp = vector_fp_zip(FpBinaryOp::DivF);
    }
}

impl<'l, const T: Tu, S: stage::Stage, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorTensorPair<'l, T, f32, S, Chip, Cluster, Slice, Time, Packet, { Way8 }>
{
    zip! { f32, Way8;
        /// The sum on the last unit, eight lanes wide: faster than one after
        /// [`narrow`](Self::narrow).
        zip_add: Clip = vector_clip_zip(ClipBinaryOpF32::Add);
        /// The larger of the two.
        zip_max: Clip = vector_clip_zip(ClipBinaryOpF32::Max);
        /// The bits that both have.
        zip_and: Logic = vector_logic_zip(LogicBinaryOpF32::BitAnd);
        /// The bits that either has.
        zip_or: Logic = vector_logic_zip(LogicBinaryOpF32::BitOr);
    }

    /// Fixed point with `integer` bits before the point, saturated, in both streams.
    pub fn to_fixed(
        self,
        integer: u32,
    ) -> VectorTensorPair<'l, T, i32, stage::FpToFxp, Chip, Cluster, Slice, Time, Packet, { Way8 }>
    where
        S: CanTransitionTo<stage::FpToFxp>,
    {
        self.vector_fp_to_fxp(integer)
    }

    /// The bits of every value of both streams. It takes no operator.
    pub fn bits(self) -> VectorTensorPair<'l, T, i32, S, Chip, Cluster, Slice, Time, Packet, { Way8 }> {
        self.vector_reinterpret()
    }
}

impl<'l, const T: Tu, S: stage::Stage, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    VectorTensorPair<'l, T, i32, S, Chip, Cluster, Slice, Time, Packet, { Way8 }>
{
    both! { i32, Way8;
        /// Each stream plus its operand. It wraps.
        add: Fxp = vector_fxp(FxpBinaryOp::AddFxp);
        /// The upper half of each product, which is that of two fractions in fixed point.
        mul_fixed: Fxp = vector_fxp(FxpBinaryOp::MulFxp);
        /// Each stream shifted left by its operand.
        shl1: Fxp = vector_fxp(FxpBinaryOp::LeftShift);
        /// Each stream shifted right by its operand, with zeros from the top.
        shr1: Fxp = vector_fxp(FxpBinaryOp::LogicRightShift);
    }

    zip! { i32, Way8;
        /// The first stream plus the second. It wraps.
        zip_add: Fxp = vector_fxp_zip(FxpBinaryOp::AddFxp);
        /// The first stream less the second. It wraps.
        zip_sub: Fxp = vector_fxp_zip(FxpBinaryOp::SubFxp);
        /// The bits that both have.
        zip_and: Logic = vector_logic_zip(LogicBinaryOpI32::BitAnd);
        /// The bits that either has.
        zip_or: Logic = vector_logic_zip(LogicBinaryOpI32::BitOr);
    }

    /// Fixed point with `integer` bits before the point, as `f32`, in both streams.
    pub fn from_fixed(
        self,
        integer: u32,
    ) -> VectorTensorPair<'l, T, f32, stage::FxpToFp, Chip, Cluster, Slice, Time, Packet, { Way8 }>
    where
        S: CanTransitionTo<stage::FxpToFp>,
    {
        self.vector_fxp_to_fp(integer)
    }

    /// The values that the bits of both streams spell. It takes no operator.
    pub fn floats(self) -> VectorTensorPair<'l, T, f32, S, Chip, Cluster, Slice, Time, Packet, { Way8 }> {
        self.vector_reinterpret()
    }
}

impl<
    'l,
    const T: Tu,
    D: VeScalar,
    S: stage::Stage + CanTransitionTo<stage::Narrow>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
> VectorTensorPair<'l, T, D, S, Chip, Cluster, Slice, Time, Packet, { Way8 }>
{
    /// Every packet of both streams in two halves, one after the other.
    pub fn narrow(
        self,
    ) -> VectorTensorPair<
        'l,
        T,
        D,
        stage::Narrow,
        Chip,
        Cluster,
        Slice,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        { Way4 },
    > {
        self.vector_narrow_split()
    }
}

impl<
    'l,
    const T: Tu,
    D: VeScalar,
    S: stage::Stage + CanTransitionTo<stage::Widen>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
> VectorTensorPair<'l, T, D, S, Chip, Cluster, Slice, m![{ Time }, { Packet } / 4], m![{ Packet } % 4], { Way4 }>
{
    /// Undoes [`narrow`](Self::narrow).
    pub fn widen(self) -> VectorTensorPair<'l, T, D, stage::Widen, Chip, Cluster, Slice, Time, Packet, { Way8 }> {
        self.vector_widen_concat()
    }
}
