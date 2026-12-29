//! Bits, sums and bounds of `i32`, eight lanes wide.

use furiosa_mapping::*;

use super::super::{VeTensorShape, VectorFxpTensor, VectorFxpToFpTensor, VectorLogicTensor, VectorTensor};
use crate::context::Tu;
use crate::engine::vector::branch::TagGuard;
use crate::engine::vector::op::{BinaryArgMode, ClipBinaryOpI32, FxpBinaryOp, LogicBinaryOpI32};
use crate::engine::vector::operand::{Branched, IntoBranchedOperand, StashTransition};
use crate::engine::vector::stage::markers::Way::Way8;
use crate::engine::vector::stage::markers::{self as stage, CanTransitionTo, VeOrder};
use crate::engine::vector::stash_slot::StashState;

/// Bits, then sums, then bounds.
impl<
    'l,
    const T: Tu,
    S: stage::Stage,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stash: StashState,
    FS: stage::VeTensorContext,
    const VE_ORDER: VeOrder,
> VectorTensor<'l, T, S, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, { Way8 }>
{
    binary! { i32, Way8;
        /// The bits that both have.
        and: Logic = vector_logic(LogicBinaryOpI32::BitAnd);
        /// The bits that either has.
        or: Logic = vector_logic(LogicBinaryOpI32::BitOr);
        /// The bits that one has and the other has not.
        xor: Logic = vector_logic(LogicBinaryOpI32::BitXor);
        /// `self << operand`.
        shl: Logic = vector_logic(LogicBinaryOpI32::LeftShift);
        /// `self >> operand`, with zeros from the top.
        shr: Logic = vector_logic(LogicBinaryOpI32::LogicRightShift);
        /// `self + operand`. It wraps, as [`sub`](Self::sub) does.
        add: Fxp = vector_fxp(FxpBinaryOp::AddFxp);
        /// `self + operand`, held at the bounds of `i32`.
        add_sat: Fxp = vector_fxp(FxpBinaryOp::AddFxpSat);
        /// `self - operand`.
        sub: Fxp = vector_fxp(FxpBinaryOp::SubFxp);
        /// `self - operand`, held at the bounds of `i32`.
        sub_sat: Fxp = vector_fxp(FxpBinaryOp::SubFxpSat);
        /// `self * operand`.
        mul: Fxp = vector_fxp(FxpBinaryOp::MulInt);
        /// The upper half of the product, which is that of two fractions in fixed point.
        mul_fixed: Fxp = vector_fxp(FxpBinaryOp::MulFxp);
        /// `self >> operand`, with copies of the sign from the top.
        sar: Fxp = vector_fxp(FxpBinaryOp::ArithRightShift);
        /// [`shl`](Self::shl) on the unit of the sums.
        shl1: Fxp = vector_fxp(FxpBinaryOp::LeftShift);
        /// [`shr`](Self::shr) on the unit of the sums.
        shr1: Fxp = vector_fxp(FxpBinaryOp::LogicRightShift);
        /// The larger of the two.
        max: Clip = vector_clip(ClipBinaryOpI32::Max);
        /// The smaller of the two.
        min: Clip = vector_clip(ClipBinaryOpI32::Min);
        /// `self + operand` on the last unit, where the adder of [`add`](Self::add) is taken.
        plus: Clip = vector_clip(ClipBinaryOpI32::AddFxp);
    }

    /// `value` where the stream's tags match `guard`, and the stream elsewhere.
    pub fn select(
        self,
        guard: TagGuard,
        value: i32,
    ) -> VectorLogicTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER>
    where
        S: CanTransitionTo<stage::Logic>,
    {
        self.vector_logic_with_mode(
            LogicBinaryOpI32::BitAnd,
            BinaryArgMode::Mode11,
            Branched::imm(guard, value),
        )
    }

    /// `operand - self`.
    pub fn rsub<By>(
        self,
        operand: By,
    ) -> VectorFxpTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, By::Next, VE_ORDER>
    where
        S: CanTransitionTo<stage::Fxp>,
        By: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, i32, { Way8 }>,
    {
        self.vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, operand)
    }

    /// Fixed point with `integer` bits before the point, as `f32`. An integer has 31.
    pub fn from_fixed(
        self,
        integer: u32,
    ) -> VectorFxpToFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER>
    where
        S: CanTransitionTo<stage::FxpToFp>,
    {
        self.vector_fxp_to_fp(integer)
    }

    /// The values that the bits spell. It takes no operator.
    pub fn floats(
        self,
    ) -> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, { Way8 }> {
        self.vector_reinterpret()
    }
}
