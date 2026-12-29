//! Arithmetic of `f32` four lanes wide, and its bits and bounds eight wide.

use furiosa_mapping::*;

use super::super::{
    VeTensorShape, VectorFpDivTensor, VectorFpTensor, VectorFpToFxpTensor, VectorLogicTensor, VectorTensor,
};
use crate::context::Tu;
use crate::engine::vector::alu::FpMulAlu;
use crate::engine::vector::branch::TagGuard;
use crate::engine::vector::op::{
    BinaryArgMode, ClipBinaryOpF32, FpBinaryOp, FpTernaryOp, FpUnaryOp, LogicBinaryOpF32, TernaryArgMode,
};
use crate::engine::vector::operand::{Branched, IntoBranchedOperand, IntoTernaryOperand, Stash, StashTransition};
use crate::engine::vector::stage::markers::Way::{Way4, Way8};
use crate::engine::vector::stage::markers::{self as stage, CanTransitionTo, VeOrder};
use crate::engine::vector::stash_slot::{Fresh, Spent, StashState};

/// Every bit of a float but its sign.
const MAGNITUDE: f32 = f32::from_bits(i32::MAX as u32);

macro_rules! unary {
    ($($(#[$doc:meta])* $name:ident = $op:ident;)+) => {$(
        $(#[$doc])*
        pub fn $name(self) -> VectorFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER>
        where
            S: CanTransitionTo<stage::Fp>,
        {
            self.vector_fp_unary(FpUnaryOp::$op)
        }
    )+};
}

/// The engine has two multipliers: a pass that multiplies twice takes `mul`, then `mul1`.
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
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, { Way4 }>
{
    binary! { f32, Way4;
        /// `self * operand`.
        mul: Fp = vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0));
        /// [`mul`](Self::mul) on the second multiplier.
        mul1: Fp = vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1));
        /// `self + operand`.
        add: Fp = vector_fp_binary(FpBinaryOp::AddF);
        /// `self - operand`.
        sub: Fp = vector_fp_binary(FpBinaryOp::SubF);
    }

    unary! {
        /// `e` to the stream.
        exp = Exp;
        /// `e` to minus the stream.
        neg_exp = NegExp;
        /// The natural logarithm.
        ln = Log;
        /// The square root.
        sqrt = Sqrt;
        /// The cosine.
        cos = Cos;
        /// The sine.
        sin = Sin;
        /// The Gauss error function.
        erf = Erf;
        /// `1 / (1 + exp(-self))`.
        sigmoid = Sigmoid;
        /// The hyperbolic tangent.
        tanh = Tanh;
    }

    /// `self * factor + term`, rounded once.
    pub fn mul_add<Term>(
        self,
        factor: f32,
        term: Term,
    ) -> VectorFpTensor<
        'l,
        T,
        f32,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        <(Term, f32) as StashTransition<Stash, f32, { Way4 }>>::Next,
        VE_ORDER,
    >
    where
        S: CanTransitionTo<stage::Fp>,
        (Term, f32): IntoTernaryOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, { Way4 }>,
    {
        self.vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, (term, factor))
    }

    /// `1 / sqrt(self)`, on the divider.
    pub fn rsqrt(self) -> VectorFpDivTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER>
    where
        S: CanTransitionTo<stage::Fp>,
    {
        self.sqrt().vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
    }

    /// `operand - self`.
    pub fn rsub<By>(
        self,
        operand: By,
    ) -> VectorFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, By::Next, VE_ORDER>
    where
        S: CanTransitionTo<stage::Fp>,
        By: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, { Way4 }>,
    {
        self.vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, operand)
    }

    /// `self / operand`.
    pub fn div<By>(
        self,
        operand: By,
    ) -> VectorFpDivTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, By::Next, VE_ORDER, FS>
    where
        S: CanTransitionTo<stage::FpDiv>,
        By: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, { Way4 }>,
    {
        self.vector_fp_div(operand)
    }

    /// `operand / self`.
    pub fn rdiv<By>(
        self,
        operand: By,
    ) -> VectorFpDivTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, By::Next, VE_ORDER, FS>
    where
        S: CanTransitionTo<stage::FpDiv>,
        By: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stash, f32, { Way4 }>,
    {
        self.vector_fp_div_with_mode(BinaryArgMode::Mode10, operand)
    }
}

/// This holds the stream in the stash, which a pass writes and reads once.
impl<'l, const T: Tu, S: stage::Stashable, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, const VE_ORDER: VeOrder>
    VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Fresh, VE_ORDER, stage::Standalone, { Way4 }>
where
    S: CanTransitionTo<stage::Fp>,
{
    /// `self * self`.
    pub fn square(self) -> VectorFpTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Spent, VE_ORDER> {
        self.vector_stash().mul(Stash)
    }
}

/// Bits, then bounds and a last sum, after any other arithmetic.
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
> VectorTensor<'l, T, S, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, { Way8 }>
{
    binary! { f32, Way8;
        /// The bits that both have.
        and: Logic = vector_logic(LogicBinaryOpF32::BitAnd);
        /// The bits that either has.
        or: Logic = vector_logic(LogicBinaryOpF32::BitOr);
        /// The bits that one has and the other has not.
        xor: Logic = vector_logic(LogicBinaryOpF32::BitXor);
        /// The larger of the two.
        max: Clip = vector_clip(ClipBinaryOpF32::Max);
        /// The smaller of the two.
        min: Clip = vector_clip(ClipBinaryOpF32::Min);
        /// `self + operand` on the last unit, where the adder of `add` is taken or too early.
        plus: Clip = vector_clip(ClipBinaryOpF32::Add);
    }

    /// The magnitude.
    pub fn abs(self) -> VectorLogicTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER>
    where
        S: CanTransitionTo<stage::Logic>,
    {
        self.and(MAGNITUDE)
    }

    /// `value` where the stream's tags match `guard`, and the stream elsewhere.
    pub fn select(
        self,
        guard: TagGuard,
        value: f32,
    ) -> VectorLogicTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER>
    where
        S: CanTransitionTo<stage::Logic>,
    {
        self.vector_logic_with_mode(
            LogicBinaryOpF32::BitAnd,
            BinaryArgMode::Mode11,
            Branched::imm(guard, value),
        )
    }

    /// Fixed point with `integer` bits before the point, saturated. An integer has 31.
    pub fn to_fixed(
        self,
        integer: u32,
    ) -> VectorFpToFxpTensor<'l, T, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER>
    where
        S: CanTransitionTo<stage::FpToFxp>,
    {
        self.vector_fp_to_fxp(integer)
    }

    /// The bits of every value. It takes no operator.
    pub fn bits(
        self,
    ) -> VectorTensor<'l, T, S, i32, Chip, Cluster, Slice, Time, Packet, Stash, VE_ORDER, FS, { Way8 }> {
        self.vector_reinterpret()
    }
}
