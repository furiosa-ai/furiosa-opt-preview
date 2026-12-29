//! The Vector Engine's operators as methods of the stream: `x.narrow().mul(&gain).exp().widen()`.
//!
//! - Each method is the `vector_*` stage that computes it, or the few that do, under the operator's
//!   own name: a pass written with them is the pass written with the stages, and one that the engine
//!   cannot run in order does not compile.
//! - An operand is a constant, a `&VrfTensor`, [`Stash`](crate::prelude::Stash) or a
//!   [`Branched`](crate::prelude::Branched) of them.
//! - Arithmetic in `f32` runs four lanes wide, between [`narrow`](super::VectorTensor::narrow) and
//!   [`widen`](super::VectorTensor::widen), or [`first`](super::VectorTensor::first) and
//!   [`pad`](super::VectorTensor::pad) where the last four lanes are padding. Bits, bounds and a last
//!   sum take all eight.
//! - A pass has one unit for each operator. `add` and `sub` share one, and so do `and` and `select`.

#![expect(
    clippy::should_implement_trait,
    reason = "an operator takes a stage of the engine, so a stream has it at most once, unlike a value"
)]

/// Operators of one operand beside the stream of `$D`, `$W` lanes wide.
macro_rules! binary {
    ($D:ident, $W:ident; $($(#[$doc:meta])* $name:ident: $Next:ident = $stage:ident($op:expr);)+) => {$(
        $(#[$doc])*
        pub fn $name<By>(
            self,
            operand: By,
        ) -> VectorTensor<
            'l, T, stage::$Next, $D, Chip, Cluster, Slice, Time, Packet, By::Next, VE_ORDER, stage::Standalone, { $W },
        >
        where
            S: CanTransitionTo<stage::$Next>,
            By: IntoBranchedOperand<$D, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
                + StashTransition<Stash, $D, { $W }>,
        {
            self.$stage($op, operand)
        }
    )+};
}

mod fixed;
mod float;
mod lanes;
mod pair;

#[cfg(all(test, not(backend = "npu")))]
mod tests {
    use crate::prelude::*;

    axes![Lane = 64, Packet = 8, Side = 2];

    const FLOATS: [f32; 8] = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    const WORDS: [i32; 8] = [-9, -1, 0, 1, 2, 3, 100, i32::MAX];

    /// The first packet of a pass that reads `$input` in every slice.
    macro_rules! pass {
        ($input:expr, $x:ident => $pass:expr) => {{
            let mut device: Device = Device::new(Topology { chips: 1, pes: 1 }).unwrap();
            let stream: CollectTensor<'_, _, _, m![1], m![1], m![Lane], m![1], m![Packet]> =
                CollectTensor::new(&mut device.main, Tensor::from_vec($input.repeat(64)));
            let $x = stream.vector_init();
            let output = $pass.vector_final().inner.into_vec();
            <[_; 8]>::try_from(&output[..8]).unwrap()
        }};
    }

    /// [`pass!`] over two packets that stream as a pair.
    macro_rules! pair {
        ($first:expr, $second:expr, $x:ident => $pass:expr) => {{
            let mut device: Device = Device::new(Topology { chips: 1, pes: 1 }).unwrap();
            let stream: CollectTensor<'_, _, _, m![1], m![1], m![Lane], m![Side], m![Packet]> = CollectTensor::new(
                &mut device.main,
                Tensor::from_vec([$first, $second].concat().repeat(64)),
            );
            let $x = stream.vector_init().vector_intra_slice_unzip::<Side, m![1]>();
            let output = $pass.vector_final().inner.into_vec();
            <[_; 8]>::try_from(&output[..8]).unwrap()
        }};
    }

    #[track_caller]
    fn assert_close(got: [f32; 8], want: [f32; 8]) {
        let close =
            |(got, want): (&f32, &f32)| got.to_bits() == want.to_bits() || (got - want).abs() <= want.abs() * 1e-5;
        assert!(got.iter().zip(&want).all(close), "{got:?} for {want:?}");
    }

    /// Arithmetic takes each operand on the side that the method names.
    #[test]
    fn computes_floats_four_lanes_wide() {
        macro_rules! check {
            ($($x:ident => $pass:expr, $scalar:expr;)+) => {$(
                let got = pass!(FLOATS, x => { let $x = x.plain().narrow(); $pass.widen() });
                assert_close(got, FLOATS.map($scalar));
            )+};
        }
        check! {
            x => x.mul(3.0).mul1(5.0), |x| x * 15.0;
            x => x.add(3.0), |x| x + 3.0;
            x => x.sub(3.0), |x| x - 3.0;
            x => x.rsub(3.0), |x| 3.0 - x;
            x => x.mul_add(-3.0, 7.0), |x| 7.0 - 3.0 * x;
            x => x.stash().exp().mul(Stash), |x| x.exp() * x;
            x => x.neg_exp(), |x| (-x).exp();
            x => x.ln(), f32::ln;
            x => x.sqrt(), f32::sqrt;
            x => x.cos(), f32::cos;
            x => x.sin(), f32::sin;
            x => x.erf(), f32::erf;
            x => x.tanh(), f32::tanh;
            x => x.sigmoid(), |x| 1.0 / (1.0 + (-x).exp());
            x => x.square(), |x| x * x;
            x => x.rsqrt(), |x| 1.0 / x.sqrt();
            x => x.div(4.0), |x| x / 4.0;
            x => x.rdiv(4.0), |x| 4.0 / x;
        }
    }

    #[test]
    fn computes_floats_eight_lanes_wide() {
        let signed = FLOATS.map(|x| 2.0 - x);
        macro_rules! check {
            ($($x:ident => $pass:expr, $scalar:expr;)+) => {$(
                assert_close(pass!(signed, x => { let $x = x.plain(); $pass }), signed.map($scalar));
            )+};
        }
        check! {
            x => x.abs().max(0.6), |x| x.abs().max(0.6);
            x => x.min(0.6), |x| x.min(0.6);
            x => x.plus(0.6), |x| x + 0.6;
            x => x.and(f32::from_bits(0x7f80_0000)), |x| f32::from_bits(x.to_bits() & 0x7f80_0000);
            x => x.or(-0.0), |x| -x.abs();
            x => x.xor(-0.0), |x| -x;
            x => x.bits().add(1).floats(), |x| f32::from_bits(x.to_bits().wrapping_add(1));
        }
        assert_eq!(
            pass!(FLOATS, x => x.plain().to_fixed(31)),
            FLOATS.map(|x| x.round() as i32)
        );
        assert_eq!(pass!(WORDS, x => x.plain().from_fixed(31)), WORDS.map(|x| x as f32));
        assert_close(
            pass!(FLOATS, x => x.scale(3.0).plain().plus(1.0)),
            FLOATS.map(|x| 3.0 * x + 1.0),
        );
    }

    #[test]
    fn computes_words() {
        macro_rules! check {
            ($($x:ident => $pass:expr, $scalar:expr;)+) => {$(
                assert_eq!(
                    pass!(WORDS, x => { let $x = x.plain(); $pass }),
                    WORDS.map($scalar),
                    stringify!($pass),
                );
            )+};
        }
        check! {
            x => x.and(6), |x| x & 6;
            x => x.or(6), |x| x | 6;
            x => x.xor(6), |x| x ^ 6;
            x => x.shl(3), |x| x << 3;
            x => x.shr(3), |x| (x as u32 >> 3) as i32;
            x => x.sar(3), |x| x >> 3;
            x => x.shl1(3), |x| x << 3;
            x => x.shr1(3), |x| (x as u32 >> 3) as i32;
            x => x.add(2), |x| x.wrapping_add(2);
            x => x.add_sat(2), |x| x.saturating_add(2);
            x => x.sub(2), |x| x - 2;
            x => x.sub_sat(i32::MAX), |x| x.saturating_sub(i32::MAX);
            x => x.rsub(2), |x| 2 - x;
            x => x.mul(3), |x| x.wrapping_mul(3);
            x => x.mul_fixed(1 << 30), |x| ((i64::from(x) + 1) >> 1) as i32;
            x => x.max(2), |x| x.max(2);
            x => x.min(2), |x| x.min(2);
            x => x.plus(2), |x| x.wrapping_add(2);
        }
    }

    /// A tagged value takes the guarded operand, and the others pass.
    #[test]
    fn selects_the_values_a_comparison_tags() {
        let small = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        let below = |bound| [Cmp::Less(bound), Cmp::False, Cmp::False, Cmp::False];
        assert_eq!(
            pass!(WORDS, x => x.compared(below(2)).select(small, 7)),
            WORDS.map(|x| if x < 2 { 7 } else { x }),
        );
        let below = |bound| [Cmp::Less(bound), Cmp::False, Cmp::False, Cmp::False];
        assert_eq!(
            pass!(FLOATS, x => x.compared(below(2.0)).select(small, 7.0)),
            FLOATS.map(|x| if x < 2.0 { 7.0 } else { x }),
        );
        assert_eq!(
            pass!(FLOATS, x => x.scale(2.0).compared(below(2.0)).select(small, 7.0)),
            FLOATS.map(|x| if 2.0 * x < 2.0 { 7.0 } else { 2.0 * x }),
        );
        assert_eq!(
            pass!(FLOATS, x => x.compared(below(2.0)).scale(Branched::imm(small, 3.0))),
            FLOATS.map(|x| if x < 2.0 { 3.0 * x } else { x }),
        );
        assert_eq!(pass!(FLOATS, x => x.plain().scale(3.0)), FLOATS.map(|x| 3.0 * x));
    }

    /// `first` drops the padded half of a packet, and `pad` puts it back.
    #[test]
    fn takes_the_first_lanes() {
        axes![Quad = 4];
        let mut device: Device = Device::new(Topology { chips: 1, pes: 1 }).unwrap();
        let input = DmTensor::<f32, m![1], m![1], m![Lane], m![Quad]>::from_parts(Tensor::from_vec(FLOATS.repeat(32)));
        let output: DmTensor<f32, m![1], m![1], m![Lane], m![Quad]> = (device.main.begin(input.view()))
            .fetch::<m![1], m![Quad]>()
            .collect::<m![1], m![Quad # 8]>()
            .vector_init()
            .plain()
            .first()
            .mul(2.0)
            .pad::<m![Quad # 8]>()
            .vector_final()
            .commit_trim::<m![Quad]>()
            .commit();
        assert_eq!(output.inner.into_vec(), FLOATS.map(|x| 2.0 * x).repeat(32));
    }

    /// `pad` takes the one value that a reduction leaves of a packet.
    #[test]
    fn pads_a_reduced_packet() {
        let largest = pass!(FLOATS, x => x
            .plain()
            .narrow()
            .reduce::<{ ReduceOp::Max }, Packet, m![1], m![1 # 4]>()
            .pad::<m![1 # 8]>());
        assert_eq!(largest[0], 6.0);
    }

    /// An operand of a pair belongs to its own stream, and a difference is the first less the second.
    #[test]
    fn joins_two_streams() {
        let (a, b) = (FLOATS, FLOATS.map(|x| 10.0 - x));
        let each = |join: fn(f32, f32) -> f32| std::array::from_fn(|lane| join(a[lane], b[lane]));
        assert_close(
            pair!(a, b, x => x.narrow().mul(2.0, ()).mul1((), 3.0).zip_add().widen()),
            each(|a, b| 2.0 * a + 3.0 * b),
        );
        assert_close(pair!(a, b, x => x.narrow().zip_sub().widen()), each(|a, b| a - b));
        assert_close(pair!(a, b, x => x.narrow().zip_mul().widen()), each(|a, b| a * b));
        assert_close(pair!(a, b, x => x.narrow().zip_div().widen()), each(|a, b| a / b));
        assert_close(
            pair!(a, b, x => x.narrow().mul(2.0, ()).widen().zip_add()),
            each(|a, b| 2.0 * a + b),
        );
        // The bits of positive integers order as the integers do.
        assert_eq!(
            pair!(a, b, x => x.to_fixed(31).floats().zip_max().bits()),
            std::array::from_fn(|lane| a[lane].round().max(b[lane].round()) as i32),
        );
        assert_close(pair!(a, b, x => x.zip_add()), each(|a, b| a + b));
        assert_close(pair!(a, b, x => x.zip_max()), each(f32::max));
        assert_close(
            pair!(a, b, x => x.zip_and()),
            each(|a, b| f32::from_bits(a.to_bits() & b.to_bits())),
        );
        assert_close(
            pair!(a, b, x => x.zip_or()),
            each(|a, b| f32::from_bits(a.to_bits() | b.to_bits())),
        );
        assert_close(
            pair!(a, b, x => x.bits().zip_or().floats()),
            each(|a, b| f32::from_bits(a.to_bits() | b.to_bits())),
        );

        let (a, b) = ([1, 2, 3, 4, 5, 6, 7, 8], [8, 6, 4, 2, 1, 3, 5, 7]);
        let each = |join: fn(i32, i32) -> i32| std::array::from_fn(|lane| join(a[lane], b[lane]));
        assert_close(
            pair!(a, b, x => x.add(10, 20).from_fixed(31).zip_add()),
            std::array::from_fn(|lane| (a[lane] + 10 + b[lane] + 20) as f32),
        );
        assert_eq!(pair!(a, b, x => x.zip_sub()), each(|a, b| a - b));
        assert_eq!(pair!(a, b, x => x.shl1(2, ()).zip_add()), each(|a, b| (a << 2) + b));
        assert_eq!(pair!(a, b, x => x.shr1((), 1).zip_add()), each(|a, b| a + (b >> 1)));
        assert_eq!(pair!(a, b, x => x.zip_and()), each(|a, b| a & b));
        assert_eq!(pair!(a, b, x => x.zip_or()), each(|a, b| a | b));
        assert_close(
            pair!(a, b, x => x.from_fixed(31).zip_add()),
            std::array::from_fn(|lane| (a[lane] + b[lane]) as f32),
        );
        let (half, quarter) = (1 << 30, 1 << 29);
        assert_eq!(
            pair!([half; 8], [half; 8], x => x.mul_fixed(half, quarter).zip_add()),
            [half / 2 + quarter / 2; 8],
        );
    }
}
