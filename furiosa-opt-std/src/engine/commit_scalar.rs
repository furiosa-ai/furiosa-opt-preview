//! Streams committed as a scalar that the caller is generic over.
//!
//! The Vector Engine holds `f32` and `i32`; data memory also holds narrower scalars. A
//! [`CommitScalar`] knows which of the two carries it and how that rounds to it, so
//! `stream.trim_as::<D, Kept>().commit_to(target)` is one pass for every `D`, casting only where `D`
//! is narrower.

use furiosa_mapping::*;

use crate::backend::Backend;
use crate::context::{Tu, TuContext};
use crate::engine::vector::scalar::VeScalar;
use crate::engine::{CanApplyCast, CanApplyCommitTrim, CanApplyTranspose, CommitTrimTensor};
use crate::scalar::{MaterializableScalar, Scalar, bf16, f8e4m3, f8e5m2};
use crate::tensor::memory::DmTensor;
use crate::tensor::tu::TuTensor;

/// A scalar that a pass can end in: one that the lanes hold, or one that the Cast Engine rounds them
/// to, but for `i4`, whose packet of eight is less than data memory writes at once.
pub trait CommitScalar: MaterializableScalar + sealed::Sealed {
    /// What the lanes of the pass hold.
    type Lane: VeScalar;

    /// How many values take eight bytes, the least that data memory writes at once.
    type Word: Count;

    /// See [`TuTensor::trim_as`].
    #[doc(hidden)]
    fn trim<'l, const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M, B: Backend>(
        stream: TuTensor<'l, T, P, Self::Lane, Chip, Cluster, Slice, Time, Packet, B>,
    ) -> CommitTrimTensor<'l, T, Self, Chip, Cluster, Slice, Time, Kept, B>
    where
        P: CanApplyCast + CanApplyCommitTrim;

    /// See [`TuTensor::pack_as`].
    #[doc(hidden)]
    fn pack<'l, const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, B: Backend>(
        stream: TuTensor<'l, T, P, Self::Lane, Chip, Cluster, Slice, Time, m![1 # 8], B>,
    ) -> CommitTrimTensor<
        'l,
        T,
        Self,
        Chip,
        Cluster,
        Slice,
        m![{ Time } / ({ Self::Word })],
        m![{ Time } % ({ Self::Word })],
        B,
    >
    where
        P: CanApplyCast + CanApplyTranspose;

    /// See [`TuTensor::turn_as`].
    #[doc(hidden)]
    fn turn<'l, const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, OutTime: M, Kept: M, B: Backend>(
        stream: TuTensor<'l, T, P, Self::Lane, Chip, Cluster, Slice, Time, Packet, B>,
    ) -> CommitTrimTensor<'l, T, Self, Chip, Cluster, Slice, OutTime, Kept, B>
    where
        P: CanApplyCast + CanApplyTranspose;

    /// See [`DmTensor::round_to`].
    #[doc(hidden)]
    fn round<const T: Tu, Chip: M, Cluster: M, Slice: M, Element: M, B: Backend>(
        unit: &mut TuContext<T>,
        tensor: DmTensor<Self::Lane, Chip, Cluster, Slice, Element, B>,
    ) -> DmTensor<Self, Chip, Cluster, Slice, Element, B>;
}

/// `$cast` is `held` for a scalar the lanes hold as it is, and `narrower` for one they round to;
/// `$flit` counts the scalar's values in 32 bytes.
macro_rules! impl_commit_scalar {
    ($D:ident, $Lane:ident, $cast:ident, $flit:tt) => {
        impl sealed::Sealed for $D {}

        impl CommitScalar for $D {
            type Lane = $Lane;
            type Word = Broadcast<{ 64 / <$D as Scalar>::BITS }>;

            fn trim<'l, const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Kept: M, B: Backend>(
                stream: TuTensor<'l, T, P, $Lane, Chip, Cluster, Slice, Time, Packet, B>,
            ) -> CommitTrimTensor<'l, T, Self, Chip, Cluster, Slice, Time, Kept, B>
            where
                P: CanApplyCast + CanApplyCommitTrim,
            {
                impl_commit_scalar!(@$cast stream, $D, m![{ Packet } # $flit]).commit_trim::<Kept>()
            }

            fn pack<'l, const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, B: Backend>(
                stream: TuTensor<'l, T, P, $Lane, Chip, Cluster, Slice, Time, m![1 # 8], B>,
            ) -> CommitTrimTensor<
                'l,
                T,
                Self,
                Chip,
                Cluster,
                Slice,
                m![{ Time } / ({ Self::Word })],
                m![{ Time } % ({ Self::Word })],
                B,
            >
            where
                P: CanApplyCast + CanApplyTranspose,
            {
                impl_commit_scalar!(@$cast stream, $D, m![1 # $flit])
                    .transpose::<
                        m![{ Time } / ({ Self::Word })],
                        m![{ Time } % ({ Self::Word }) # $flit],
                    >()
                    .commit_trim()
            }

            fn turn<'l, const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, OutTime: M, Kept: M, B: Backend>(
                stream: TuTensor<'l, T, P, $Lane, Chip, Cluster, Slice, Time, Packet, B>,
            ) -> CommitTrimTensor<'l, T, Self, Chip, Cluster, Slice, OutTime, Kept, B>
            where
                P: CanApplyCast + CanApplyTranspose,
            {
                impl_commit_scalar!(@$cast stream, $D, m![{ Packet } # $flit])
                    .transpose::<OutTime, m![{ Kept } # $flit]>()
                    .commit_trim::<Kept>()
            }

            fn round<const T: Tu, Chip: M, Cluster: M, Slice: M, Element: M, B: Backend>(
                unit: &mut TuContext<T>,
                tensor: DmTensor<$Lane, Chip, Cluster, Slice, Element, B>,
            ) -> DmTensor<Self, Chip, Cluster, Slice, Element, B> {
                const {
                    assert!(
                        Element::SIZE.is_multiple_of(8),
                        "a rounded slice holds whole packets of eight values"
                    )
                };
                impl_commit_scalar!(@round $cast unit, tensor, Element)
            }
        }
    };
    (@held $stream:ident, $D:ident, $Packet:ty) => {
        $stream
    };
    (@narrower $stream:ident, $D:ident, $Packet:ty) => {
        $stream.cast::<$D, $Packet>()
    };
    (@round held $unit:ident, $tensor:ident, $Element:ident) => {{
        let _ = $unit;
        $tensor
    }};
    (@round narrower $unit:ident, $tensor:ident, $Element:ident) => {
        $unit
            .begin($tensor.view())
            .fetch::<m![{ $Element } / 8], m![{ $Element } % 8]>()
            .collect::<m![{ $Element } / 8], m![{ $Element } % 8]>()
            .trim_as::<Self, m![{ $Element } % 8]>()
            .commit()
    };
}

impl_commit_scalar!(i32, i32, held, 8);
impl_commit_scalar!(i16, i32, narrower, 16);
impl_commit_scalar!(i8, i32, narrower, 32);
impl_commit_scalar!(f32, f32, held, 8);
impl_commit_scalar!(bf16, f32, narrower, 16);
impl_commit_scalar!(f8e4m3, f32, narrower, 32);
impl_commit_scalar!(f8e5m2, f32, narrower, 32);

mod sealed {
    pub trait Sealed {}
}

impl<'l, const T: Tu, P, L: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    TuTensor<'l, T, P, L, Chip, Cluster, Slice, Time, Packet, B>
where
    P: CanApplyCast,
{
    /// The values `Kept` of every packet, rounded to `D`.
    pub fn trim_as<D: CommitScalar<Lane = L>, Kept: M>(
        self,
    ) -> CommitTrimTensor<'l, T, D, Chip, Cluster, Slice, Time, Kept, B>
    where
        P: CanApplyCommitTrim,
    {
        D::trim(self)
    }

    /// The packets turned and rounded to `D`: the lanes of one packet go to `OutTime`, and `Kept` of
    /// the packets, a [`Word`](CommitScalar::Word) at most, lie beside each other.
    pub fn turn_as<D: CommitScalar<Lane = L>, OutTime: M, Kept: M>(
        self,
    ) -> CommitTrimTensor<'l, T, D, Chip, Cluster, Slice, OutTime, Kept, B>
    where
        P: CanApplyTranspose,
    {
        D::turn(self)
    }
}

impl<'l, const T: Tu, P, L: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, B: Backend>
    TuTensor<'l, T, P, L, Chip, Cluster, Slice, Time, m![1 # 8], B>
where
    P: CanApplyCast + CanApplyTranspose,
{
    /// The first value of every packet, rounded to `D` and packed by the
    /// [`Word`](CommitScalar::Word), as a reduction over the lanes leaves one. The packet is spelled
    /// `m![1 # 8]`, which [`pad`](crate::prelude::VectorTensor::pad) makes.
    pub fn pack_as<D: CommitScalar<Lane = L>>(
        self,
    ) -> CommitTrimTensor<'l, T, D, Chip, Cluster, Slice, m![{ Time } / ({ D::Word })], m![{ Time } % ({ D::Word })], B>
    {
        D::pack(self)
    }
}

impl<L: VeScalar, Chip: M, Cluster: M, Slice: M, Element: M, B: Backend> DmTensor<L, Chip, Cluster, Slice, Element, B> {
    /// The tensor rounded to `D`, in one pass of `unit`; none where `D` is what it already holds.
    /// A slice holds whole packets of eight values, whichever `D` is.
    ///
    /// ```compile_fail,E0080
    /// # #![feature(adt_const_params)]
    /// use furiosa_opt_std::prelude::*;
    /// axes![Half = 4];
    /// fn round(device: &mut Device, half: DmTensor<f32, m![1], m![1], m![64], m![Half]>) {
    ///     let _: DmTensor<f32, _, _, _, _> = half.round_to(&mut device.main);
    /// }
    /// let mut device = Device::new(Topology { chips: 1, pes: 1 }).unwrap();
    /// round(&mut device, DmTensor::new());
    /// ```
    pub fn round_to<D: CommitScalar<Lane = L>, const T: Tu>(
        self,
        unit: &mut TuContext<T>,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element, B> {
        D::round(unit, self)
    }
}

#[cfg(all(test, not(backend = "npu")))]
mod tests {
    use crate::prelude::*;

    axes![Lane = 64, Row = 8, Width = 8];

    type Values<D> = DmTensor<D, m![1], m![1], m![Lane], m![Row, Width]>;

    /// Small whole numbers, which every scalar holds exactly.
    fn values<L: VeScalar>(value: impl Fn(usize) -> L) -> Values<L> {
        DmTensor::from_parts(Tensor::from_vec((0..Values::<L>::Mapping::SIZE).map(value)))
    }

    fn read<D: MaterializableScalar, S: M, E: M>(tensor: &DmTensor<D, m![1], m![1], S, E>) -> Vec<D> {
        tensor.inner.clone().into_vec()
    }

    /// Every way to commit `D` keeps the values of its lanes, wherever the pass ends.
    fn commits<D, L: VeScalar>(value: impl Fn(usize) -> L, cast: impl Fn(L) -> D)
    where
        D: CommitScalar<Lane = L>,
    {
        let mut device: Device = Device::new(Topology { chips: 1, pes: 1 }).unwrap();
        let input = values(|at| value(at % 7));
        let lanes = read(&input);
        let want: Vec<D> = lanes.iter().map(|&lane| cast(lane)).collect();
        macro_rules! stream {
            ($unit:ident, $input:expr) => {
                (device.$unit.begin($input.view()))
                    .fetch::<m![Row], m![Width]>()
                    .collect::<m![Row], m![Width]>()
            };
        }

        let own: Values<D> = stream!(main, input).trim_as::<D, m![Width]>().commit_to(());
        assert_eq!(read(&own), want);

        // A view takes the whole pass, or its leading rows and keeps the others.
        let mut part: Values<D> = DmTensor::from_parts(Tensor::splat(D::ZERO));
        stream!(sub, input)
            .trim_as::<D, m![Width]>()
            .commit_to((part.view_mut(), Leading::<m![Row]>::new(3)));
        let kept = |at: usize| if at % 64 < 24 { want[at] } else { D::ZERO };
        assert_eq!(read(&part), (0..want.len()).map(kept).collect::<Vec<_>>());
        stream!(main, input)
            .trim_as::<D, m![Width]>()
            .commit_to(part.view_mut());
        assert_eq!(read(&part), want);

        // The lanes go to packets, a word of rows in each.
        type Words<D> = m![Row / ({ <D as CommitScalar>::Word })];
        type InWord<D> = m![Row % ({ <D as CommitScalar>::Word })];
        let turned: DmTensor<D, m![1], m![1], m![Lane], m![{ Words<D> }, Width, { InWord<D> }]> = stream!(main, input)
            .turn_as::<D, m![{ Words<D> }, Width], InWord<D>>()
            .commit();
        let word = D::Word::SIZE;
        let turn = |at: usize| {
            let (row, lane) = (at % 64 / (8 * word) * word + at % word, at / word % 8);
            want[at / 64 * 64 + row * 8 + lane]
        };
        assert_eq!(read(&turned), (0..want.len()).map(turn).collect::<Vec<_>>());

        let firsts: DmTensor<L, m![1], m![1], m![Lane], m![Row, 1 # 8]> = DmTensor::from_parts(Tensor::from_vec(
            (0..4096).map(|at| value(if at % 8 == 0 { at / 8 % 7 } else { 99 })),
        ));
        let packed: DmTensor<D, m![1], m![1], m![Lane], m![Row]> = (device.main.begin(firsts.view()))
            .fetch::<m![Row], m![1 # 8]>()
            .collect::<m![Row], m![1 # 8]>()
            .pack_as::<D>()
            .commit();
        let first = |at: usize| cast(value(at % 7));
        assert_eq!(read(&packed), (0..512).map(first).collect::<Vec<_>>());

        assert_eq!(read(&round::<D, _>(&mut device.sub, input)), want);
    }

    /// Generic over the backend as well.
    fn round<D: CommitScalar, B: Backend>(
        unit: &mut TuContext<{ Tu::Sub }>,
        input: DmTensor<D::Lane, m![1], m![1], m![Lane], m![Row, Width], B>,
    ) -> DmTensor<D, m![1], m![1], m![Lane], m![Row, Width], B> {
        input.round_to(unit)
    }

    #[test]
    fn commits_every_scalar() {
        commits::<f32, _>(|at| at as f32, |lane| lane);
        commits::<bf16, _>(|at| at as f32, bf16::from_f32);
        commits::<f8e4m3, _>(|at| at as f32, f8e4m3::from_f32);
        commits::<f8e5m2, _>(|at| at as f32, f8e5m2::from_f32);
        commits::<i32, _>(|at| at as i32, |lane| lane);
        commits::<i16, _>(|at| at as i32, |lane| lane as i16);
        commits::<i8, _>(|at| at as i32, |lane| lane as i8);
    }
}
