//! Collect Engine: packet normalization to flit-sized chunks.
//!
//! Normalizes a `FetchTensor` or `SwitchTensor` packet to exactly one flit
//! (`FLIT_BYTES`). Pads to flit-aligned boundary, then splits: inner 32 bytes
//! become `Packet2`, outer flit portion is absorbed into `Time2`.
//!
//! Also home to the terminating moves from `CollectTensor`:
//! - `to_trf`: store to the Tensor Register File.
//! - `to_vrf`: store to the Vector Register File.

use furiosa_mapping::*;
use furiosa_opt_lower::{
    CollectInput, ToTrfError, ToTrfInput, ToVrfInput, config_collect, config_to_trf, config_to_vrf,
};
use furiosa_opt_macro::primitive;
use std::marker::PhantomData;

use crate::backend::{Backend, Cpu, Npu};
use crate::constraints;
use crate::context::*;
use crate::engine::vector::scalar::VeScalar;
use crate::engine::{CanApplyCollect, CanApplyToTrf, CanApplyToVrf};
use crate::runtime::CurrentBackend;
use crate::scalar::*;
use crate::tensor::Tensor;
use crate::tensor::memory::{HbmTensor, TrfTensor, VrfTensor};
use crate::tensor::tu::{Position, TuTensor};

/// After the switch engine's collect engine (32-byte packet normalized).
#[derive(Debug)]
pub struct PositionCollect;

impl Position for PositionCollect {}

/// Tensor after collect engine: packet is exactly 32 bytes (one flit).
pub type CollectTensor<'l, const T: Tu, D, Chip, Cluster, Slice, Time, Packet, B = CurrentBackend> =
    TuTensor<'l, { T }, PositionCollect, D, Chip, Cluster, Slice, Time, Packet, B>;

impl<'l, const T: Tu, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    CollectTensor<'l, T, D, Chip, Cluster, Slice, Time, Packet, B>
{
    fn check_constraints() {
        constraints::assert_cluster_size::<Cluster>();
        constraints::assert_slice_size::<Slice>();
        constraints::assert_packet_one_flit::<D, Packet>();
    }

    #[doc(hidden)]
    pub fn new(device: &'l mut TuContext<{ T }>, inner: Tensor<D, Self::Mapping, B>) -> Self {
        Self::check_constraints();

        Self {
            device,
            inner,
            _position: PhantomData,
            written: None,
        }
    }
}

// ANCHOR: collect_impl
impl<'l, const T: Tu, P: CanApplyCollect, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, B>
{
    /// Normalizes packet to exactly 32 bytes (one flit).
    ///
    /// Pads to flit-aligned boundary, then splits: inner 32 bytes become
    /// `Packet2`, outer flit portion is absorbed into `Time2`. For packets
    /// already ≤ 32 bytes, only padding is added.
    #[primitive(TuTensor::collect)]
    pub fn collect<Time2: M, Packet2: M>(self) -> CollectTensor<'l, T, D, Chip, Cluster, Slice, Time2, Packet2, B> {
        verify_collect::<D, Time, Packet, Time2, Packet2>();
        CollectTensor::new(self.device, self.inner.transpose(false))
    }
}
// ANCHOR_END: collect_impl

// ANCHOR: collect_to_trf
impl<'l, const T: Tu, P: CanApplyToTrf, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, B>
{
    /// Stores to the tensor register file.
    #[primitive(TuTensor::to_trf)]
    pub fn to_trf<Lane: M, Element: M>(self) -> TrfTensor<D, Chip, Cluster, Slice, Lane, Element, B> {
        verify_to_trf::<D, Lane, Time, Packet, Element>();
        TrfTensor::new(self.inner.transpose(false))
    }

    /// Stores the live prefix of a Time axis, clamped to its static capacity; the register file
    /// past it holds unspecified values (zero here), so only rows below the count may be read.
    #[primitive(TuTensor::to_trf_prefix)]
    pub fn to_trf_prefix<Row: M, Lane: M, Element: M>(
        self,
        count: usize,
    ) -> TrfTensor<D, Chip, Cluster, Slice, Lane, Element, B> {
        verify_to_trf::<D, Lane, Time, Packet, Element>();
        let mut inner = Tensor::zeroed();
        for row in 0..count.min(Row::SIZE) {
            inner
                .view_mut()
                .tile_derived::<Row, 1>(row)
                .transpose(self.inner.view().tile_derived::<Row, 1>(row), false);
        }
        TrfTensor::new(inner)
    }
}

impl<'l, const T: Tu, P: CanApplyToTrf, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, Cpu>
{
    /// Stores a per-cluster live prefix of a Time axis, clamped to its static capacity; the
    /// register file past each cluster's count holds unspecified values (zero here).
    #[primitive(TuTensor::to_trf_prefix_cluster)]
    pub fn to_trf_prefix_cluster<Row: M, Lane: M, Element: M, Lengths: M>(
        self,
        counts: &HbmTensor<i32, Chip, Lengths, Cpu>,
    ) -> TrfTensor<D, Chip, Cluster, Slice, Lane, Element, Cpu> {
        verify_to_trf_prefix_cluster::<D, Cluster, Lane, Time, Packet, Element, Lengths>();
        let counts = counts.view().to_vec();
        let chip_live = Chip::SIZE > 1 && !Chip::to_value().is_broadcast();
        let chips = if chip_live { Chip::SIZE } else { 1 };
        let mut inner = Tensor::zeroed();
        for chip in 0..chips {
            for cluster in 0..Cluster::SIZE {
                let count = usize::try_from(counts[chip * Cluster::SIZE + cluster])
                    .unwrap_or(0)
                    .min(Row::SIZE);
                for row in 0..count {
                    match (chip_live, Cluster::SIZE > 1) {
                        (true, true) => inner
                            .view_mut()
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
                        (true, false) => inner
                            .view_mut()
                            .tile_derived::<Chip, 1>(chip)
                            .tile_derived::<Row, 1>(row)
                            .transpose(
                                self.inner
                                    .view()
                                    .tile_derived::<Chip, 1>(chip)
                                    .tile_derived::<Row, 1>(row),
                                false,
                            ),
                        (false, true) => inner
                            .view_mut()
                            .tile_derived::<Cluster, 1>(cluster)
                            .tile_derived::<Row, 1>(row)
                            .transpose(
                                self.inner
                                    .view()
                                    .tile_derived::<Cluster, 1>(cluster)
                                    .tile_derived::<Row, 1>(row),
                                false,
                            ),
                        (false, false) => inner
                            .view_mut()
                            .tile_derived::<Row, 1>(row)
                            .transpose(self.inner.view().tile_derived::<Row, 1>(row), false),
                    }
                }
            }
        }
        TrfTensor::new(inner)
    }
}

impl<'l, const T: Tu, P: CanApplyToTrf, D: Scalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    TuTensor<'l, T, P, D, Chip, Cluster, Slice, Time, Packet, Npu>
{
    /// Stores a per-cluster live prefix of a Time axis on the device.
    #[primitive(TuTensor::to_trf_prefix_cluster)]
    pub fn to_trf_prefix_cluster<Row: M, Lane: M, Element: M, Lengths: M>(
        self,
        _counts: &HbmTensor<i32, Chip, Lengths, Npu>,
    ) -> TrfTensor<D, Chip, Cluster, Slice, Lane, Element, Npu> {
        verify_to_trf_prefix_cluster::<D, Cluster, Lane, Time, Packet, Element, Lengths>();
        panic!("a per-cluster prefix is read on the device, not by the host")
    }
}

fn verify_to_trf_prefix_cluster<D: Scalar, Cluster: M, Lane: M, Time: M, Packet: M, Element: M, Lengths: M>() {
    assert!(
        Cluster::SIZE == 1 || !Cluster::to_value().is_broadcast(),
        "per-cluster prefix requires a non-broadcast Cluster axis"
    );
    assert!(
        Lengths::to_value().has_no_padding() && Lengths::SIZE == Cluster::SIZE,
        "per-cluster prefix counts must hold one unpadded i32 per cluster"
    );
    verify_to_trf::<D, Lane, Time, Packet, Element>();
}
// ANCHOR_END: collect_to_trf

// ANCHOR: collect_to_vrf
impl<'l, P: CanApplyToVrf, D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    TuTensor<'l, { Tu::Sub }, P, D, Chip, Cluster, Slice, Time, Packet, B>
{
    /// Stores to the vector register file.
    #[primitive(TuTensor::to_vrf)]
    pub fn to_vrf<Element: M>(self) -> VrfTensor<D, Chip, Cluster, Slice, Element, B> {
        verify_to_vrf::<D, Time, Packet, Element>();
        VrfTensor::new(self.inner.transpose(false))
    }
}

impl<'l, P: CanApplyToVrf, D: VeScalar, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, B: Backend>
    TuTensor<'l, { Tu::Main }, P, D, Chip, Cluster, Slice, Time, Packet, B>
{
    /// Stores to the vector register file, occupying the sub context the write runs through.
    ///
    /// The borrow lasts the statement. How long the *register* stays occupied is the compiler's
    /// allocation to make, so the returned [`VrfTensor`] keeps no borrow.
    #[primitive(TuTensor::to_vrf_from_main)]
    pub fn to_vrf<Element: M>(
        self,
        _sub: &mut TuContext<{ Tu::Sub }>,
    ) -> VrfTensor<D, Chip, Cluster, Slice, Element, B> {
        verify_to_vrf::<D, Time, Packet, Element>();
        VrfTensor::new(self.inner.transpose(false))
    }
}
// ANCHOR_END: collect_to_vrf

/// Validates the Collect engine via [`furiosa_opt_lower::config_collect`] (packet / time rules
/// documented there).
pub(crate) fn verify_collect<D: Scalar, Time: M, Packet: M, Time2: M, Packet2: M>() {
    config_collect(CollectInput {
        in_time: Time::to_value(),
        in_packet: Packet::to_value(),
        out_time: Time2::to_value(),
        out_packet: Packet2::to_value(),
        element_bits: D::BITS,
    })
    .unwrap_or_else(|message| panic!("{message}"));
}

/// Validates `to_vrf` via [`furiosa_opt_lower::config_to_vrf`] (element rule documented there).
pub(crate) fn verify_to_vrf<D: Scalar, Time: M, Packet: M, Element: M>() {
    config_to_vrf(ToVrfInput {
        stream_time: Time::to_value(),
        stream_packet: Packet::to_value(),
        vrf_element: Element::to_value(),
        element_bits: D::BITS,
    })
    .unwrap_or_else(|error| panic!("{error}"));
}

/// Total TRF capacity in bytes: 8 lanes x 2 banks x 128 rows x 32 bytes. Where a tensor lands in the
/// register file is the compiler's to decide, so this is the only capacity the frontend checks.
pub const TRF_CAPACITY_BYTES: usize = 65_536;

/// Validates `to_trf` via [`furiosa_opt_lower::config_to_trf`] (lane / capacity / element rules
/// documented there).
pub(crate) fn verify_to_trf<D: Scalar, Lane: M, Time: M, Packet: M, Element: M>() {
    config_to_trf(ToTrfInput {
        stream_lane: Lane::to_value(),
        stream_time: Time::to_value(),
        stream_packet: Packet::to_value(),
        trf_element: Element::to_value(),
        capacity: TRF_CAPACITY_BYTES,
        element_bits: D::BITS,
    })
    .unwrap_or_else(|error| match error {
        ToTrfError::ExceedsCapacity {
            total_bytes,
            lanes,
            per_lane_bytes,
            capacity,
        } => panic!(
            "TRF data ({total_bytes} bytes = {lanes} lanes x {per_lane_bytes} bytes) \
             exceeds the tensor register file capacity ({capacity} bytes)"
        ),
        other => panic!("{other}"),
    });
}
