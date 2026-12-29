//! Builds deferred HBM scatters by declaring the indexed axis, payload, and index domain.

use super::gather::{BatchPrefix, Begin, IndexSource};
use super::*;
use crate::backend::indirect::IndexUnit;
use furiosa_opt_lower::{
    DmPlacement, IndexMapping, ScatterPayload, SpmPlacement, scatter_payload, validate_index_chip,
    validate_scatter_payload, validate_scatter_updates, validate_spm_indirect_index,
};
use std::num::NonZeroUsize;

/// A deferred scatter whose `Stage` determines whether an index is available.
#[primitive(ScatterPlan)]
pub struct ScatterPlan<
    'd,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    Stage,
    B: Backend = CurrentBackend,
> where
    Stage: ScatterStage<B>,
{
    destination: Destination<'d, D, Chip, DstElement, B>,
    /// The destination payload and indexed-axis stride.
    payload: ScatterPayload,
    index: Stage::IndexTensor<'d>,
    prefix: Option<BatchPrefix<'d, B>>,
    _marker: PhantomData<(IndexedAxis, Payload)>,
}

impl<'d, D: Scalar, Chip: M, DstElement: M, IndexedAxis: M, Payload: M, Stage, B: Backend> std::fmt::Debug
    for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Stage, B>
where
    Stage: ScatterStage<B>,
    Stage::IndexTensor<'d>: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScatterPlan")
            .field("destination", &self.destination)
            .field("payload", &self.payload)
            .field("index", &self.index)
            .field("prefix", &self.prefix)
            .field("_marker", &self._marker)
            .finish()
    }
}

enum Destination<'d, D: Scalar, Chip: M, Element: M, B: Backend> {
    /// Written by device DMA alone, so it need not span every chip.
    View(HbmTensorViewMut<'d, D, Chip, Element, B, SomeChips>),
    /// Slice blocks from the selected entry onward, so indices cannot reach the blocks before it.
    Slice(&'d mut [HbmTensor<D, Chip, Element, B>]),
}

impl<D: Scalar, Chip: M, Element: M, B: Backend> std::fmt::Debug for Destination<'_, D, Chip, Element, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::View(view) => f.debug_tuple("View").field(view).finish(),
            Self::Slice(blocks) => f.debug_tuple("Slice").field(blocks).finish(),
        }
    }
}

/// Values available at each scatter stage.
#[doc(hidden)]
pub trait ScatterStage<B: Backend> {
    /// The index tensor this stage reads for `'l`, or `()` before one is supplied.
    type IndexTensor<'l>;
}

/// A stage with an index, ready to run.
#[doc(hidden)]
pub trait IndexedScatter<B: Backend>: ScatterStage<B> {}

/// SPM positions over `Domain`, the named cluster axes followed by the index list.
#[doc(hidden)]
pub struct WithPositions<IdxAxes, Domain>(PhantomData<(IdxAxes, Domain)>);

impl<IdxAxes, Domain> std::fmt::Debug for WithPositions<IdxAxes, Domain> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("WithPositions").field(&self.0).finish()
    }
}

/// Byte offsets held in HBM; leading singleton tile padding peels to derive the domain.
#[doc(hidden)]
pub struct WithByteOffsets<IdxChip, IdxElem>(PhantomData<(IdxChip, IdxElem)>);

impl<IdxChip, IdxElem> std::fmt::Debug for WithByteOffsets<IdxChip, IdxElem> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("WithByteOffsets").field(&self.0).finish()
    }
}

impl<B: Backend> ScatterStage<B> for Begin {
    type IndexTensor<'l> = ();
}

impl<IdxAxes: M, Domain: M, B: Backend> ScatterStage<B> for WithPositions<IdxAxes, Domain> {
    type IndexTensor<'l> = ScatterIndexTensor<Tensor<i32, IdxAxes, B>>;
}

impl<IdxChip: M, IdxElem: M, B: Backend> ScatterStage<B> for WithByteOffsets<IdxChip, IdxElem> {
    type IndexTensor<'l> = ScatterIndexTensor<HbmTensorView<'l, i32, IdxChip, IdxElem, B>>;
}

impl<IdxAxes: M, Domain: M, B: Backend> IndexedScatter<B> for WithPositions<IdxAxes, Domain> {}

impl<IdxChip: M, IdxElem: M, B: Backend> IndexedScatter<B> for WithByteOffsets<IdxChip, IdxElem> {}

/// The index tensor carried by a scatter plan, with the unit its values count in.
#[derive(Debug)]
pub struct ScatterIndexTensor<Source> {
    tensor: Source,
    unit: IndexUnit,
    /// The index domain, checked against the declaration.
    domain: Mapping,
}

/// Returns the index domain, checking it against `Domain`.
fn declared_domain<Domain: M>(index: IndexMapping<'_>) -> Mapping {
    let domain = index.domain().unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        domain,
        Domain::to_value().normalize(),
        "scatter domain must be the one the index carries"
    );
    domain
}

impl<'d, D: Scalar, Chip: M, DstElement: M, B: Backend> HbmTensorViewMut<'d, D, Chip, DstElement, B, AllChips> {
    /// Starts a staged scatter of fixed payloads into a native byte allocation.
    /// Byte offsets supplied to the plan must select aligned, disjoint windows within its capacity.
    #[primitive(HbmTensorViewMut::scatter_buffer)]
    pub fn scatter_buffer(
        _buffer: &'d mut crate::HbmBuffer<B>,
    ) -> ScatterPlan<'d, D, Chip, DstElement, Identity, DstElement, Begin, B> {
        panic!("native buffer scatter requires device execution");
    }
}

impl<'d, D: Scalar, Chip: M, DstElement: M, B: Backend, Chips> HbmTensorViewMut<'d, D, Chip, DstElement, B, Chips> {
    /// Starts a scatter through `IndexedAxis`, writing `Payload` per index entry.
    /// `Payload` describes one update entry, including padding.
    #[primitive(HbmTensorViewMut::scatter)]
    pub fn scatter<IndexedAxis: M, Payload: M>(
        self,
    ) -> ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Begin, B> {
        let payload = scatter_payload(&DstElement::to_value(), &IndexedAxis::to_value())
            .unwrap_or_else(|error| panic!("{error}"));
        validate_scatter_payload(&Payload::to_value(), &payload).unwrap_or_else(|error| panic!("{error}"));
        ScatterPlan {
            destination: Destination::View(HbmTensorViewMut {
                inner: self.inner,
                chips: PhantomData,
            }),
            payload,
            index: (),
            prefix: None,
            _marker: PhantomData,
        }
    }
}

impl<'d, D: Scalar, Chip: M, DstElement: M, IndexedAxis: M, Payload: M, Stage: ScatterStage<B>, B: Backend>
    ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Stage, B>
{
    /// Addresses indices relative to the selected runtime slice entry.
    #[primitive(ScatterPlan::entry)]
    pub fn entry(mut self, entry: usize) -> Self {
        match &mut self.destination {
            Destination::Slice(blocks) => {
                assert!(entry < blocks.len(), "table entry {entry} exceeds allocated entries");
                *blocks = &mut std::mem::take(blocks)[entry..];
            }
            Destination::View(_) => panic!("an entry offset requires slice storage"),
        }
        self
    }

    /// Runs the scatter without the device's check of each offset against the slice.
    ///
    /// # Safety
    /// Every offset the scatter writes must address a whole payload within one block of the slice
    /// from the selected entry onward.
    #[primitive(ScatterPlan::unchecked)]
    pub unsafe fn unchecked(self) -> Self {
        assert!(
            matches!(self.destination, Destination::Slice(_)),
            "only a slice scatter checks its offsets"
        );
        self
    }
}

impl<'d, D: Scalar, Chip: M, DstElement: M, IndexedAxis: M, Payload: M, Source, Stage, B: Backend>
    ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Stage, B>
where
    Stage: IndexedScatter<B, IndexTensor<'d> = ScatterIndexTensor<Source>>,
    Source: IndexSource<B>,
{
    /// Runs the scatter, consuming the DM tensor it takes the values from.
    #[primitive(ScatterPlan::from_dm)]
    pub fn from_dm<Cluster: M, Slice: M, Element: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        updates: DmTensor<D, Chip, Cluster, Slice, Element, B>,
    ) where
        D: MaterializableScalar,
    {
        self.from_dm_view(dma, updates.view());
    }

    /// Runs the scatter from a DM view, checking that it supplies `Payload` once per domain entry.
    #[primitive(ScatterPlan::from_dm_view)]
    pub fn from_dm_view<'u, Cluster: M, Slice: M, Element: M>(
        self,
        dma: &mut DmaContext<{ Dma::Tensor }, B>,
        updates: DmTensorView<'u, D, Chip, Cluster, Slice, Element, B>,
    ) where
        D: MaterializableScalar,
    {
        let domain = self.index.domain.clone();
        let declared_payload = Payload::to_value();
        validate_scatter_updates(
            DmPlacement {
                cluster: &Cluster::to_value(),
                slice: &Slice::to_value(),
                element: &Element::to_value(),
            },
            &declared_payload,
            &domain,
        )
        .unwrap_or_else(|error| panic!("{error}"));

        let updates = updates.inner.read();
        let indices = self.index.tensor.read(dma);
        let lengths = self.prefix.as_ref().map(|prefix| prefix.read(dma));
        let write = || crate::backend::ScatterWrite {
            unit: self.index.unit,
            prefix: self
                .prefix
                .as_ref()
                .zip(lengths.as_ref())
                .map(|(prefix, lengths)| prefix.with(lengths)),
        };
        let chip = Chip::to_value();
        match self.destination {
            Destination::View(destination) => {
                destination.write(dma, |mut destination| {
                    let mut output = destination.read();
                    B::scatter_table::<D, m![{ Chip }, { Cluster }, { Slice }, { Element }], Source::Axes>(
                        &updates.inner,
                        &mut output.inner,
                        &indices.inner,
                        &<m![{ Chip }, { DstElement }]>::to_value(),
                        &IndexedAxis::to_value(),
                        &domain,
                        &chip,
                        write(),
                    );
                    destination.transpose(output.view(), false);
                });
            }
            Destination::Slice(blocks) => {
                let mapping = slice::mapping::<Chip, DstElement>(blocks.len());
                let mut storage = slice::storage(dma, blocks);
                B::scatter_table::<D, m![{ Chip }, { Cluster }, { Slice }, { Element }], Source::Axes>(
                    &updates.inner,
                    &mut storage,
                    &indices.inner,
                    &mapping,
                    &slice::outer::<Chip, DstElement>(blocks.len()).pair(IndexedAxis::to_value()),
                    &domain,
                    &chip,
                    write(),
                );
                let result = B::into_vec(storage, &mapping);
                let count = blocks.len();
                for (index, block) in blocks.iter_mut().enumerate() {
                    block.store(
                        dma,
                        &Tensor::from_vec((0..Chip::SIZE).flat_map(|c| {
                            let start = (c * count + index) * DstElement::SIZE;
                            result[start..start + DstElement::SIZE].iter().copied()
                        })),
                    );
                }
            }
        }
    }
}

impl<D: MaterializableScalar, Chip: M, Element: M, B: Backend> slice::Slice<HbmTensor<D, Chip, Element, B>> {
    /// Starts a scatter without invalidating the collection's address descriptor.
    #[primitive(HbmTensorViewMut::scatter)]
    pub fn scatter<IndexedAxis: M, Payload: M>(
        &mut self,
    ) -> ScatterPlan<'_, D, Chip, Element, IndexedAxis, Payload, Begin, B> {
        let rows = slice::outer::<Chip, Element>(2);
        let payload = scatter_payload(
            &rows.clone().pair(Element::to_value()),
            &rows.pair(IndexedAxis::to_value()),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        validate_scatter_payload(&Payload::to_value(), &payload).unwrap_or_else(|error| panic!("{error}"));
        ScatterPlan {
            destination: Destination::Slice(&mut self.values),
            payload,
            index: (),
            prefix: None,
            _marker: PhantomData,
        }
    }
}

/// Adds SPM positions to a scatter, inferring placement from the index tensor.
#[doc(hidden)]
pub trait ScatterPositions<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
>
{
    /// Supplies unscaled positions over `Domain`: the named cluster axes followed by the list.
    /// Broadcast or padded single-copy clusters share one list and do not join `Domain`.
    #[furiosa_opt::primitive = "ScatterPlan::by_positions"]
    fn by_positions<Domain: M>(
        self,
        indices: &'i SpmTensor<i32, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithPositions<Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, Domain>,
        B,
    >;
}

impl<
    'd,
    'i,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxChip: M,
    IdxCluster: M,
    IdxPe: M,
    IdxElement: M,
    B: Backend,
> ScatterPositions<'d, 'i, D, Chip, DstElement, IndexedAxis, Payload, IdxChip, IdxCluster, IdxPe, IdxElement, B>
    for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Begin, B>
{
    #[furiosa_opt::primitive = "ScatterPlan::by_positions"]
    fn by_positions<Domain: M>(
        self,
        indices: &'i SpmTensor<i32, IdxChip, IdxCluster, IdxPe, IdxElement, B>,
    ) -> ScatterPlan<
        'd,
        D,
        Chip,
        DstElement,
        IndexedAxis,
        Payload,
        WithPositions<Pair<IdxChip, Pair<IdxCluster, Pair<IdxPe, IdxElement>>>, Domain>,
        B,
    > {
        validate_index_chip(&IdxChip::to_value(), &Chip::to_value()).unwrap_or_else(|error| panic!("{error}"));
        validate_spm_indirect_index(&IdxPe::to_value()).unwrap_or_else(|error| panic!("{error}"));
        let (cluster, pe, element) = (IdxCluster::to_value(), IdxPe::to_value(), IdxElement::to_value());
        let domain = declared_domain::<Domain>(IndexMapping::SpmPositions(SpmPlacement {
            cluster: &cluster,
            pe: &pe,
            element: &element,
        }));
        ScatterPlan {
            destination: self.destination,
            payload: self.payload,
            index: ScatterIndexTensor {
                tensor: indices.inner.clone(),
                unit: IndexUnit::Positions,
                domain,
            },
            prefix: self.prefix,
            _marker: PhantomData,
        }
    }
}

/// Adds byte offsets to a scatter, inferring the index tensor's chip mapping.
#[doc(hidden)]
pub trait ScatterByteOffsets<
    'd,
    'i: 'd,
    D: Scalar,
    Chip: M,
    DstElement: M,
    IndexedAxis: M,
    Payload: M,
    IdxChip: M,
    B: Backend,
>
{
    /// Supplies byte offsets into the destination, peeling leading singleton tile padding for the domain.
    /// The index chip mapping must match the destination's or broadcast across it.
    #[furiosa_opt::primitive = "ScatterPlan::by_byte_offsets"]
    fn by_byte_offsets<IdxElem: M>(
        self,
        offsets: HbmTensorView<'i, i32, IdxChip, IdxElem, B>,
    ) -> ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, WithByteOffsets<IdxChip, IdxElem>, B>;
}

impl<'d, 'i: 'd, D: Scalar, Chip: M, DstElement: M, IndexedAxis: M, Payload: M, IdxChip: M, B: Backend>
    ScatterByteOffsets<'d, 'i, D, Chip, DstElement, IndexedAxis, Payload, IdxChip, B>
    for ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, Begin, B>
{
    #[furiosa_opt::primitive = "ScatterPlan::by_byte_offsets"]
    fn by_byte_offsets<IdxElem: M>(
        self,
        offsets: HbmTensorView<'i, i32, IdxChip, IdxElem, B>,
    ) -> ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, WithByteOffsets<IdxChip, IdxElem>, B> {
        validate_index_chip(&IdxChip::to_value(), &Chip::to_value()).unwrap_or_else(|error| panic!("{error}"));
        let unit = IndexUnit::Bytes(indexed_axis_stride::<D>(&self.payload));
        let domain = IndexMapping::ByteOffsets(&IdxElem::to_value())
            .domain()
            .unwrap_or_else(|error| panic!("{error}"));
        ScatterPlan {
            destination: self.destination,
            payload: self.payload,
            index: ScatterIndexTensor {
                tensor: offsets,
                unit,
                domain,
            },
            prefix: self.prefix,
            _marker: PhantomData,
        }
    }
}

impl<'d, D: Scalar, Chip: M, DstElement: M, IndexedAxis: M, Payload: M, IdxChip: M, Domain: M, B: Backend>
    ScatterPlan<'d, D, Chip, DstElement, IndexedAxis, Payload, WithByteOffsets<IdxChip, Domain>, B>
{
    /// Writes only each batch's positions along `Sparse` below its runtime length, counted from
    /// `offset`; zero or less writes none, and the destinations of the other positions keep their
    /// values. Positions past a prefix need no valid index.
    #[primitive(ScatterPlan::prefix)]
    pub fn prefix<Sparse: M, Lengths: M>(mut self, lengths: &'d HbmTensor<i32, Chip, Lengths, B>, offset: i32) -> Self {
        self.prefix = Some(BatchPrefix::new::<Chip, Lengths, Sparse>(lengths, offset));
        self
    }
}

/// The byte stride between indexed-axis positions in the destination.
fn indexed_axis_stride<D: Scalar>(payload: &ScatterPayload) -> NonZeroUsize {
    let stride = payload
        .indexed_axis_stride_bytes(D::BITS)
        .unwrap_or_else(|error| panic!("{error}"));
    NonZeroUsize::new(stride).expect("a destination stride spans at least one byte")
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Cpu;
    use crate::{Device, Topology};

    axes![
        Rows = 256,
        Width = 2,
        Batch = 2,
        Entry = 64,
        Outer = 4,
        SmallRows = 8,
        K = 2,
        D = 4
    ];

    /// Scatters every entry's own row, `Width` cells from `b * 128 + e * 2`, through `lengths`
    /// counted along `Sparse`; an entry past its batch's prefix gets an offset no row has.
    fn scatter_prefix<Sparse: M>(
        lengths: [i32; 2],
        live: impl Fn(usize, usize) -> bool + Copy,
    ) -> (Vec<i32>, Vec<i32>) {
        let mut device = Device::<Cpu>::new(Topology { chips: 1, pes: 8 }).unwrap();
        let row = |b: usize, e: usize| (b * Entry::SIZE + e) * 3 % Rows::SIZE;
        let bytes = Width::SIZE * std::mem::size_of::<i32>();
        let offsets = (0..Batch::SIZE).flat_map(|b| {
            (0..Entry::SIZE).map(move |e| {
                if live(b, e) {
                    i32::try_from(row(b, e) * bytes).unwrap()
                } else {
                    i32::MAX
                }
            })
        });
        let index =
            HbmTensor::<i32, m![1], m![Batch, Entry], Cpu>::from_value(&device.tdma, &Tensor::from_vec(offsets));
        let lengths = HbmTensor::<i32, m![1], m![Batch], Cpu>::from_value(&device.tdma, &Tensor::from_vec(lengths));
        let mut table = HbmTensor::<i32, m![1], m![Rows, Width], Cpu>::from_value(
            &device.tdma,
            &Tensor::from_vec(std::iter::repeat_n(-1, Rows::SIZE * Width::SIZE)),
        );
        let updates = DmTensor::<i32, m![1], m![1], m![Batch, Entry / 2], m![Entry % 2, Width], Cpu>::from_parts(
            Tensor::from_vec(0..256),
        );

        table
            .view_mut()
            .scatter::<m![Rows], m![Width]>()
            .by_byte_offsets(index.view())
            .prefix::<Sparse, _>(&lengths, 0)
            .from_dm(&mut device.tdma, updates);

        let mut expected = vec![-1; Rows::SIZE * Width::SIZE];
        for b in 0..Batch::SIZE {
            for e in (0..Entry::SIZE).filter(|&e| live(b, e)) {
                let value = i32::try_from(b * 128 + e * 2).unwrap();
                expected[row(b, e) * Width::SIZE..][..Width::SIZE].copy_from_slice(&[value, value + 1]);
            }
        }
        (table.load().into_vec(), expected)
    }

    /// Each batch writes the entries below its own length, none for a length of zero or less and
    /// all for one past its entries; the other rows keep their values.
    #[test]
    fn prefix_preserves_unselected_destinations() {
        for lengths in [[0, 64], [5, -3], [64, 100], [33, 1]] {
            let live = |b: usize, e: usize| i64::try_from(e).unwrap() < i64::from(lengths[b]);
            let (actual, expected) = scatter_prefix::<m![Entry]>(lengths, live);
            assert_eq!(actual, expected, "lengths {lengths:?}");
        }
    }

    /// A prefix along an outer digit counts whole groups of the axis it splits.
    #[test]
    fn prefix_counts_whole_groups_of_its_digit() {
        let lengths = [2, 5];
        let (actual, expected) =
            scatter_prefix::<m![Entry / 8]>(lengths, |b, e| e / 8 < usize::try_from(lengths[b]).unwrap());
        assert_eq!(actual, expected);
    }

    /// A single-row tiled `HbmTensorView` scatters using row `row`'s byte offsets without copying.
    #[test]
    fn scatters_by_single_row_tiled_byte_offsets() {
        let mut device = Device::<Cpu>::new(Topology { chips: 1, pes: 4 }).unwrap();
        let row_bytes = (D::SIZE * std::mem::size_of::<i32>()) as i32;
        let offset_rows: Vec<i32> = (0..SmallRows::SIZE as i32).map(|r| r * row_bytes).collect();
        let offsets =
            HbmTensor::<i32, m![1], m![Outer, K], Cpu>::from_value(&device.tdma, &Tensor::from_vec(offset_rows));

        let mut dst = HbmTensor::<i32, m![1], m![SmallRows, D], Cpu>::from_value(
            &device.tdma,
            &Tensor::from_vec(vec![0; SmallRows::SIZE * D::SIZE]),
        );

        for row in 0..Outer::SIZE {
            let base = (row as i32 + 1) * 100;
            let update_vals: Vec<i32> = (0..(K::SIZE * D::SIZE) as i32).map(|i| base + i).collect();
            let updates = DmTensor::<i32, m![1], m![1], m![1 # 64], m![K, D], Cpu>::from_parts(Tensor::from_vec(
                update_vals
                    .into_iter()
                    .chain(std::iter::repeat_n(0, 63 * K::SIZE * D::SIZE)),
            ));
            dst.view_mut()
                .scatter::<m![SmallRows], m![1 # 64, D]>()
                .by_byte_offsets(offsets.view().tile::<m![Outer], 1, m![1 # { Outer::SIZE }, K]>(row))
                .from_dm(&mut device.tdma, updates);
        }

        let actual = dst.load().into_vec();
        let expected: Vec<i32> = (0..Outer::SIZE)
            .flat_map(|row| {
                let base = (row as i32 + 1) * 100;
                (0..(K::SIZE * D::SIZE) as i32).map(move |i| base + i)
            })
            .collect();
        assert_eq!(actual, expected);
    }
}
