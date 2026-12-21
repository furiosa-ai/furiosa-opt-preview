//! Where an indirect operation's tensors sit, and what its index may be.

use furiosa_mapping::{Mapping, MappingExt, SequencerError, SequencerMode, sequence};
use furiosa_opt_common_ir::{DmMapping, DramMapping, SpmMapping};

use super::spm::only_position_zero_is_live;

/// What an indirect index holds and where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexKind {
    /// Byte offsets held in a DRAM tensor.
    DramByteOffsets,
    /// An index held in an SPM tensor.
    Spm(SpmIndexKind),
}

/// What an SPM index's entries count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpmIndexKind {
    /// Unscaled positions, which the core reads from PE 0 and scales.
    Positions,
    /// Byte offsets, which may share the list across PEs.
    ByteOffsets,
}

/// An indirect index's tensor mapping, by what it holds; the domain its entries key follows from it.
#[derive(Debug, Clone, Copy)]
pub enum IndexMapping<'a> {
    /// Byte offsets held in a DRAM tensor, whose element mapping is the list.
    DramByteOffsets(&'a DramMapping),
    /// Unscaled positions held in an SPM tensor on PE 0.
    SpmPositions(&'a SpmMapping),
    /// Byte offsets held in an SPM tensor, which may share the list across PEs.
    SpmByteOffsets(&'a SpmMapping),
}

/// Why an index cannot key the domain it is declared over.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IndexDomainError {
    #[error(transparent)]
    Padding(#[from] IndexPaddingError),
    #[error(transparent)]
    PositionsPe(#[from] SpmPositionsPeError),
}

/// A mapping with padding cannot represent a dense index list.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("index mapping {mapping} must have one entry per position it spans, with no padding")]
pub struct IndexPaddingError {
    pub mapping: Mapping,
}

/// SPM positions placed off PE 0, where the core scales them.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "SPM positions on PEs {pe} must keep the entire list on PE 0 (`m![1 # {pe_count}]`)",
    pe_count = .pe.size()
)]
pub struct SpmPositionsPeError {
    pub pe: Mapping,
}

/// Why an index cannot be read from the chips the data sits on.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "index chip mapping {index} must either be broadcast or match the data's {data}; \
     there is no inter-chip indirect DMA, so a chip reads only the list its own chip holds"
)]
pub struct IndexChipError {
    pub index: Mapping,
    pub data: Mapping,
}

/// Why a DM PE cannot read its share of an SPM index from one index PE of its own cluster: a DMA
/// reads only its own cluster's scratchpads, and one fill copies a share from a single scratchpad.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SpmIndexSourceError {
    #[error(
        "an SPM index on clusters {index} leaves a cluster of the values, on clusters {values}, without its \
         list; a DMA reads only its own cluster's scratchpads, so broadcast the index or split it across \
         clusters as the values are"
    )]
    OtherCluster { index: Mapping, values: Mapping },
    #[error(
        "an SPM index on PEs {index} spreads a PE's share over several scratchpads, whose values' slices are \
         {values}; keep each PE's share on one PE, such as PE 0 or the PE its slices sit on"
    )]
    SeveralPes { index: Mapping, values: Mapping },
    #[error("an SPM index or its values do not cover the index domain: {0}")]
    Uncovered(#[from] SequencerError),
}

/// Checks that the index chip axis matches the data or broadcasts across it.
pub fn validate_index_chip(index: &Mapping, data: &Mapping) -> Result<(), IndexChipError> {
    // No indirect DMA crosses chips, so each chip reads the list its own chip holds.
    if on_the_same_chips(index, data) {
        return Ok(());
    }
    Err(IndexChipError {
        index: index.clone(),
        data: data.clone(),
    })
}

/// Checks that each DM PE, a PE whose slices hold the values, can read its share of the index.
pub(super) fn ensure_each_dm_pe_can_read_its_share(
    index: IndexMapping<'_>,
    values: &DmMapping,
) -> Result<(), SpmIndexSourceError> {
    match index {
        IndexMapping::DramByteOffsets(_) => Ok(()),
        IndexMapping::SpmPositions(spm) => {
            // The core reads positions from PE 0, so every DM PE reads its share from one index PE.
            assert!(
                only_position_zero_is_live(&spm.pe),
                "`IndexMapping::domain` keeps SPM positions on PE 0"
            );
            ensure_each_cluster_holds_its_list(spm, values)
        }
        IndexMapping::SpmByteOffsets(spm) => {
            ensure_each_cluster_holds_its_list(spm, values)?;
            ensure_each_dm_pe_reads_from_one_index_pe(spm, values)
        }
    }
}

/// Whether `chip` spans the chips of the data, either matching them or broadcast across them.
pub(super) fn on_the_same_chips(chip: &Mapping, data_chip: &Mapping) -> bool {
    chip.size() == data_chip.size() && (chip.is_broadcast() || chip.normalize() == data_chip.normalize())
}

/// Whether a placement holds one copy of what it carries rather than a share per position.
///
/// One live position padded across the hardware's, or the same cell broadcast to all of them.
/// Either way the placement names nothing of its own, so an index it holds is one list.
pub(super) fn holds_one_copy(placement: &Mapping) -> bool {
    placement.is_broadcast() || only_position_zero_is_live(placement)
}

impl<'a> IndexMapping<'a> {
    /// An SPM index of `kind` over an SPM tensor with `mapping`.
    pub fn spm(kind: SpmIndexKind, mapping: &'a SpmMapping) -> Self {
        match kind {
            SpmIndexKind::Positions => Self::SpmPositions(mapping),
            SpmIndexKind::ByteOffsets => Self::SpmByteOffsets(mapping),
        }
    }

    /// The domain the index carries: its list, preceded by the clusters and then, for SPM byte
    /// offsets, the PEs that each hold their own share.
    pub fn domain(self) -> Result<Mapping, IndexDomainError> {
        match self {
            // A DRAM index is its list.
            Self::DramByteOffsets(index) => {
                let list = &index.element;
                ensure_unpadded(list)?;
                Ok(list.clone().normalize())
            }
            // The core scales positions into byte offsets as it copies them into descriptors, and
            // it reads them from PE 0's scratchpad alone. The domain is the clusters, then the list.
            Self::SpmPositions(index) => {
                ensure_only_pe_zero_is_live(&index.pe)?;
                ensure_unpadded(&index.element)?;
                let clusters = index.clusters_with_own_list();
                Ok(Mapping::pairs(clusters.into_iter().chain([index.element.clone()])).normalize())
            }
            // The DMA reads byte offsets as they are, from lists each PE fills out of its cluster's
            // scratchpads, so the list may also split over PEs. Each PE's share must be dense too.
            Self::SpmByteOffsets(index) => {
                let pes = index.pes_with_own_share();
                for level in pes.iter().chain([&index.element]) {
                    ensure_unpadded(level)?;
                }
                let clusters = index.clusters_with_own_list();
                Ok(Mapping::pairs(clusters.into_iter().chain(pes).chain([index.element.clone()])).normalize())
            }
        }
    }
}

/// Reads an [`SpmMapping`] as the layout of an index across clusters and PEs.
pub trait SpmIndexMappingExt {
    /// Whether every cluster holds the whole index.
    ///
    /// `1 # 2` holds it in cluster 0 alone, so it does not.
    fn in_every_cluster(&self) -> bool;

    /// Whether each cluster keeps one list, on PE 0 or on every PE, that any of its PEs can read.
    fn one_list_per_cluster(&self) -> bool;

    /// The clusters that each hold their own list, or `None` when they hold one copy.
    fn clusters_with_own_list(&self) -> Option<Mapping>;

    /// The live PEs that each hold their own share, or `None` when a cluster keeps one list.
    ///
    /// PEs past the live ones hold no share, so they add no position.
    fn pes_with_own_share(&self) -> Option<Mapping>;
}

impl SpmIndexMappingExt for SpmMapping {
    fn in_every_cluster(&self) -> bool {
        self.cluster.is_broadcast()
    }

    fn one_list_per_cluster(&self) -> bool {
        holds_one_copy(&self.pe)
    }

    fn clusters_with_own_list(&self) -> Option<Mapping> {
        (!holds_one_copy(&self.cluster)).then(|| self.cluster.clone())
    }

    fn pes_with_own_share(&self) -> Option<Mapping> {
        (!self.one_list_per_cluster()).then(|| self.pe.clone().remove_outermost_padding())
    }
}

/// Checks that an index mapping has a value at every position.
fn ensure_unpadded(mapping: &Mapping) -> Result<(), IndexPaddingError> {
    // The DMA reads the list entry after entry, so a padded cell would be read as an offset.
    if mapping.has_no_padding() {
        return Ok(());
    }
    Err(IndexPaddingError {
        mapping: mapping.clone(),
    })
}

/// Checks that SPM positions reside entirely on PE 0, the only scratchpad the core scales from.
fn ensure_only_pe_zero_is_live(pe: &Mapping) -> Result<(), SpmPositionsPeError> {
    if only_position_zero_is_live(pe) {
        return Ok(());
    }
    Err(SpmPositionsPeError { pe: pe.clone() })
}

/// Checks that every cluster holding values also holds the entries they need.
fn ensure_each_cluster_holds_its_list(index: &SpmMapping, values: &DmMapping) -> Result<(), SpmIndexSourceError> {
    // A DMA reads only its own cluster's SPMs, so the index splits the entries over clusters as the
    // values do, or every cluster holds them all.
    if index.in_every_cluster() || index.cluster.normalize() == values.cluster.normalize() {
        return Ok(());
    }
    Err(SpmIndexSourceError::OtherCluster {
        index: index.cluster.clone(),
        values: values.cluster.clone(),
    })
}

/// Checks that each DM PE finds all the entries it needs on one index PE.
fn ensure_each_dm_pe_reads_from_one_index_pe(
    index: &SpmMapping,
    values: &DmMapping,
) -> Result<(), SpmIndexSourceError> {
    // One list fill copies a DM PE's share from one index PE's SPM.
    if index.one_list_per_cluster() {
        return Ok(());
    }
    let (slices, pes) = (values.slice.size(), index.pe.size());
    assert!(
        slices.is_multiple_of(pes),
        "{pes} PEs do not split {} evenly",
        values.slice
    );
    let slices_per_pe = slices / pes;
    let dm_pe_stride = slices_per_pe * values.element.size();
    // Each chip reads its own list, so the values are laid out within one chip.
    let layout = Mapping::pairs([values.cluster.clone(), values.slice.clone(), values.element.clone()]);
    let config = sequence(&[&index.pe], &[&layout], SequencerMode::Read)?.remove(0);
    // Each entry is a digit of the values: its key is its stride along `layout`, and a nonzero
    // `memory_stride` means it moves the index PE. A DM PE owns `dm_pe_stride` consecutive
    // positions, so such a digit below that stride changes the index PE inside one DM PE.
    if config
        .0
        .iter()
        .all(|(stride, entry)| entry.memory_stride == 0 || *stride >= dm_pe_stride)
    {
        return Ok(());
    }
    Err(SpmIndexSourceError::SeveralPes {
        index: index.pe.clone(),
        values: values.slice.clone(),
    })
}

#[cfg(test)]
mod tests {
    use furiosa_mapping::*;

    use super::*;

    axes![K = 4, CL = 2, V0 = 2, V1 = 4];

    fn spm_domain(cluster: &Mapping, pe: &Mapping, element: &Mapping) -> Mapping {
        let index = SpmMapping {
            chip: <m![1]>::to_value(),
            cluster: cluster.clone(),
            pe: pe.clone(),
            element: element.clone(),
        };
        IndexMapping::SpmPositions(&index).domain().unwrap()
    }

    fn dram_index(element: Mapping) -> DramMapping {
        DramMapping {
            chip: <m![1]>::to_value(),
            element,
        }
    }

    #[test]
    fn the_domain_is_the_axes_the_index_names() {
        // The list keeps its own order; rebuilding it from `axes()` would not.
        let list = <m![V0, V1]>::to_value();
        assert_eq!(
            IndexMapping::DramByteOffsets(&dram_index(list.clone()))
                .domain()
                .unwrap(),
            list.normalize()
        );
        // Padding leaves cells no entry lives in, so it is refused rather than dropped.
        let padded = <m![1 # 64, V0, V1]>::to_value();
        assert!(matches!(
            IndexMapping::DramByteOffsets(&dram_index(padded)).domain(),
            Err(IndexDomainError::Padding(_))
        ));
    }

    /// A replicated list is one list, so a broadcast cluster contributes no domain axis, while a
    /// placed one gives each cluster its own positions.
    #[test]
    fn a_broadcast_cluster_adds_no_domain_axis() {
        let (pe, element) = (<m![1 # 4]>::to_value(), <m![V0]>::to_value());
        let domain_of = |cluster: &Mapping| spm_domain(cluster, &pe, &element);

        assert_eq!(domain_of(&<m![2]>::to_value()), <m![V0]>::to_value().normalize());
        assert_eq!(domain_of(&<m![1 # 2]>::to_value()), <m![V0]>::to_value().normalize());
        assert_eq!(domain_of(&<m![CL]>::to_value()), <m![CL, V0]>::to_value().normalize());
    }

    #[test]
    fn accepts_an_index_kept_on_pe_zero() {
        ensure_only_pe_zero_is_live(&<m![1 # 4]>::to_value()).unwrap();
        ensure_only_pe_zero_is_live(&<m![1]>::to_value()).unwrap();
        // The kind names the dead PEs, and the list is read from PE 0 alone.
        ensure_only_pe_zero_is_live(&<m![1 #{!} 4]>::to_value()).unwrap();
        ensure_only_pe_zero_is_live(&<m![1 #{0} 4]>::to_value()).unwrap();
    }

    #[test]
    fn rejects_noncanonical_pe_placements() {
        let placements = [
            <m![4]>::to_value(),
            <m![K % 4]>::to_value(),
            Mapping::Broadcast { size: 4 },
        ];
        for pe in placements {
            assert_eq!(
                ensure_only_pe_zero_is_live(&pe),
                Err(SpmPositionsPeError { pe: pe.clone() }),
            );
        }
    }

    /// Checks an SPM byte-offset index against values gathered over the domain it carries.
    fn shares(index: [Mapping; 3], values: [Mapping; 3]) -> Result<(), SpmIndexSourceError> {
        let [cluster, pe, element] = index;
        let chip = <m![1]>::to_value();
        let index = SpmMapping {
            chip: chip.clone(),
            cluster,
            pe,
            element,
        };
        let [cluster, slice, element] = values;
        let values = DmMapping {
            chip,
            cluster,
            slice,
            element,
        };
        ensure_each_dm_pe_can_read_its_share(IndexMapping::SpmByteOffsets(&index), &values)
    }

    /// Values whose 256 slices are `m![G / 2]` put rows `G / 128` on each of 4 PEs: a PE may read
    /// its share from any one scratchpad of its cluster, never from several.
    #[test]
    fn each_pe_reads_its_share_from_one_scratchpad() {
        axes![G = 512];
        let values = || {
            [
                <m![1 # 2]>::to_value(),
                <m![G / 2]>::to_value(),
                <m![G % 2, V0]>::to_value(),
            ]
        };
        let accepted = [
            [<m![2]>::to_value(), <m![1 # 4]>::to_value(), <m![G]>::to_value()],
            [<m![2]>::to_value(), Mapping::Broadcast { size: 4 }, <m![G]>::to_value()],
            [
                <m![2]>::to_value(),
                <m![G / 128]>::to_value(),
                <m![G % 128]>::to_value(),
            ],
            // PE 0 holds the shares of PEs 0 and 1, and PE 1 those of PEs 2 and 3.
            [
                <m![2]>::to_value(),
                <m![G / 256 # 4]>::to_value(),
                <m![G % 256]>::to_value(),
            ],
        ];
        for index in accepted {
            assert_eq!(shares(index.clone(), values()), Ok(()), "{index:?}");
        }
        let interleaved = [<m![2]>::to_value(), <m![G % 4]>::to_value(), <m![G / 4]>::to_value()];
        assert!(matches!(
            shares(interleaved, values()),
            Err(SpmIndexSourceError::SeveralPes { .. })
        ),);
    }

    /// Values split over both clusters need each cluster's list in that cluster, since no DMA reads
    /// another cluster's scratchpad.
    #[test]
    fn each_cluster_holds_its_own_list() {
        axes![G = 1024];
        let split = || {
            [
                <m![G / 512]>::to_value(),
                <m![G / 2 % 256]>::to_value(),
                <m![G % 2, V0]>::to_value(),
            ]
        };
        let accepted = [
            [<m![2]>::to_value(), <m![1 # 4]>::to_value(), <m![G]>::to_value()],
            [
                <m![G / 512]>::to_value(),
                <m![1 # 4]>::to_value(),
                <m![G % 512]>::to_value(),
            ],
            [
                <m![G / 512]>::to_value(),
                <m![G / 128 % 4]>::to_value(),
                <m![G % 128]>::to_value(),
            ],
        ];
        for index in accepted {
            assert_eq!(shares(index.clone(), split()), Ok(()), "{index:?}");
        }
        let on_cluster_0 = || [<m![1 # 2]>::to_value(), <m![1 # 4]>::to_value(), <m![G]>::to_value()];
        assert!(matches!(
            shares(on_cluster_0(), split()),
            Err(SpmIndexSourceError::OtherCluster { .. })
        ));
        // Values replicated to both clusters need the list in both.
        let replicated = [
            <m![2]>::to_value(),
            <m![G / 4]>::to_value(),
            <m![G % 4, V0]>::to_value(),
        ];
        assert!(matches!(
            shares(on_cluster_0(), replicated),
            Err(SpmIndexSourceError::OtherCluster { .. })
        ));
    }
}
