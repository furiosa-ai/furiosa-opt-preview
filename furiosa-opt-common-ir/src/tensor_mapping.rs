//! Where a tensor of each kind keeps its elements: one `Mapping` per level the kind has. An op that
//! names a whole placement and a tensor type both carry one of these.

use furiosa_mapping::Mapping;

/// Where a DM tensor's elements live: the four SRAM axes.
#[derive(Clone, Debug)]
pub struct DmMapping {
    /// The chips the tensor spans.
    pub chip: Mapping,
    /// The clusters within a chip.
    pub cluster: Mapping,
    /// The slices within a cluster.
    pub slice: Mapping,
    /// The elements within a slice.
    pub element: Mapping,
}

impl DmMapping {
    /// The same placement with a different in-slice extent, which is what a reshape, a pad and a
    /// slice each produce: they re-declare the elements of one allocation and move none of it.
    pub fn with_element(&self, element: Mapping) -> Self {
        Self {
            chip: self.chip.clone(),
            cluster: self.cluster.clone(),
            slice: self.slice.clone(),
            element,
        }
    }
}

/// Where a DRAM tensor's elements live: the two DRAM axes, chip and element.
#[derive(Clone, Debug)]
pub struct DramMapping {
    /// The chips the tensor spans.
    pub chip: Mapping,
    /// The elements within a chip.
    pub element: Mapping,
}

/// Where an SPM tensor's elements live: chip, cluster, PE and the elements within a PE.
#[derive(Clone, Debug)]
pub struct SpmMapping {
    /// The chips the tensor spans.
    pub chip: Mapping,
    /// The clusters within a chip.
    pub cluster: Mapping,
    /// The PEs within a cluster.
    pub pe: Mapping,
    /// The elements within a PE.
    pub element: Mapping,
}

/// Where a TRF tensor's elements live: the four SRAM axes plus the `lane` (TrfMacRows) axis.
#[derive(Clone, Debug)]
pub struct TrfMapping {
    /// The chips the tensor spans.
    pub chip: Mapping,
    /// The clusters within a chip.
    pub cluster: Mapping,
    /// The slices within a cluster.
    pub slice: Mapping,
    /// The TRF mac rows within a slice.
    pub lane: Mapping,
    /// The elements within a lane.
    pub element: Mapping,
}

/// Where a VRF tensor's elements live: the four SRAM axes. A type apart from [`DmMapping`], so
/// neither stands in for the other.
#[derive(Clone, Debug)]
pub struct VrfMapping {
    /// The chips the tensor spans.
    pub chip: Mapping,
    /// The clusters within a chip.
    pub cluster: Mapping,
    /// The slices within a cluster.
    pub slice: Mapping,
    /// The elements within a slice.
    pub element: Mapping,
}
