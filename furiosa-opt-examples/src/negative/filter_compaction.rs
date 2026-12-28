//! Rejection fixtures for unsupported filter-compaction layouts.

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

axes![Slice = 64, Outer = 2, RouteGroup = 2, RouteItem = 8, Packed = 4];

type Chip = m![1];
type Cluster = m![1];

/// A list per outer coordinate: the device compacts a slice's whole stream into one list.
#[device(chip = 1, pe = 1)]
pub fn retained_axis(
    device: &mut Device,
    input: &HbmTensor<f32, Chip, m![Slice, Outer, RouteGroup, RouteItem]>,
) -> HbmTensor<f32, Chip, m![Slice, Outer, Packed]> {
    let input = input.to_dm::<Cluster, m![Slice], m![Outer, RouteGroup, RouteItem]>(&mut device.tdma);
    let compacted: DmTensor<f32, Chip, Cluster, m![Slice], m![Outer, Packed]> = device
        .main
        .begin(input.view())
        .fetch::<m![Outer, RouteGroup, RouteItem / 8], m![RouteItem % 8]>()
        .collect::<m![Outer, RouteGroup, RouteItem / 8], m![RouteItem % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(const { Packed::SIZE as f32 }),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_compact::<m![Outer], m![Packed # 8]>(TagGuard::matches([One, Ignore, Ignore, Ignore]))
        .vector_final()
        .commit_trim::<m![Packed]>()
        .commit();

    compacted.to_hbm(&mut device.tdma)
}
