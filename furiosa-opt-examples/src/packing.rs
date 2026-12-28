//! Valid count packing: rows whose width is no multiple of 8 bytes, held 8-byte aligned in DM, are
//! written back to back by the sub-context commit unit, each packet keeping its leading elements.

use furiosa_opt_std::prelude::*;

axes![Slice = 64, Row = 8, Item = 5];

type Chip = m![1];
type Cluster = m![1];

/// Each slice's rows of five `i32`, padded to six in DM, packed to five.
#[device(chip = 1, pe = 1)]
pub fn packed(
    device: &mut Device,
    rows: &HbmTensor<i32, Chip, m![Slice, Row, Item # 6]>,
) -> HbmTensor<i32, Chip, m![Slice, Row, Item]> {
    let rows: DmTensor<i32, Chip, Cluster, m![Slice], m![Row, Item # 6]> = rows.to_dm(&mut device.tdma);
    let written: DmTensor<i32, Chip, Cluster, m![Slice], m![Row, Item]> = device
        .sub
        .begin(rows.view())
        .fetch::<m![Row], m![Item # 6]>()
        .collect::<m![Row], m![Item # 8]>()
        .commit_trim::<m![Item # 6]>()
        .commit_valid_count_pack::<m![Item]>()
        .commit();
    written.to_hbm(&mut device.tdma)
}
