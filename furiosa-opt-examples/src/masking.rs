//! Fetch masking: rows held wider than they are in DM, whose padding the fetch fills with zeros
//! before the commit writes it.

use furiosa_opt_std::prelude::*;

axes![Slice = 64, Row = 4, Item = 63, Byte = 64];

type Chip = m![1];
type Cluster = m![1];

/// Each slice's rows of 63 `i8` held 64 bytes wide, fetched one row a packet and filled.
#[device(chip = 1, pe = 1)]
pub fn masked(
    device: &mut Device,
    rows: &HbmTensor<i8, Chip, m![Slice, Row, Byte]>,
) -> HbmTensor<i8, Chip, m![Slice, Row, Byte]> {
    let rows: DmTensor<i8, Chip, Cluster, m![Slice], m![Row, Byte]> = rows.to_dm(&mut device.tdma);
    // SAFETY: a row's 64 bytes are its 63 items, then one byte of padding.
    let rows = unsafe { rows.reshape::<Chip, Cluster, m![Slice], m![Row, Item # 64]>() };
    let filled: DmTensor<i8, Chip, Cluster, m![Slice], m![Row, Item #{0} 64]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Row], m![Item # 64]>()
        .fetch_mask::<m![Row], m![Item #{0} 64]>()
        .collect::<m![Row, Item #{0} 64 / 32], m![Item #{0} 64 % 32]>()
        .commit_trim::<m![Item #{0} 64 % 32]>()
        .commit();
    // SAFETY: the same bytes, whose padding is now zero.
    unsafe { filled.reshape::<Chip, Cluster, m![Slice], m![Row, Byte]>() }.to_hbm(&mut device.tdma)
}

/// The same rows fetched one half a packet: the fill lands on the last half of each row.
#[device(chip = 1, pe = 1)]
pub fn masked_halves(
    device: &mut Device,
    rows: &HbmTensor<i8, Chip, m![Slice, Row, Byte]>,
) -> HbmTensor<i8, Chip, m![Slice, Row, Byte]> {
    let rows: DmTensor<i8, Chip, Cluster, m![Slice], m![Row, Byte]> = rows.to_dm(&mut device.tdma);
    // SAFETY: a row's 64 bytes are its 63 items, then one byte of padding.
    let rows = unsafe { rows.reshape::<Chip, Cluster, m![Slice], m![Row, Item # 64]>() };
    let filled: DmTensor<i8, Chip, Cluster, m![Slice], m![Row, Item #{0} 64]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Row, Item # 64 / 32], m![Item # 64 % 32]>()
        .fetch_mask::<m![Row, Item #{0} 64 / 32], m![Item #{0} 64 % 32]>()
        .collect::<m![Row, Item #{0} 64 / 32], m![Item #{0} 64 % 32]>()
        .commit_trim::<m![Item #{0} 64 % 32]>()
        .commit();
    // SAFETY: the same bytes, whose padding is now zero.
    unsafe { filled.reshape::<Chip, Cluster, m![Slice], m![Row, Byte]>() }.to_hbm(&mut device.tdma)
}
