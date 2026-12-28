//! Rejection fixtures for mapping expressions the mapping DSL does not define.

use furiosa_opt_std::prelude::*;

axes![R = 6, W = 64];

type Rows = HbmTensor<bf16, m![1], m![R, W]>;

/// Splits a cluster's three rows over four processing elements: `R / 2 % 4` asks for four cells of
/// three.
#[device(chip = 1)]
pub fn ragged_modulo(device: &mut Device, rows: &Rows) -> Rows {
    let spread: DmTensor<bf16, m![1], m![R % 2], m![R / 2 % 4 # 256], m![W]> = rows.to_dm(&mut device.tdma);
    spread.to_hbm(&mut device.tdma)
}

/// Strides six rows by four: `R / 4` is no whole count of rows.
#[device(chip = 1)]
pub fn ragged_stride(device: &mut Device, rows: &Rows) -> Rows {
    let spread: DmTensor<bf16, m![1], m![1 # 2], m![R / 4 # 256], m![R % 4, W]> = rows.to_dm(&mut device.tdma);
    spread.to_hbm(&mut device.tdma)
}
