//! Rejection fixture for a reinterpretation of a tile. The shapes mirror the public
//! [`reinterpret`](crate::reinterpret) kernel, which reinterprets the whole landing and tiles after.

use furiosa_opt_std::prelude::*;

pub use crate::reinterpret::{R, S, W};

/// A tile at offset 0, reinterpreted: its padding has no layout in the new scalar, so even a tile
/// that starts where its tensor does is refused.
#[device(chip = 1)]
pub fn reinterpret_tile(
    device: &mut Device,
    bytes: &DramTensor<i8, m![1], m![S, R, W]>,
    halves: &mut DramTensor<f32, m![1], m![S, R, W / 4]>,
) {
    let landed: DmTensor<i8, m![1], m![S / 256], m![S % 256], m![R, W]> = bytes.to_dm(&mut device.tdma);
    // SAFETY: each FP32 cell is the four bytes it sits on, in order.
    let scales = unsafe {
        landed
            .view()
            .tile::<m![R / 4], 1, m![R / 4 = 1 # 2, R % 4, W]>(0)
            .reinterpret::<f32, m![R / 4 = 1 # 2, R % 4, W / 4]>()
    };
    scales.to_dram_view(
        &mut device.tdma,
        halves
            .view_mut()
            .tile::<m![R / 4], 1, m![S, R / 4 = 1 #{!} 2, R % 4, W / 4]>(0),
    );
}
