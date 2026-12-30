#![expect(clippy::type_complexity)]

use furiosa_opt_std::prelude::*;

axes![A = 4096, B = 8];
axes![S = 64, Y = 4, R8 = 8, R4 = 4, R2 = 2];

type Chip = m![1];
type Cluster = m![1 # 2];

#[device(chip = 1)]
pub fn fetch_commit_simple(
    device: &mut Device,
    input: &DramTensor<i8, m![1], m![A, B]>,
) -> DramTensor<i32, m![1], m![B, A]> {
    // Element's innermost axis must match the source's innermost (B, stride 1) so that the
    // DMA tail contains the full B axis (8 × i8 = 8 bytes), satisfying min_align = 8.
    let input_dm = input.to_dm::<Cluster, m![A / 16], m![A / 8 % 2, A % 8, B]>(&mut device.tdma);

    let fetch_and_commit_tensor: DmTensor<i32, Chip, Cluster, m![A / 16], m![A / 8 % 2, A % 8, B]> = device
        .main
        .begin(input_dm.view())
        .fetch::<m![A / 8 % 2], m![A % 8, B]>()
        .fetch_cast::<i32>()
        .collect::<m![A / 8 % 2, A % 8], m![B]>()
        .commit_trim::<m![B]>()
        .commit();

    fetch_and_commit_tensor.to_dram(&mut device.tdma)
}

/// Defines a kernel that takes a `$D` stream through every stage that computes nothing: fetch, switch,
/// collect, transpose and commit. `$Rows` rows of `$D` take 8 B and `$flit` cells 32 B.
macro_rules! move_kernel {
    ($name:ident, $D:ty, $Rows:ident, $flit:literal) => {
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            input: &DramTensor<$D, m![1], m![S, $Rows, B]>,
        ) -> DramTensor<$D, m![1], m![S, Y, B, $Rows]> {
            let input_dm: DmTensor<$D, Chip, Cluster, m![S, 1 # 4], m![$Rows, B]> = input.to_dm(&mut device.tdma);
            let moved: DmTensor<$D, Chip, Cluster, m![S, Y], m![B, $Rows]> = device
                .main
                .begin(input_dm.view())
                .fetch::<m![$Rows], m![B]>()
                .switch::<m![S, Y], m![$Rows]>(SwitchConfig::CustomBroadcast { ring_size: 4 })
                .collect::<m![$Rows], m![B # $flit]>()
                .transpose::<m![B], m![$Rows # $flit]>()
                .commit_trim::<m![$Rows]>()
                .commit();
            moved.to_dram(&mut device.tdma)
        }
    };
}

move_kernel!(move_u8, u8, R8, 32);
move_kernel!(move_u16, u16, R4, 16);
move_kernel!(move_u32, u32, R2, 8);

/// Widens `u16` to `i32`: the Fetch Adapter converts it as an `i16`, and the mask clears the sign
/// extension.
#[device(chip = 1)]
pub fn widen_u16(device: &mut Device, input: &DramTensor<u16, m![1], m![A, B]>) -> DramTensor<i32, m![1], m![A, B]> {
    let input_dm = input.to_dm::<Cluster, m![A / 16], m![A % 16, B]>(&mut device.tdma);
    // SAFETY: each `i16` cell is the `u16` cell it sits on.
    let signed = unsafe { input_dm.reinterpret::<i16, m![A % 16, B]>() };
    let widened: DmTensor<i32, Chip, Cluster, m![A / 16], m![A % 16, B]> = device
        .main
        .begin(signed)
        .fetch::<m![A % 16], m![B]>()
        .fetch_cast::<i32>()
        .collect::<m![A % 16], m![B]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0xffff)
        .vector_final()
        .commit_trim::<m![B]>()
        .commit();
    widened.to_dram(&mut device.tdma)
}
