//! Tests for scatter/gather DMA operations.
//!
//! Equivalent PyTorch (K = Scatter_key, D = Payload, C = Cache_len):
//! ```python
//! cache = torch.zeros(C, D, dtype=torch.bfloat16)  # [612, 128]
//! data = torch.randn(K, D, dtype=torch.bfloat16)   # [512, 128]
//! index = torch.arange(K)                          # [512]
//! cache[index] = data                              # index_put along dim 0
//! assert (cache[:K] != 0).all()
//! assert (cache[K:] == 0).all()
//! ```

use furiosa_opt_examples::scatter_gather::{
    self, ByteRows, C, CL, D, FullSpm, G, K, WordRows, gather_u16_positions, scatter_i16_positions, scatter_minimal,
};
use furiosa_opt_std::prelude::*;

#[tokio::test]
async fn test_scatter_minimal() -> eyre::Result<()> {
    use furiosa_opt_examples::scatter_gather::{C, D, K};

    let _ = env_logger::try_init();
    let mut device = Device::new(scatter_minimal.topology())?;

    let data: DramTensor<bf16, m![1], m![K, D]> = HostTensor::<bf16, m![K, D]>::from_vec(
        (1..=<m![K, D]>::SIZE)
            .map(|i| bf16::from_f32(i as f32))
            .collect::<Vec<_>>(),
    )
    .to_dram(&mut device.pdma)
    .await?;

    // Convert row indices to byte offsets (scaled=true).
    let entry_bytes = (<m![D]>::SIZE * std::mem::size_of::<bf16>()) as i32;
    let index: DramTensor<i32, m![1], m![K]> =
        HostTensor::<i32, m![K]>::from_vec((0..<m![K]>::SIZE as i32).map(|i| i * entry_bytes).collect::<Vec<_>>())
            .to_dram(&mut device.pdma)
            .await?;

    let mut output: DramTensor<bf16, m![1], m![C, D]> =
        HostTensor::<bf16, m![C, D]>::zero().to_dram(&mut device.pdma).await?;

    launch(scatter_minimal, (&mut device, &data, &index, &mut output)).await?;

    let actual = output.to_host::<m![C, D]>(&mut device.pdma).await?.into_vec();
    let expected = Tensor::<bf16, m![C, D]>::from_vec(
        (0..<m![C, D]>::SIZE)
            .map(|i| bf16::from_f32(if i < <m![K, D]>::SIZE { (i + 1) as f32 } else { 0.0 }))
            .collect::<Vec<_>>(),
    )
    .into_vec();

    assert_eq!(actual, expected);

    Ok(())
}

/// Each gather writes its own half of the destination, and neither overwrites the other.
#[tokio::test]
async fn test_gather_into_view() -> eyre::Result<()> {
    use furiosa_opt_examples::scatter_gather::{A, D, G, K, gather_into_view};

    let mut device = Device::new(gather_into_view.topology())?;
    let table: DramTensor<bf16, m![1], m![K, D]> = HostTensor::<bf16, m![K, D]>::from_vec(
        (0..<m![K, D]>::SIZE)
            .map(|i| bf16::from_f32((i / D::SIZE) as f32))
            .collect::<Vec<_>>(),
    )
    .to_dram(&mut device.pdma)
    .await?;
    // The first half reads rows in order, the second in reverse.
    let rows = |half: usize, g: usize| if half == 0 { g } else { K::SIZE - 1 - g };
    let entry_bytes = D::SIZE * std::mem::size_of::<bf16>();
    let mut indices = Vec::new();
    for half in 0..A::SIZE {
        let offsets = (0..G::SIZE)
            .map(|g| (rows(half, g) * entry_bytes) as i32)
            .collect::<Vec<_>>();
        indices.push(
            HostTensor::<i32, m![G]>::from_vec(offsets)
                .to_dram::<m![1], m![G]>(&mut device.pdma)
                .await?,
        );
    }

    let output = launch(gather_into_view, (&mut device, &table, &indices[0], &indices[1])).await?;

    let expected = (0..A::SIZE)
        .flat_map(|half| {
            (0..G::SIZE).flat_map(move |g| std::iter::repeat_n(bf16::from_f32(rows(half, g) as f32), D::SIZE))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        output.to_host::<m![A, G, D]>(&mut device.pdma).await?.into_vec(),
        expected
    );
    Ok(())
}

/// Bytes of one row of `D` cells.
const ROW_BYTES: usize = D::SIZE * std::mem::size_of::<bf16>();

/// The row entry `i` names. `i / 32` tells apart the 32-entry descriptors, whose rows would repeat.
fn scrambled_row(i: usize, rows: usize) -> usize {
    (37 * i + 5 + i / 32) % rows
}

/// Runs `$kernel` on a table whose row `r` holds the number `r`, and checks that entry `g` gathers
/// `scrambled_row(g)`. An entry holds that row times `$row_step`.
macro_rules! gather_rows_in {
    ($kernel:ident, $Rows:ty, $row_step:expr, $Domain:ty, $Idx:ty) => {
        async {
            let mut device = Device::new(scatter_gather::$kernel.topology())?;
            let table: DramTensor<bf16, m![1], m![$Rows, D]> = HostTensor::<bf16, m![$Rows, D]>::from_vec(
                (0..<$Rows>::SIZE).flat_map(numbered_row).collect::<Vec<_>>(),
            )
            .to_dram(&mut device.pdma)
            .await?;
            let row = |g: usize| scrambled_row(g, <$Rows>::SIZE);
            let index: DramTensor<$Idx, m![1], m![$Domain]> = HostTensor::<$Idx, m![$Domain]>::from_vec(
                (0..<$Domain>::SIZE)
                    .map(|g| <$Idx>::try_from(row(g) * $row_step).unwrap())
                    .collect::<Vec<_>>(),
            )
            .to_dram(&mut device.pdma)
            .await?;

            let output = launch(scatter_gather::$kernel, (&mut device, &table, &index)).await?;

            let expected = (0..<$Domain>::SIZE)
                .flat_map(|g| numbered_row(row(g)))
                .collect::<Vec<_>>();
            assert_eq!(
                output.to_host::<m![$Domain, D]>(&mut device.pdma).await?.into_vec(),
                expected
            );
            eyre::Ok(())
        }
    };
}

#[tokio::test]
async fn test_gather_u32_byte_offsets() -> eyre::Result<()> {
    gather_rows_in!(gather_u32_byte_offsets, K, ROW_BYTES, G, u32).await
}

#[tokio::test]
async fn test_gather_u8_positions() -> eyre::Result<()> {
    gather_rows_in!(gather_u8_positions, ByteRows, 1, FullSpm, u8).await
}

/// The last positions pass the `i16` range.
#[tokio::test]
async fn test_gather_u16_positions() -> eyre::Result<()> {
    let mut device = Device::new(gather_u16_positions.topology())?;
    let table: DramTensor<bf16, m![1], m![WordRows, D]> =
        HostTensor::<bf16, m![WordRows, D]>::from_vec((0..WordRows::SIZE).flat_map(numbered_row).collect::<Vec<_>>())
            .to_dram(&mut device.pdma)
            .await?;
    let rows = (0..<m![CL, G]>::SIZE)
        .map(|g| scrambled_row(g, WordRows::SIZE))
        .collect::<Vec<_>>();
    let index: DramTensor<u16, m![1], m![CL, G]> =
        HostTensor::<u16, m![CL, G]>::from_vec(rows.iter().map(|&row| u16::try_from(row).unwrap()).collect::<Vec<_>>())
            .to_dram(&mut device.pdma)
            .await?;

    let output = launch(gather_u16_positions, (&mut device, &table, &index)).await?;

    let expected = rows.iter().copied().flat_map(numbered_row).collect::<Vec<_>>();
    assert_eq!(
        output.to_host::<m![CL, G, D]>(&mut device.pdma).await?.into_vec(),
        expected
    );
    Ok(())
}

/// Row `k` of the data, numbered from 1, lands on row `(37 * k + 5) % C`, and the rest stay zero. No
/// two rows share a target, as 37 is coprime with `C`.
#[tokio::test]
async fn test_scatter_i16_positions() -> eyre::Result<()> {
    let mut device = Device::new(scatter_i16_positions.topology())?;
    let data: DramTensor<bf16, m![1], m![K, D]> =
        HostTensor::<bf16, m![K, D]>::from_vec((1..=K::SIZE).flat_map(numbered_row).collect::<Vec<_>>())
            .to_dram(&mut device.pdma)
            .await?;
    let row = |k: usize| (37 * k + 5) % C::SIZE;
    let index: DramTensor<i16, m![1], m![K]> =
        HostTensor::<i16, m![K]>::from_vec((0..K::SIZE).map(|k| i16::try_from(row(k)).unwrap()).collect::<Vec<_>>())
            .to_dram(&mut device.pdma)
            .await?;
    let mut output: DramTensor<bf16, m![1], m![C, D]> =
        HostTensor::<bf16, m![C, D]>::zero().to_dram(&mut device.pdma).await?;

    launch(scatter_i16_positions, (&mut device, &data, &index, &mut output)).await?;

    let mut expected = vec![bf16::from_f32(0.0); <m![C, D]>::SIZE];
    for k in 0..K::SIZE {
        for (column, cell) in numbered_row(k + 1).enumerate() {
            expected[row(k) * D::SIZE + column] = cell;
        }
    }
    assert_eq!(output.to_host::<m![C, D]>(&mut device.pdma).await?.into_vec(), expected);
    Ok(())
}

/// The `D` cells of a row numbered `n`: `n / 256` in even columns and `n % 256` in odd ones, so every
/// number below 65,536 reads back distinct and exact in bf16.
fn numbered_row(n: usize) -> impl Iterator<Item = bf16> {
    (0..D::SIZE).map(move |column| bf16::from_f32(if column % 2 == 0 { n / 256 } else { n % 256 } as f32))
}
