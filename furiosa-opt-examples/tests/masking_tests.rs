use furiosa_opt_examples::masking::{Byte, Item, Row, Slice, masked, masked_halves};
use furiosa_opt_std::prelude::*;

/// Each row's 63 items, then poison in its 64th slot.
fn rows() -> Vec<i8> {
    (0..Slice::SIZE * Row::SIZE * Byte::SIZE)
        .map(|n| {
            if n % Byte::SIZE < Item::SIZE {
                (n % 101) as i8
            } else {
                -77
            }
        })
        .collect()
}

/// The rows with the 64th slot zeroed.
fn filled() -> Vec<i8> {
    rows()
        .into_iter()
        .enumerate()
        .map(|(n, v)| if n % Byte::SIZE < Item::SIZE { v } else { 0 })
        .collect()
}

/// A fetch reading a whole row a packet fills the 64th slot with zero.
#[tokio::test]
async fn masking_fills_the_tail_of_each_row() -> eyre::Result<()> {
    let mut device = Device::new(masked.topology())?;
    let input = HostTensor::<i8, m![Slice, Row, Byte]>::from_vec(rows())
        .to_hbm(&mut device.pdma)
        .await?;
    let output = launch(masked, (&mut device, &input)).await?;
    let output = output
        .to_host::<m![Slice, Row, Byte]>(&mut device.pdma)
        .await?
        .into_vec();
    assert_eq!(output, filled());
    Ok(())
}

/// A fetch reading half a row a packet fills the 64th slot, at the last half of each row.
#[tokio::test]
async fn masking_fills_the_last_chunk_of_each_row() -> eyre::Result<()> {
    let mut device = Device::new(masked_halves.topology())?;
    let input = HostTensor::<i8, m![Slice, Row, Byte]>::from_vec(rows())
        .to_hbm(&mut device.pdma)
        .await?;
    let output = launch(masked_halves, (&mut device, &input)).await?;
    let output = output
        .to_host::<m![Slice, Row, Byte]>(&mut device.pdma)
        .await?
        .into_vec();
    assert_eq!(output, filled());
    Ok(())
}
