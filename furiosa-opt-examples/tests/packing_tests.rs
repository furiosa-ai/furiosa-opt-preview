use furiosa_opt_examples::packing::{Item, Row, Slice, packed};
use furiosa_opt_std::prelude::*;

/// A packed commit keeps each row's five items and drops the sixth, back to back.
#[tokio::test]
async fn packing_writes_rows_back_to_back() -> eyre::Result<()> {
    let mut device = Device::new(packed.topology())?;
    let held = 6;
    let value = |s: usize, r: usize, i: usize| (s * 1000 + r * 10 + i) as i32;
    let rows: Vec<i32> = (0..Slice::SIZE * Row::SIZE * held)
        .map(|n| {
            let (s, r, i) = (n / (Row::SIZE * held), n / held % Row::SIZE, n % held);
            if i < Item::SIZE { value(s, r, i) } else { -1 }
        })
        .collect();
    let input = HostTensor::<i32, m![Slice, Row, Item # 6]>::from_vec(rows)
        .to_hbm(&mut device.pdma)
        .await?;
    let output = launch(packed, (&mut device, &input)).await?;
    let output = output
        .to_host::<m![Slice, Row, Item]>(&mut device.pdma)
        .await?
        .into_vec();
    let expected: Vec<i32> = (0..Slice::SIZE)
        .flat_map(|s| (0..Row::SIZE).flat_map(move |r| (0..Item::SIZE).map(move |i| value(s, r, i))))
        .collect();
    assert_eq!(output, expected);
    Ok(())
}
