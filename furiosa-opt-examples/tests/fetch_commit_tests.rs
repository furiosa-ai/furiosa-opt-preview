use furiosa_opt_examples::fetch_commit::{
    A, B, R2, R4, R8, S, Y, fetch_commit_simple, move_u8, move_u16, move_u32, widen_u16,
};
use furiosa_opt_std::prelude::*;

#[tokio::test]
async fn test_fetch_commit_simple_host() -> eyre::Result<()> {
    let mut device = Device::new(fetch_commit_simple.topology())?;

    // Create input tensor with shape (A=4096)(B=8).
    let input = HostTensor::<i8, m![A, B]>::from_vec((0..32768).map(|x| x as i8).collect::<Vec<_>>())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    // Call the device function.
    let output = launch(fetch_commit_simple, (&mut device, &input)).await?;

    let mut expected = vec![0i32; 4096 * 8];
    let mut idx = 0;
    for b in 0..8 {
        for a in 0..4096 {
            expected[idx] = ((a * 8 + b) as i8) as i32;
            idx += 1;
        }
    }

    assert_eq!(
        output.to_host::<m![B, A]>(&mut device.pdma).await?.into_inner(),
        Tensor::<_, m![B, A], CurrentBackend>::from_vec(expected)
    );

    Ok(())
}

/// Every `Y` holds the input with its rows and columns swapped. Half of the values set the top bit.
macro_rules! move_test {
    ($test:ident, $kernel:ident, $D:ty, $Rows:ident) => {
        #[tokio::test]
        async fn $test() -> eyre::Result<()> {
            let (rows, columns) = ($Rows::SIZE, B::SIZE);
            let value = |s: usize, r: usize, b: usize| (((s * rows + r) * columns + b) as $D).reverse_bits();
            let mut device = Device::new($kernel.topology())?;
            let input = HostTensor::<$D, m![S, $Rows, B]>::from_vec(
                (0..S::SIZE).flat_map(|s| (0..rows).flat_map(move |r| (0..columns).map(move |b| value(s, r, b)))),
            )
            .to_dram::<m![1], m![S, $Rows, B]>(&mut device.pdma)
            .await?;

            let output = launch($kernel, (&mut device, &input)).await?;

            let mut expected = Vec::new();
            for s in 0..S::SIZE {
                for _ in 0..Y::SIZE {
                    for b in 0..columns {
                        expected.extend((0..rows).map(|r| value(s, r, b)));
                    }
                }
            }
            assert_eq!(
                output
                    .to_host::<m![S, Y, B, $Rows]>(&mut device.pdma)
                    .await?
                    .into_vec(),
                expected
            );
            Ok(())
        }
    };
}

move_test!(test_move_u8, move_u8, u8, R8);
move_test!(test_move_u16, move_u16, u16, R4);
move_test!(test_move_u32, move_u32, u32, R2);

/// Half of the values pass the `i16` range.
#[tokio::test]
async fn test_widen_u16() -> eyre::Result<()> {
    let values = (0..<m![A, B]>::SIZE)
        .map(|i| u16::try_from(2 * i + 1).unwrap())
        .collect::<Vec<_>>();
    let mut device = Device::new(widen_u16.topology())?;
    let input = HostTensor::<u16, m![A, B]>::from_vec(values.clone())
        .to_dram::<m![1], m![A, B]>(&mut device.pdma)
        .await?;

    let output = launch(widen_u16, (&mut device, &input)).await?;

    let expected = values.into_iter().map(i32::from).collect::<Vec<_>>();
    assert_eq!(output.to_host::<m![A, B]>(&mut device.pdma).await?.into_vec(), expected);
    Ok(())
}
