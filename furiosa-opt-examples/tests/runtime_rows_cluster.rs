use furiosa_opt_examples::runtime_rows_cluster::{C, Group, Lane, Out, Red, runtime_rows_cluster};
use furiosa_opt_std::prelude::*;

type Output = m![C, Group, Out, Lane];

/// Per-cluster prefix writes each cluster's live groups and preserves tail rows past each cluster's count.
#[tokio::test]
async fn per_cluster_prefix_preserves_independent_tails() -> eyre::Result<()> {
    let mut ctx = Device::new(runtime_rows_cluster.topology())?;
    let rows = Group::SIZE * Lane::SIZE;
    let input = HostTensor::<bf16, m![C, Group, Lane, Red]>::from_vec(
        (0..C::SIZE * rows * Red::SIZE).map(|i| bf16::from_f32(f32::from(i16::try_from(i % 17).unwrap()) - 8.0)),
    )
    .to_hbm::<m![1], m![C, Group, Lane, Red]>(&mut ctx.pdma)
    .await?;
    let weight = HostTensor::<bf16, m![C, Out, Red]>::from_vec(
        (0..C::SIZE * Out::SIZE * Red::SIZE).map(|i| bf16::from_f32(f32::from(i16::try_from(i % 11).unwrap()) - 5.0)),
    )
    .to_hbm::<m![1], m![C, Out, Red]>(&mut ctx.pdma)
    .await?;
    let at = |c: usize, g: usize, o: usize, l: usize| ((c * Group::SIZE + g) * Out::SIZE + o) * Lane::SIZE + l;
    let expected = |c: usize, g: usize, o: usize, l: usize| -> f32 {
        let row = g * Lane::SIZE + l;
        let in_base = (c * rows + row) * Red::SIZE;
        let w_base = (c * Out::SIZE + o) * Red::SIZE;
        (0..Red::SIZE)
            .map(|k| {
                let a = i16::try_from((in_base + k) % 17).unwrap() - 8;
                let b = i16::try_from((w_base + k) % 11).unwrap() - 5;
                f32::from(a) * f32::from(b)
            })
            .sum()
    };
    // Cluster 0: 4 groups (32 rows), Cluster 1: 16 groups (128 rows); plus swapped and edge cases.
    for pair in [[4, 16], [16, 4], [0, 8], [7, 0], [-1, 17]] {
        let counts = HostTensor::<i32, m![C]>::from_vec(pair)
            .to_hbm::<m![1], m![C]>(&mut ctx.pdma)
            .await?;
        let mut output = HostTensor::<f32, Output>::from_vec(vec![-9876.0; C::SIZE * rows * Out::SIZE])
            .to_hbm::<m![1], Output>(&mut ctx.pdma)
            .await?;
        launch(runtime_rows_cluster, (&mut ctx, &counts, &input, &weight, &mut output)).await?;
        let output = output.to_host::<Output>(&mut ctx.pdma).await?.into_vec();
        for c in 0..C::SIZE {
            let live = usize::try_from(pair[c]).unwrap_or(0).min(Group::SIZE);
            for g in 0..Group::SIZE {
                for o in 0..Out::SIZE {
                    for l in 0..Lane::SIZE {
                        let got = output[at(c, g, o, l)];
                        let want = if g < live { expected(c, g, o, l) } else { -9876.0 };
                        assert_eq!(got.to_bits(), want.to_bits(), "pair={pair:?} c={c} g={g} o={o} l={l}");
                    }
                }
            }
        }
    }
    Ok(())
}
