use furiosa_opt_examples::compaction::{
    Candidate, Few, Kept, Long, Pick, Pool, Slice, Wide, Width, gathered, listed, narrowed, rowed, swept,
};
use furiosa_opt_std::prelude::*;

/// A slice's `count` kept places of `width`, picked by `seed`.
fn picks(seed: usize, width: usize, count: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..width).collect();
    order.sort_by_key(|&p| (p * 7919 + seed * 104_729) % 1009);
    let mut mask = vec![false; width];
    order.iter().take(count).for_each(|&p| mask[p] = true);
    mask
}

/// Keys of `width` a slice: `slice * 100 + place` where `keep` holds, negative elsewhere.
fn keys(width: usize, keep: impl Fn(usize, usize) -> bool) -> Vec<i32> {
    (0..Slice::SIZE)
        .flat_map(|s| (0..width).map(move |p| (s, p)))
        .map(|(s, p)| {
            if keep(s, p) {
                (s * 100 + p) as i32
            } else {
                -1 - (s * 100 + p) as i32
            }
        })
        .collect()
}

/// A slice's list after compacting `keys` over `previous`: the kept keys in order, zero to the end
/// of their last flit of eight, then `previous`.
fn compacted(keys: &[i32], previous: &[i32]) -> Vec<i32> {
    let kept: Vec<i32> = keys.iter().copied().filter(|v| *v >= 0).collect();
    let flit = kept.len().div_ceil(8) * 8;
    (0..previous.len())
        .map(|j| {
            if j < kept.len() {
                kept[j]
            } else if j < flit {
                0
            } else {
                previous[j]
            }
        })
        .collect()
}

#[tokio::test]
async fn compaction_keeps_stream_order_and_writes_only_up_to_the_last_flit() -> eyre::Result<()> {
    let mut device = Device::new(listed.topology())?;
    let previous: Vec<i32> = (0..Slice::SIZE * Kept::SIZE).map(|i| -1000 - i as i32).collect();
    let prev = HostTensor::<i32, m![Slice, Kept]>::from_vec(previous.clone())
        .to_hbm(&mut device.pdma)
        .await?;
    let cases = [
        keys(Candidate::SIZE, |s, p| picks(s, Candidate::SIZE, s % 17)[p]),
        keys(Candidate::SIZE, |_, _| true),
        keys(Candidate::SIZE, |_, _| false),
    ];
    for values in cases {
        let input = HostTensor::<i32, m![Slice, Candidate]>::from_vec(values.clone())
            .to_hbm(&mut device.pdma)
            .await?;
        let (list, counts) = launch(listed, (&mut device, &input, &prev)).await?;
        let list = list.to_host::<m![Slice, Kept]>(&mut device.pdma).await?.into_vec();
        let counts = counts.to_host::<m![Slice, 1 # 8]>(&mut device.pdma).await?.into_vec();
        for s in 0..Slice::SIZE {
            let slice = &values[s * Candidate::SIZE..][..Candidate::SIZE];
            assert_eq!(
                list[s * Kept::SIZE..][..Kept::SIZE],
                compacted(slice, &previous[s * Kept::SIZE..][..Kept::SIZE]),
                "slice {s}"
            );
            assert_eq!(
                counts[s * 8],
                slice.iter().filter(|v| **v >= 0).count() as i32,
                "slice {s}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn compaction_fills_a_list_shorter_than_its_stream() -> eyre::Result<()> {
    let mut device = Device::new(narrowed.topology())?;
    let previous: Vec<i32> = (0..Slice::SIZE * Few::SIZE).map(|i| -1000 - i as i32).collect();
    let prev = HostTensor::<i32, m![Slice, Few]>::from_vec(previous.clone())
        .to_hbm(&mut device.pdma)
        .await?;
    let values = keys(Wide::SIZE, |s, p| picks(s, Wide::SIZE, s % 9)[p]);
    let input = HostTensor::<i32, m![Slice, Wide]>::from_vec(values.clone())
        .to_hbm(&mut device.pdma)
        .await?;
    let list = launch(narrowed, (&mut device, &input, &prev)).await?;
    let list = list.to_host::<m![Slice, Few]>(&mut device.pdma).await?.into_vec();
    for s in 0..Slice::SIZE {
        let slice = &values[s * Wide::SIZE..][..Wide::SIZE];
        assert_eq!(
            list[s * Few::SIZE..][..Few::SIZE],
            compacted(slice, &previous[s * Few::SIZE..][..Few::SIZE]),
            "slice {s}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn compaction_leaves_bottom_padded_slices_unwritten() -> eyre::Result<()> {
    let mut device = Device::new(rowed.topology())?;
    let previous: Vec<i32> = (0..Slice::SIZE * Few::SIZE).map(|i| -1000 - i as i32).collect();
    let prev = HostTensor::<i32, m![Slice, Few]>::from_vec(previous.clone())
        .to_hbm(&mut device.pdma)
        .await?;
    let values = keys(Candidate::SIZE, |s, p| {
        picks(s, Candidate::SIZE, if s < 8 { s + 1 } else { s % 9 })[p]
    });
    let input = HostTensor::<i32, m![Slice, Candidate]>::from_vec(values.clone())
        .to_hbm(&mut device.pdma)
        .await?;
    let list = launch(rowed, (&mut device, &input, &prev)).await?;
    let list = list.to_host::<m![Slice, Few]>(&mut device.pdma).await?.into_vec();
    for s in 0..Slice::SIZE {
        let want = match s < 8 {
            true => compacted(
                &values[s * Candidate::SIZE..][..Candidate::SIZE],
                &previous[s * Few::SIZE..][..Few::SIZE],
            ),
            false => previous[s * Few::SIZE..][..Few::SIZE].to_vec(),
        };
        assert_eq!(list[s * Few::SIZE..][..Few::SIZE], want, "slice {s}");
    }
    Ok(())
}

/// A slice's list after compacting `keys` over `previous` when it may keep more than the list holds:
/// flit `f` of the compacted stream, zero after its last element, lands on flit `f` modulo the list.
fn swept_over(keys: &[i32], previous: &[i32]) -> Vec<i32> {
    let kept: Vec<i32> = keys.iter().copied().filter(|v| *v >= 0).collect();
    let mut list = previous.to_vec();
    for flit in 0..kept.len().div_ceil(8) {
        for lane in 0..8 {
            list[(flit * 8 % previous.len()) + lane] = kept.get(flit * 8 + lane).copied().unwrap_or(0);
        }
    }
    list
}

#[tokio::test]
async fn compaction_sweeps_a_list_it_overfills() -> eyre::Result<()> {
    let mut device = Device::new(swept.topology())?;
    let previous: Vec<i32> = (0..Slice::SIZE * Kept::SIZE).map(|i| -1000 - i as i32).collect();
    let prev = HostTensor::<i32, m![Slice, Kept]>::from_vec(previous.clone())
        .to_hbm(&mut device.pdma)
        .await?;
    let counts = [0, 1, 15, 16, 17, 64, 511, 512];
    let values = keys(Long::SIZE, |s, p| picks(s, Long::SIZE, counts[s % counts.len()])[p]);
    let input = HostTensor::<i32, m![Slice, Long]>::from_vec(values.clone())
        .to_hbm(&mut device.pdma)
        .await?;
    let list = launch(swept, (&mut device, &input, &prev)).await?;
    let list = list.to_host::<m![Slice, Kept]>(&mut device.pdma).await?.into_vec();
    for s in 0..Slice::SIZE {
        assert_eq!(
            list[s * Kept::SIZE..][..Kept::SIZE],
            swept_over(
                &values[s * Long::SIZE..][..Long::SIZE],
                &previous[s * Kept::SIZE..][..Kept::SIZE]
            ),
            "slice {s}"
        );
    }
    Ok(())
}

/// The rows a row's nonnegative keys name, gathered in key order, as many as the kernel counted.
#[tokio::test]
async fn compaction_counts_what_the_next_gather_reads() -> eyre::Result<()> {
    let mut device = Device::new(gathered.topology())?;
    let row_bytes = (Width::SIZE * 4) as i32;
    let table: Vec<i32> = (0..Pool::SIZE * Width::SIZE).map(|i| i as i32).collect();
    let rows = HostTensor::<i32, m![Pool, Width]>::from_vec(table.clone())
        .to_hbm(&mut device.pdma)
        .await?;
    for kept in [0, 1, 9, Pick::SIZE] {
        let mask = picks(kept, Pool::SIZE, kept);
        let keys: Vec<i32> = (0..Pool::SIZE)
            .map(|p| if mask[p] { p as i32 * row_bytes } else { -1 - p as i32 })
            .collect();
        let input = HostTensor::<i32, m![Pool]>::from_vec(keys)
            .to_hbm(&mut device.pdma)
            .await?;
        let (gathered_rows, counts) = launch(gathered, (&mut device, &input, &rows)).await?;
        let gathered_rows = gathered_rows
            .to_host::<m![Pick, Width]>(&mut device.pdma)
            .await?
            .into_vec();
        let counts = counts.to_host::<m![1 # 8]>(&mut device.pdma).await?.into_vec();
        assert_eq!(counts[0], kept as i32, "kept {kept}");
        let order: Vec<usize> = (0..Pool::SIZE).filter(|&p| mask[p]).collect();
        for (j, &p) in order.iter().enumerate() {
            assert_eq!(
                gathered_rows[j * Width::SIZE..][..Width::SIZE],
                table[p * Width::SIZE..][..Width::SIZE],
                "kept {kept}, entry {j}"
            );
        }
    }
    Ok(())
}

/// Slice `s` holds `s % 5` ranks below four among its six, and ranks below four in its two padding
/// slots: the list keeps the live ones and zero after them.
#[tokio::test]
async fn compaction_skips_the_padding_of_its_input() -> eyre::Result<()> {
    use furiosa_opt_examples::compaction::{Best, Scored, Slot, padded};

    let mut device = Device::new(padded.topology())?;
    let kept = |slice: usize| {
        (0..Scored::SIZE)
            .filter(move |&rank| rank < slice % 5)
            .map(|rank| rank as f32)
    };
    let ranks: Vec<f32> = (0..Slice::SIZE)
        .flat_map(|slice| {
            let live = (0..Scored::SIZE).map(move |rank| if rank < slice % 5 { rank as f32 } else { 9.0 });
            live.chain([-1.0, -2.0])
        })
        .collect();
    let ranks = HostTensor::<f32, m![Slice, Slot]>::from_vec(ranks)
        .to_hbm(&mut device.pdma)
        .await?;
    let output = launch(padded, (&mut device, &ranks)).await?;
    let output = output.to_host::<m![Slice, Best]>(&mut device.pdma).await?.into_vec();
    let expected: Vec<f32> = (0..Slice::SIZE)
        .flat_map(|slice| kept(slice).chain(std::iter::repeat(0.0)).take(Best::SIZE))
        .collect();
    assert_eq!(output, expected);
    Ok(())
}
