//! Device-to-device copies on the build's own backend, so an NPU build runs them on a chip.

use furiosa_opt_std::prelude::*;

/// A copy moves every byte of a large buffer and of slices at any offset, and leaves the bytes
/// around them as they were.
#[tokio::test]
async fn copies_exact_bytes_at_any_offset() -> Result<(), Error> {
    let mut device: Device = Device::new(Topology { chips: 1, pes: 8 })?;
    let bytes = (0..(8usize << 20) + 13)
        .map(|at| (at * 31 + (at >> 8)) as u8)
        .collect::<Vec<_>>();
    let src = HostBufferSlice::from(&bytes).to_hbm(&mut device.pdma).await?;
    let mut dst = HostBufferSlice::from(&vec![0; bytes.len()])
        .to_hbm(&mut device.pdma)
        .await?;

    src.copy(&mut device.pdma).output(&mut dst).await?;
    assert!(dst.to_host(&mut device.pdma).await?[..] == bytes[..]);
    let fresh = src.slice(.., 4097..)?.copy(&mut device.pdma).await?;
    assert!(fresh.to_host(&mut device.pdma).await?[..] == bytes[4097..]);

    // (source, destination, length), apart from each other and in no order.
    let moves = [
        (5 << 20, 1, 4095),
        (3, 2 << 20, 3 << 20),
        (4097, 6_000_002, 1),
        (7 << 20, 65_536, 65_536),
    ];
    let mut expected = bytes.clone();
    let mut aliases = moves.iter().map(|_| dst.alias(..)).collect::<Result<Vec<_>, _>>()?;
    let mut pairs = Vec::new();
    for (alias, (from, to, len)) in aliases.iter_mut().zip(moves) {
        expected[to..to + len].copy_from_slice(&bytes[from..from + len]);
        pairs.push((src.slice(.., from..from + len)?, alias.slice_mut(.., to..to + len)?));
    }
    device.pdma.copy(pairs).await?;
    assert!(dst.to_host(&mut device.pdma).await?[..] == expected[..]);
    assert!(src.to_host(&mut device.pdma).await?[..] == bytes[..]);
    Ok(())
}
