//! Bounded slice-local compaction with `vector_compact`: each slice keeps the elements its tag
//! admits, in stream order, at the front of a list; the last flit is zero-padded and nothing past
//! it is written. A slice keeping more than its list holds sweeps the list again. A reduce over the
//! same tags counts the list, and a later command can read that count.

use furiosa_opt_std::prelude::*;

axes![
    Slice = 64,
    Candidate = 16,
    Kept = 16,
    Wide = 32,
    Few = 8,
    Row = 8,
    Long = 512
];

type Chip = m![1];
type Cluster = m![1];

fn nonnegative() -> TagGuard {
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore])
}

/// Each slice's nonnegative keys, compacted over `previous`, and how many there are.
#[device(chip = 1, pe = 1)]
pub fn listed(
    device: &mut Device,
    keys: &HbmTensor<i32, Chip, m![Slice, Candidate]>,
    previous: &HbmTensor<i32, Chip, m![Slice, Kept]>,
) -> (
    HbmTensor<i32, Chip, m![Slice, Kept]>,
    HbmTensor<i32, Chip, m![Slice, 1 # 8]>,
) {
    let keys: DmTensor<i32, Chip, Cluster, m![Slice], m![Candidate]> = keys.to_dm(&mut device.tdma);
    let mut list: DmTensor<i32, Chip, Cluster, m![Slice], m![Kept]> = previous.to_dm(&mut device.tdma);
    device
        .main
        .begin(keys.view())
        .fetch::<m![Candidate / 8], m![Candidate % 8]>()
        .collect::<m![Candidate / 8], m![Candidate % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]))
        .vector_compact::<m![Kept / 8], m![Kept % 8]>(nonnegative())
        .vector_final()
        .commit_trim::<m![Kept % 8]>()
        .commit_view(list.view_mut());
    let counts: DmTensor<i32, Chip, Cluster, m![Slice], m![1 # 8]> = device
        .main
        .begin(keys.view())
        .fetch::<m![Candidate / 8], m![Candidate % 8]>()
        .collect::<m![Candidate / 8], m![Candidate % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(nonnegative(), 1))
        .vector_narrow_split::<m![Candidate / 4], m![Candidate % 4]>()
        .vector_intra_slice_reduce::<Candidate, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    (list.to_hbm(&mut device.tdma), counts.to_hbm(&mut device.tdma))
}

/// Each slice's nonnegative keys of 32 into a list of 8 over `previous`.
#[device(chip = 1, pe = 1)]
pub fn narrowed(
    device: &mut Device,
    keys: &HbmTensor<i32, Chip, m![Slice, Wide]>,
    previous: &HbmTensor<i32, Chip, m![Slice, Few]>,
) -> HbmTensor<i32, Chip, m![Slice, Few]> {
    let keys: DmTensor<i32, Chip, Cluster, m![Slice], m![Wide]> = keys.to_dm(&mut device.tdma);
    let mut list: DmTensor<i32, Chip, Cluster, m![Slice], m![Few]> = previous.to_dm(&mut device.tdma);
    device
        .main
        .begin(keys.view())
        .fetch::<m![Wide / 8], m![Wide % 8]>()
        .collect::<m![Wide / 8], m![Wide % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]))
        .vector_compact::<m![1], m![Few]>(nonnegative())
        .vector_final()
        .commit_trim::<m![Few]>()
        .commit_view(list.view_mut());
    list.to_hbm(&mut device.tdma)
}

/// Eight rows' nonnegative keys, a row a slice, into a list of 8 over `previous`; the other 56
/// slices hold keys too, at most a list's, and their commits are off (`#{!}`).
#[device(chip = 1, pe = 1)]
pub fn rowed(
    device: &mut Device,
    keys: &HbmTensor<i32, Chip, m![Slice, Candidate]>,
    previous: &HbmTensor<i32, Chip, m![Slice, Few]>,
) -> HbmTensor<i32, Chip, m![Slice, Few]> {
    let keys: DmTensor<i32, Chip, Cluster, m![Slice], m![Candidate]> = keys.to_dm(&mut device.tdma);
    // SAFETY: the first eight slices are the rows; the others are padding that holds keys.
    let keys = unsafe { keys.reshape::<Chip, Cluster, m![Row # 64], m![Candidate]>() };
    let mut list: DmTensor<i32, Chip, Cluster, m![Slice], m![Few]> = previous.to_dm(&mut device.tdma);
    // SAFETY: as above.
    let rows = unsafe { list.view_mut().reshape::<Chip, Cluster, m![Row #{!} 64], m![Few]>() };
    device
        .main
        .begin(keys.view())
        .fetch::<m![Candidate / 8], m![Candidate % 8]>()
        .collect::<m![Candidate / 8], m![Candidate % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]))
        .vector_compact::<m![1], m![Few]>(nonnegative())
        .vector_final()
        .commit_trim::<m![Few]>()
        .commit_view(rows);
    list.to_hbm(&mut device.tdma)
}

/// Each slice's nonnegative keys of 512 into a list of 16 over `previous`.
#[device(chip = 1, pe = 1)]
pub fn swept(
    device: &mut Device,
    keys: &HbmTensor<i32, Chip, m![Slice, Long]>,
    previous: &HbmTensor<i32, Chip, m![Slice, Kept]>,
) -> HbmTensor<i32, Chip, m![Slice, Kept]> {
    let keys: DmTensor<i32, Chip, Cluster, m![Slice], m![Long]> = keys.to_dm(&mut device.tdma);
    let mut list: DmTensor<i32, Chip, Cluster, m![Slice], m![Kept]> = previous.to_dm(&mut device.tdma);
    device
        .main
        .begin(keys.view())
        .fetch::<m![Long / 8], m![Long % 8]>()
        .collect::<m![Long / 8], m![Long % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]))
        .vector_compact::<m![Kept / 8], m![Kept % 8]>(nonnegative())
        .vector_final()
        .commit_trim::<m![Kept % 8]>()
        .commit_view(list.view_mut());
    list.to_hbm(&mut device.tdma)
}

axes![Pool = 128, Pick = 64, Width = 8];

/// One row's nonnegative keys, byte offsets of `table` rows, compacted into a list and counted; the
/// gather that follows reads the list's first `count` rows, `count` being the kernel's own.
#[device(chip = 1, pe = 1)]
pub fn gathered(
    device: &mut Device,
    keys: &HbmTensor<i32, Chip, m![Pool]>,
    table: &HbmTensor<i32, Chip, m![Pool, Width]>,
) -> (HbmTensor<i32, Chip, m![Pick, Width]>, HbmTensor<i32, Chip, m![1 # 8]>) {
    let keys: DmTensor<i32, Chip, Cluster, m![1 # 64], m![Pool]> = keys.to_dm(&mut device.tdma);
    let mut list = DmTensor::<i32, Chip, Cluster, m![1 # 64], m![Pick]>::new();
    list.view_mut().memset(0, &mut device.sub);
    device
        .main
        .begin(keys.view())
        .fetch::<m![Pool / 8], m![Pool % 8]>()
        .collect::<m![Pool / 8], m![Pool % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]))
        .vector_compact::<m![Pick / 8], m![Pick % 8]>(nonnegative())
        .vector_final()
        .commit_trim::<m![Pick % 8]>()
        .commit_view(list.view_mut());
    let counts: DmTensor<i32, Chip, Cluster, m![1 # 64], m![1 # 8]> = device
        .main
        .begin(keys.view())
        .fetch::<m![Pool / 8], m![Pool % 8]>()
        .collect::<m![Pool / 8], m![Pool % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(nonnegative(), 1))
        .vector_narrow_split::<m![Pool / 4], m![Pool % 4]>()
        .vector_intra_slice_reduce::<Pool, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let list: HbmTensor<i32, Chip, m![Pick]> = list.to_hbm(&mut device.tdma);
    let counts: HbmTensor<i32, Chip, m![1 # 8]> = counts.to_hbm(&mut device.tdma);
    let count = counts.view().to_spm(&mut device.tdma);
    let rows: DmTensor<i32, Chip, Cluster, m![Pick], m![Width]> = table
        .gather::<m![Pool], m![Width]>()
        .by_byte_offsets::<m![Pick]>(&list)
        .sparse_prefix(count)
        .to_dm(&mut device.tdma);
    (rows.to_hbm(&mut device.tdma), counts)
}

axes![Slot = 8, Scored = 6, Best = 4];

/// Each slice's six ranks held eight wide, the ranks below four compacted into a list of four: the
/// two padding slots hold ranks too and are not kept.
#[device(chip = 1, pe = 1)]
pub fn padded(
    device: &mut Device,
    ranks: &HbmTensor<f32, Chip, m![Slice, Slot]>,
) -> HbmTensor<f32, Chip, m![Slice, Best]> {
    let ranks: DmTensor<f32, Chip, Cluster, m![Slice], m![Slot]> = ranks.to_dm(&mut device.tdma);
    // SAFETY: a slice's eight slots are its six ranks, then two slots of padding.
    let ranks = unsafe { ranks.reshape::<Chip, Cluster, m![Slice], m![Scored # 8]>() };
    // A slice keeping nothing writes no flit, so the list starts from zero.
    let mut compacted = DmTensor::<f32, Chip, Cluster, m![Slice], m![Best]>::new();
    compacted.view_mut().memset(0.0, &mut device.sub);
    device
        .main
        .begin(ranks.view())
        .fetch::<m![1], m![Scored # 8]>()
        .collect::<m![1], m![Scored # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(const { Best::SIZE as f32 }),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_compact::<m![1], m![Best # 8]>(TagGuard::matches([
            BitReq::One,
            BitReq::Ignore,
            BitReq::Ignore,
            BitReq::Ignore,
        ]))
        .vector_final()
        .commit_trim::<m![Best]>()
        .commit_view(compacted.view_mut());
    compacted.to_hbm(&mut device.tdma)
}
