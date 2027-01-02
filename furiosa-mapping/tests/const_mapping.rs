//! `M::CONST` against the mapping it reflects, and the relabelings it proves against the cells.

use furiosa_mapping::*;
use std::collections::BTreeMap;

axes![Row = 64, Outer = 4, Inner = 8, Three = 3, X = 4, Y = 8, Flat = 32];

mod other {
    use furiosa_mapping::*;

    axes![Row = 64, Inner = 16, X = 8];
}

/// The device tells axes apart by name alone.
type Coordinates = BTreeMap<&'static str, usize>;

/// The coordinate of each axis at element `at`, or the padding it is. Digits of one axis add up, and
/// past their extent or the axis's end there is no cell.
fn coordinates(mapping: &ConstMapping, mut at: usize) -> Result<Coordinates, PaddingKind> {
    let (mut digits, mut axes) = (BTreeMap::<_, usize>::new(), BTreeMap::<_, usize>::new());
    let mut past = false;
    let mut inside = mapping.size();
    assert!(at < inside, "an element past the mapping");
    for factor in mapping.factors() {
        if let Factor::Padding { kind, live, extent } = *factor {
            inside = inside / extent * live;
            if at >= inside {
                return Err(kind);
            }
            continue;
        }
        let extent = factor.extent();
        inside /= extent;
        let digit = at / inside;
        at %= inside;
        match *factor {
            Factor::Axis { name, size, stride, .. } => {
                let sum = digits.entry((name.as_str(), size, stride, extent)).or_default();
                *sum += digit;
                let coordinate = axes.entry((name.as_str(), size)).or_default();
                *coordinate += digit * stride;
                past |= *sum >= extent || *coordinate >= size;
            }
            Factor::Padding { .. } | Factor::Copies { .. } => {}
            Factor::Opaque { .. } => panic!("an opaque factor has no coordinates"),
        }
    }
    let mut found = Coordinates::new();
    for ((name, _), coordinate) in axes {
        *found.entry(name).or_default() += coordinate;
    }
    found.retain(|_, value| *value > 0);
    if past { Err(PaddingKind::Bottom) } else { Ok(found) }
}

/// Every element of `CONST` is the cell that the mapping itself places there.
fn assert_reflects<E: M>() {
    assert_eq!(E::CONST.size(), E::SIZE);
    for at in 0..E::SIZE {
        let want = E::map(at).finalize(PaddingKind::Bottom).into_result();
        let want = want.map(|cell| cell.iter().map(|(name, &value)| (name.as_str(), value)).collect());
        assert_eq!(coordinates(&E::CONST, at), want, "element {at} of {:?}", E::to_value());
    }
}

#[test]
fn reflects_the_cells_of_a_mapping() {
    assert_reflects::<m![1]>();
    assert_reflects::<m![Row / 8, Row % 8]>();
    assert_reflects::<m![Row % 8, Outer, Row / 8]>();
    assert_reflects::<m![[Outer, Inner] / 16, [Outer, Inner] % 16]>();
    assert_reflects::<m![[Outer, Inner] = 16]>();
    assert_reflects::<m![Row = 3, 2, Inner # 16]>();
    assert_reflects::<m![1 #{!} 4, Outer #{0} 8]>();
    assert_reflects::<m![Outer # 8 / 2, 1 # 4 % 2]>();
    assert_reflects::<m![X, X]>();
    assert_reflects::<m![Y / 2, Y % 4]>();
    assert_reflects::<m![Inner, { Symbol<other::Inner> }]>();
}

/// Padding to no multiple of what is inside keeps every cell, under any operator that cuts no digit.
#[test]
fn reflects_uneven_padding() {
    assert_reflects::<m![Three # 8]>();
    assert_reflects::<m![Three #{!} 8, X]>();
    assert_reflects::<m![X, Three # 8]>();
    assert_reflects::<m![[X, Three] #{0} 32, Inner % 2]>();
    assert_reflects::<m![Row = 3 # 4, 2]>();
    assert_reflects::<m![Row % 8 # 12]>();
    assert_reflects::<m![[Three # 8, X] #{!} 40]>();
    assert_reflects::<m![[Three # 8, X] # 40]>();
    assert_reflects::<m![[Three # 8, X] % 4, [Three # 8, X] / 4]>();
    assert_reflects::<m![[Outer, Three # 8] % 8, [Outer, Three # 8] / 8]>();
    assert_reflects::<m![Three # 8 / 4, Three # 8 % 4]>();
    assert_reflects::<m![Three # 6 = 5]>();
    assert_reflects::<m![[X, Three] # 32 = 12]>();
    assert_reflects::<m![[X, Three] # 32 = 20]>();
}

/// A split or a prefix of uneven padding is refused where it would move a cell.
#[test]
fn splits_uneven_padding_only_into_its_cells() {
    for whole in [
        <m![Three # 8]>::CONST,
        <m![Three #{!} 8, X]>::CONST,
        <m![Outer, Three # 8]>::CONST,
        <m![[Outer, Three] # 16]>::CONST,
        <m![X = 2, [Row % 2] # 3]>::CONST,
        <m![[X, Three # 4] #{0} 24]>::CONST,
    ] {
        for size in 1..=whole.size() {
            if let Some(prefix) = whole.try_prefix(size) {
                assert_eq!(prefix.size(), size);
                assert!((0..size).all(|at| coordinates(&prefix, at) == coordinates(&whole, at)));
            }
            if let Some((outer, inner)) = whole.try_split_tail(size) {
                assert_eq!((outer.size() * size, inner.size()), (whole.size(), size));
                assert!(outer.concat(inner).eq(whole), "{whole:?} at {size}");
            }
        }
        assert!(whole.try_split_tail(whole.size()).is_some() && whole.try_split_tail(1).is_some());
    }
    assert!(<m![X = 2, [Row % 2] # 3]>::CONST.try_split_tail(2).is_none());
}

/// Two spellings of one mapping are equal, whatever digits they are written in.
#[test]
fn joins_neighbouring_digits() {
    assert!(<m![Row / 8, Row % 8]>::CONST.eq(<m![Row]>::CONST));
    assert!(<m![2, 4]>::CONST.eq(<m![8]>::CONST));
    assert!(!<m![Row % 8, Row / 8]>::CONST.eq(<m![Row]>::CONST));

    let whole = <m![Row, Inner]>::CONST;
    let (outer, inner) = whole.try_split_tail(16).unwrap();
    assert_eq!((outer.size(), inner.size()), (32, 16));
    assert!(outer.concat(inner).eq(whole));
    assert!(whole.try_split_tail(7).is_none());
    assert!(
        <m![1, 2, Outer]>::CONST
            .first_named()
            .unwrap()
            .same_axis(Factor::axis::<Outer>())
    );
    assert!(<m![2]>::CONST.first_named().is_none());
}

/// A resize keeps the first elements of an axis, whether or not their count divides it.
#[test]
fn resize_keeps_the_leading_elements() {
    for (kept, size) in [
        (<m![Row = 3]>::CONST, 3),
        (<m![Row = 4]>::CONST, 4),
        (<m![Row = 64]>::CONST, 64),
    ] {
        assert_eq!(kept.size(), size);
        for at in 1..size {
            assert_eq!(
                coordinates(&kept, at),
                Ok(BTreeMap::from([("Row", at)])),
                "{at} of {size}"
            );
        }
    }
}

/// A prefix of several axes is a product of digits only where it holds whole inner ones.
#[test]
fn refuses_a_prefix_that_cuts_inner_digits() {
    let whole = <m![Outer, Inner]>::CONST;
    for size in 0..=2 * whole.size() {
        let prefix = whole.try_prefix(size);
        assert_eq!(prefix.is_some(), matches!(size, 1..=8 | 16 | 24 | 32), "{size}");
        let Some(prefix) = prefix else { continue };
        assert_eq!(prefix.size(), size);
        for at in 0..size {
            assert_eq!(coordinates(&prefix, at), coordinates(&whole, at), "{at} of {size}");
        }
    }
}

/// Two types that share a name and a size are one axis.
#[test]
fn types_of_one_name_and_size_are_one_axis() {
    assert_eq!(
        <m![Row]>::to_value(),
        Symbol::<other::Row>::to_value(),
        "the device's own view"
    );
    let (here, there) = (<m![Row]>::CONST, Symbol::<other::Row>::CONST);
    assert!(here.eq(there) && here.shares_axis(there) && here.contains_map(there));
    assert!(!here.disjoint(there) && !there.disjoint(<m![Row / 8]>::CONST));
    assert!(<m![Row / 8]>::CONST.disjoint(<Modulo<Symbol<other::Row>, Broadcast<8>>>::CONST));
}

/// Whether reading the cells of `from` under the names of `to` gives each name one value, keeps the
/// coordinate of every digit that both name, and keeps padding.
fn reads_alike(from: &ConstMapping, to: &ConstMapping) -> bool {
    let cells = |mapping| (0..from.size()).map(|at| coordinates(mapping, at)).collect::<Vec<_>>();
    let (sources, reads) = (cells(from), cells(to));
    // The part of `value` that lies in the digits of `axis` that a mapping has.
    let within = |mapping: &ConstMapping, axis: &str, value: usize| -> usize {
        let digits = mapping.factors().iter().filter_map(|factor| match *factor {
            Factor::Axis {
                name, stride, extent, ..
            } if name.as_str() == axis => Some((stride, extent)),
            _ => None,
        });
        digits.map(|(stride, extent)| value / stride % extent * stride).sum()
    };
    sources.iter().zip(&reads).all(|(source, read)| match (source, read) {
        (Err(source), Err(read)) => source == read,
        (Ok(source), Ok(read)) => {
            let one_value = sources.iter().zip(&reads).all(|(other, name)| {
                let same_name = name.as_ref() == Ok(read);
                !same_name || other.as_ref() == Ok(source)
            });
            one_value
                && (source.keys().chain(read.keys())).all(|axis| {
                    let coordinate = |cell: &Coordinates| cell.get(axis).copied().unwrap_or(0);
                    within(to, axis, coordinate(source)) == within(from, axis, coordinate(read))
                })
        }
        _ => false,
    })
}

/// No mapping of three factors relabels one that it reads otherwise, whether or not the sizes of
/// their digits divide one another.
#[test]
fn relabels_only_what_reads_alike() {
    axes![Twelve = 12, Two = 2];
    let binary = [
        <m![X / 2]>::CONST,
        <m![X % 2]>::CONST,
        <m![Outer / 2]>::CONST,
        <m![Outer % 2]>::CONST,
        <m![Inner / 4]>::CONST,
        <m![2]>::CONST,
        <m![1 # 2]>::CONST,
        <m![1 #{!} 2]>::CONST,
    ];
    let mixed = [
        <m![Twelve / 2]>::CONST,
        <m![Twelve / 3]>::CONST,
        <m![Twelve % 2]>::CONST,
        <m![Twelve % 3]>::CONST,
        <m![Twelve % 4]>::CONST,
        <m![Two]>::CONST,
        <m![Three]>::CONST,
        <m![2]>::CONST,
        <m![3]>::CONST,
        <m![1 # 2]>::CONST,
    ];
    let uneven = [
        <m![Three # 4]>::CONST,
        <m![Three #{!} 4]>::CONST,
        <m![Twelve / 4 # 4]>::CONST,
        <m![Twelve % 3 # 4]>::CONST,
        <m![X]>::CONST,
        <m![X = 3 # 4]>::CONST,
        <m![X = 3]>::CONST,
        <m![X = 2 # 3]>::CONST,
        <m![3 # 4]>::CONST,
        <m![1 # 2]>::CONST,
    ];
    for factors in [&binary[..], &mixed[..], &uneven[..]] {
        let pairs = || factors.iter().flat_map(|a| factors.iter().map(|b| a.concat(*b)));
        let mappings = pairs().flat_map(|a| factors.iter().map(move |b| a.concat(*b)));
        let mappings: Vec<_> = mappings.collect();
        let mut relabeled = 0;
        for from in &mappings {
            for to in mappings.iter().filter(|to| to.size() == from.size()) {
                for unit in [1, 2, 4, 6, 8] {
                    if from.relabels(*to, unit) {
                        relabeled += 1;
                        assert!(
                            reads_alike(from, to),
                            "{:?} as {:?}, {unit}",
                            from.factors(),
                            to.factors()
                        );
                    }
                }
            }
        }
        assert!(relabeled > mappings.len());
    }
}

/// A relabeling renames digits in place and names the copies of other slices, and moves nothing.
#[test]
fn relabels_digits_in_place() {
    for (from, to, unit) in [
        (<m![Flat]>::CONST, <m![X, Y]>::CONST, 32),
        (<m![Outer, Inner]>::CONST, <m![Flat]>::CONST, 32),
        (<m![Outer, Inner]>::CONST, <m![X, Inner]>::CONST, 32),
        (<m![Outer, Inner]>::CONST, <m![X, Inner / 2, Three = 2]>::CONST, 32),
        (<m![Outer, Inner # 16]>::CONST, <m![X, Y # 16]>::CONST, 64),
        (<m![4, Inner]>::CONST, <m![X, Inner]>::CONST, 8),
        (<m![4, Inner]>::CONST, <m![4, Y]>::CONST, 32),
        (<m![8, Row % 8]>::CONST, <m![Row]>::CONST, 8),
        (<m![Row]>::CONST, <m![Row / 8, Row % 8]>::CONST, 64),
        (<m![Three # 8]>::CONST, <m![Three # 8]>::CONST, 8),
        (<m![Three # 8]>::CONST, <m![Row = 3 # 8]>::CONST, 8),
        (<m![Three # 8, X]>::CONST, <m![Three # 8, Outer]>::CONST, 32),
        (<m![Outer, Three # 8]>::CONST, <m![X, Three # 8]>::CONST, 32),
        (<m![[Outer, Three] # 16]>::CONST, <m![[X, Row = 3] # 16]>::CONST, 16),
        (<m![[Outer, Three] # 16]>::CONST, <m![Row = 12 # 16]>::CONST, 16),
        (<m![[Three, Outer] # 32]>::CONST, <m![Three # 8, X]>::CONST, 32),
        (<m![4, Three # 8]>::CONST, <m![X, Three # 8]>::CONST, 8),
    ] {
        assert!(from.relabels(to, unit), "{:?} as {:?}", from.factors(), to.factors());
    }
    for (why, from, to, unit) in [
        ("moved digits", <m![Outer, Inner]>::CONST, <m![Inner, Outer]>::CONST, 32),
        (
            "moved digits of one axis",
            <m![Row]>::CONST,
            <m![Row % 8, Row / 8]>::CONST,
            64,
        ),
        ("another size", <m![Outer, Inner]>::CONST, <m![Row]>::CONST, 32),
        (
            "copies in one slice named",
            <m![4, Inner]>::CONST,
            <m![X, Inner]>::CONST,
            32,
        ),
        (
            "copies named by what they hold",
            <m![8, Row % 8]>::CONST,
            <m![Row % 8, Y]>::CONST,
            8,
        ),
        ("values as copies", <m![Outer, Inner]>::CONST, <m![4, Inner]>::CONST, 8),
        (
            "padding as values",
            <m![Outer, Inner # 16]>::CONST,
            <m![X, Row = 16]>::CONST,
            64,
        ),
        (
            "values as padding",
            <m![Outer, Inner]>::CONST,
            <m![1 # 4, Inner]>::CONST,
            32,
        ),
        (
            "another padding",
            <m![Inner #{!} 16]>::CONST,
            <m![Inner # 16]>::CONST,
            16,
        ),
        ("one name for two digits", <m![Outer, 4]>::CONST, <m![X, X]>::CONST, 4),
        (
            "another live extent",
            <m![Three # 8]>::CONST,
            <m![Row = 5 # 8]>::CONST,
            8,
        ),
        (
            "another uneven padding",
            <m![Three #{!} 8]>::CONST,
            <m![Three # 8]>::CONST,
            8,
        ),
        (
            "uneven padding as values",
            <m![Three # 8]>::CONST,
            <m![Inner]>::CONST,
            8,
        ),
        (
            "values as uneven padding",
            <m![Inner]>::CONST,
            <m![Three # 8]>::CONST,
            8,
        ),
        (
            "padding of another part",
            <m![X, Three # 8]>::CONST,
            <m![[X, Three] # 32]>::CONST,
            32,
        ),
        (
            "cells without digits",
            <m![[Outer, Three] = 8]>::CONST,
            <m![[Outer, Three] = 8]>::CONST,
            8,
        ),
    ] {
        assert!(!from.relabels(to, unit), "{why}");
    }
}

/// A tile keeps the cells of its window and the padding around them, and holes the rest.
#[test]
fn tiles_a_part_in_place() {
    use PaddingKind::{Bottom, Top, Zero};
    let (whole, row) = (<m![Outer, Row, Inner]>::CONST, <m![Row]>::CONST);
    for (tile, want) in [
        (whole.tile(row, 1, Top), <m![Outer, 1 # 64, Inner]>::CONST),
        (whole.tile(row, 16, Bottom), <m![Outer, Row = 16 #{!} 64, Inner]>::CONST),
        (whole.tile(row, 5, Zero), <m![Outer, Row = 5 #{0} 64, Inner]>::CONST),
        (whole.tile(row, 64, Top), whole),
        (
            whole.tile(<m![Row / 8]>::CONST, 3, Top),
            <m![Outer, Row / 8 = 3 # 8, Row % 8, Inner]>::CONST,
        ),
        (
            whole.tile(<m![Row % 8]>::CONST, 2, Top),
            <m![Outer, Row / 8, Row % 8 = 2 # 8, Inner]>::CONST,
        ),
        (whole.tile(<m![1]>::CONST, 1, Top), whole),
        // The padding of a narrowed axis stays, around the part or within it.
        (
            <m![X, Three # 8, Inner]>::CONST.tile(<m![Three]>::CONST, 2, Bottom),
            <m![X, Three = 2 #{!} 3 # 8, Inner]>::CONST,
        ),
        (
            <m![X, Three # 8, Inner]>::CONST.tile(<m![Three # 8]>::CONST, 1, Bottom),
            <m![X, 1 #{!} 8, Inner]>::CONST,
        ),
        (
            <m![Row = 16 # 32, X]>::CONST.tile(<m![Row = 16 # 32]>::CONST, 8, Top),
            <m![Row = 8 # 32, X]>::CONST,
        ),
    ] {
        let tile = tile.expect("a part of the mapping");
        assert!(tile.eq(want), "{tile:?} for {want:?}");
    }
    for (index, len) in [
        (row, 0),
        (row, 65),
        (<m![1]>::CONST, 2),
        (<m![Three]>::CONST, 1),
        (<m![Row % 8, Row / 8]>::CONST, 1),
        (<m![Row / 2, Inner / 2]>::CONST, 1),
        (<m![64]>::CONST, 1),
    ] {
        assert!(whole.tile(index, len, Top).is_none(), "{index:?}");
    }
}

/// A name that takes the place of digits keeps the others whole: where the sizes of two digits
/// divide neither one another nor what lies above them, every element past the first run moves. A
/// digit that steps no whole multiple of a lower one of its axis changes that one too.
#[test]
fn refuses_digits_that_do_not_divide() {
    axes![Six = 6, Twelve = 12, Two = 2];
    for (from, to, unit) in [
        (<m![Two, Six]>::CONST, <m![Three, Six = 4]>::CONST, 12),
        (<m![Three, Six = 4]>::CONST, <m![Two, Six]>::CONST, 12),
        (
            <m![Two, Twelve = 9]>::CONST,
            <m![Three, Twelve / 2 = 3, X = 2]>::CONST,
            18,
        ),
        (<m![4, Twelve % 2]>::CONST, <m![Twelve / 3, Twelve % 2]>::CONST, 2),
        (<m![3, Twelve % 3]>::CONST, <m![Twelve / 4, Twelve % 3]>::CONST, 3),
    ] {
        assert_eq!(from.size(), to.size());
        assert!(!from.relabels(to, unit), "{from:?} as {to:?}");
    }
    assert!(<m![Two, Six]>::CONST.relabels(<m![X = 2, Six / 2, Six % 2]>::CONST, 12));

    // Two copies side by side in `to` straddle three in `from`, and read two values.
    assert!(!<m![Twelve, 3]>::CONST.relabels(<m![Twelve / 2, Three, 2]>::CONST, 1));
}

/// Digits that overlap reach cells past the axis and give others one coordinate, so no other name
/// reads them alike.
#[test]
fn refuses_repeated_digits() {
    axes![Wide = 16];
    let wide = <m![Wide]>::CONST;
    for repeated in [
        <m![X, X]>::CONST,
        <m![Y / 2, Y % 4]>::CONST,
        <m![X, { Symbol<other::X> } % 4]>::CONST,
    ] {
        assert_eq!(repeated.size(), wide.size());
        assert!(
            !repeated.relabels(wide, 16) && !wide.relabels(repeated, 16),
            "{repeated:?}"
        );
        assert!(!repeated.relabels(repeated, 16), "{repeated:?}");
    }
}

/// The device reads a coordinate by its axis's name alone, so two axes of one name collide whatever
/// their sizes.
#[test]
fn refuses_one_name_of_two_sizes() {
    type Narrow = m![X];
    type Wide = Symbol<other::X>;
    let collided = <m![{ Wide }, { Narrow }]>::CONST;
    assert!(!<m![{ Wide }, Outer]>::CONST.relabels(collided, 32));
    assert!(!<m![{ Wide }, 4]>::CONST.relabels(collided, 1));
    assert!(!Narrow::CONST.disjoint(Wide::CONST) && !Wide::CONST.disjoint(Narrow::CONST));
    assert!(Narrow::CONST.shares_axis(Wide::CONST) && !Narrow::CONST.eq(Wide::CONST));
    // The two cells that collide on the device.
    let cell = |at| {
        <m![{ Wide }, { Narrow }]>::map(at)
            .finalize(PaddingKind::Bottom)
            .into_result()
    };
    assert_eq!(cell(1).unwrap(), cell(4).unwrap());
}

/// Cells that are no product of digits prove nothing: they equal, contain and are disjoint from
/// nothing, may hold any axis, and do not split.
#[test]
fn proves_nothing_of_opaque_cells() {
    axes![Five = 5];
    let opaque = <m![[Outer, Three] = 8]>::CONST;
    for other in [
        opaque,
        <m![[X, Five] = 8]>::CONST,
        <m![1 # 8]>::CONST,
        <m![8]>::CONST,
        <m![Three]>::CONST,
    ] {
        assert!(!opaque.eq(other) && !other.eq(opaque), "{other:?}");
        assert!(!opaque.disjoint(other) && !other.disjoint(opaque), "{other:?}");
        assert!(!opaque.contains_map(other), "{other:?}");
        assert!(!opaque.relabels(other, 1) && !other.relabels(opaque, 1), "{other:?}");
    }
    assert!(!<m![8]>::CONST.contains_map(opaque) && !<m![1 # 8]>::CONST.contains_map(opaque));
    assert!(opaque.holds(Factor::axis::<Three>()) && <m![Three]>::CONST.shares_axis(opaque));

    let rows = <m![[Outer, Three] = 8, X]>::CONST;
    assert!(rows.try_split_tail(8).is_none() && rows.try_prefix(8).is_none());
    let (outer, inner) = rows.try_split_tail(4).unwrap();
    assert!(outer.size() == 8 && inner.eq(<m![X]>::CONST));
    assert_eq!(rows.try_prefix(32).map(ConstMapping::size), Some(32));
}

/// Equal mappings stay equal under one more factor.
#[test]
fn equality_survives_concatenation() {
    let paddings = [<m![1 # 2]>::CONST, <m![1 #{0} 2]>::CONST, <m![1 #{!} 2]>::CONST];
    for (i, a) in paddings.into_iter().enumerate() {
        for (j, b) in paddings.into_iter().enumerate() {
            assert_eq!(a.eq(b), i == j);
            assert_eq!(a.concat(a).eq(a.concat(b)), a.eq(b));
        }
    }
}

/// A factor that names no axis is contained only in one of its own kind.
#[test]
fn contains_a_factor_of_its_own_kind() {
    let kinds = [
        <m![8]>::CONST,
        <m![1 # 8]>::CONST,
        <m![1 #{0} 8]>::CONST,
        <m![1 #{!} 8]>::CONST,
    ];
    for (i, whole) in kinds.into_iter().enumerate() {
        for (j, part) in kinds.into_iter().enumerate() {
            assert_eq!(whole.contains_map(part), i == j, "{part:?} in {whole:?}");
        }
    }
    assert!(<m![8]>::CONST.contains_map(<m![4]>::CONST) && !<m![4]>::CONST.contains_map(<m![8]>::CONST));
}

/// Uneven padding is contained in padding that pads each part at least as far.
#[test]
fn contains_padding_of_a_smaller_ratio() {
    let uneven = <m![Three # 8]>::CONST;
    assert!(uneven.contains_map(uneven) && uneven.contains_map(<m![Three # 6]>::CONST));
    assert!(!uneven.contains_map(<m![Three # 9]>::CONST) && !uneven.contains_map(<m![Three #{!} 8]>::CONST));
}

/// Uneven padding has an end, and no extent that could be multiplied into one.
#[test]
fn uneven_padding_has_no_extent() {
    let padding = |mapping: ConstMapping| mapping.factors()[0];
    assert_eq!(padding(<m![Three # 6]>::CONST).extent(), 2);
    let uneven = padding(<m![Three # 8]>::CONST);
    assert_eq!((uneven.end(3), uneven.end(12)), (8, 32));
    assert!(std::panic::catch_unwind(|| uneven.extent()).is_err());
}

/// A part that no axis shares leaves with its padding, and not where it would cut that padding.
#[test]
fn parts_disjoint_axes_around_uneven_padding() {
    let rows = <m![Three # 8, X]>::CONST;
    let (outer, inner) = rows.split_leading_disjoint(<m![X]>::CONST);
    assert!(outer.eq(<m![Three # 8]>::CONST) && inner.eq(<m![X]>::CONST));
    let (outer, inner) = rows.split_leading_disjoint(<m![Three]>::CONST);
    assert!(outer.is_empty() && inner.eq(rows));
    let (outer, inner) = rows.split_trailing_disjoint(<m![Three]>::CONST);
    assert!(outer.eq(<m![Three # 8]>::CONST) && inner.eq(<m![X]>::CONST));
    let (outer, inner) = <m![[X, Three] # 32]>::CONST.split_trailing_disjoint(<m![X]>::CONST);
    assert!(inner.is_empty() && outer.eq(<m![[X, Three] # 32]>::CONST));
}

/// A digit is contained only in those whose steps reach each of its own.
#[test]
fn contains_a_digit_of_whole_steps() {
    axes![Twelve = 12];
    let thirds = <m![Twelve / 3]>::CONST;
    assert!(!thirds.contains_map(<m![Twelve / 4]>::CONST));
    assert!(thirds.contains_map(<m![Twelve / 6]>::CONST));
    assert!(<m![Twelve]>::CONST.contains_map(<m![Twelve / 4]>::CONST));
    assert!(!thirds.contains(Factor::Axis {
        name: Twelve::NAME,
        size: 12,
        stride: 3,
        extent: 0,
    }));
}

/// A mapping without elements has a value, and is no relabeling of another.
#[test]
fn takes_mappings_without_elements() {
    type Empty = Broadcast<0>;
    assert_eq!(<Padding<Symbol<X>, Empty>>::CONST.size(), 0);
    assert_eq!(<Padding<Empty, Empty>>::CONST.size(), 0);
    assert_eq!(<Padding<Empty, Broadcast<8>>>::CONST.size(), 8);
    let empty = <m![X, { Empty }]>::CONST;
    assert!(!empty.relabels(empty, 1) && !empty.relabels(<m![{ Empty }, Y]>::CONST, 1));
    assert!(!<Modulo<Empty, Broadcast<2>>>::CONST.relabels(<m![2]>::CONST, 2));
}

/// Every operator over cells that are no product of digits is itself opaque.
#[test]
fn an_operator_that_cuts_digits_is_opaque() {
    for (cut, size) in [
        (<m![[Three, Outer] / 6]>::CONST, 2),
        (<m![[Three, Outer] % 6]>::CONST, 6),
        (<m![[Outer, Three] = 4]>::CONST, 4),
    ] {
        assert_eq!(cut.size(), size);
        assert!(!cut.eq(cut), "{cut:?}");
    }
}

/// Copies take names slice by slice, however many copies lie beside them inside a slice.
#[test]
fn names_the_copies_of_slices_beside_others() {
    axes![Lane = 64, Two = 2, D = 2];
    let from = <m![64, 2, X]>::CONST;
    assert!(from.relabels(<m![Lane, 2, X]>::CONST, 8));
    assert!(from.relabels(<m![64, 2, X]>::CONST, 8));
    for named in [<m![64, Outer = 2, X]>::CONST, <m![Lane, Outer = 2, X]>::CONST] {
        assert!(!from.relabels(named, 8), "copies inside a slice named as {named:?}");
    }
    assert!(!from.relabels(<m![Lane, 2, X]>::CONST, usize::MAX));

    // Two copies of six elements part the second slice of four.
    assert!(!<m![6, D]>::CONST.relabels(<m![Two, 3, D]>::CONST, 4));
}
