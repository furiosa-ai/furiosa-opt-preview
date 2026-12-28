//! Shared layout validation for filter compaction.

use furiosa_mapping::{CellExt, Ident, Mapping, MappingExt, PaddingKind};
use thiserror::Error;

use crate::{BitReq, TagGuard};

/// Logical axes and capacity shared by host execution and compiler lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterCompactionLayout {
    filter_axes: Vec<Ident>,
    compacted_axis: Ident,
    max_size: usize,
    input_has_padding: bool,
}

impl FilterCompactionLayout {
    /// Validates the input/output stream relationship and derives its logical compaction layout.
    pub fn new(
        input_time: &Mapping,
        input_packet: &Mapping,
        output_time: &Mapping,
        output_packet: &Mapping,
    ) -> Result<Self, FilterCompactionLayoutError> {
        let input_axes = logical_stream_axes(input_time, input_packet)?;
        let output_axes = logical_stream_axes(output_time, output_packet)?;
        let retained = input_axes
            .iter()
            .zip(&output_axes)
            .take_while(|(input, output)| input == output)
            .count();

        if retained == input_axes.len() {
            return Err(FilterCompactionLayoutError::NoRemovedAxis);
        }
        if retained > 0 {
            return Err(FilterCompactionLayoutError::RetainedAxis);
        }
        let [(compacted_axis, max_size)] = output_axes[..] else {
            return Err(FilterCompactionLayoutError::InvalidOutputAxes);
        };
        if input_axes.iter().any(|(axis, _)| *axis == compacted_axis) {
            return Err(FilterCompactionLayoutError::ReusedCompactedAxis);
        }

        let valid = |time: &Mapping, packet: &Mapping| {
            (time.clone().pair(packet.clone()).indexes().into_iter())
                .map(|cell| cell.finalize(PaddingKind::Top).into_result().is_ok())
                .collect::<Vec<_>>()
        };
        if valid(output_time, output_packet)
            .into_iter()
            .skip_while(|valid| *valid)
            .any(|valid| valid)
        {
            return Err(FilterCompactionLayoutError::InteriorPadding);
        }
        let input_has_padding = valid(input_time, input_packet).contains(&false);

        Ok(Self {
            filter_axes: input_axes.iter().map(|(axis, _)| *axis).collect(),
            compacted_axis,
            max_size,
            input_has_padding,
        })
    }

    /// The input stream's axes, folded into the compacted axis.
    pub fn filter_axes(&self) -> &[Ident] {
        &self.filter_axes
    }

    /// Axis representing the bounded compacted output.
    pub fn compacted_axis(&self) -> Ident {
        self.compacted_axis
    }

    /// The list's logical capacity, the compacted axis's size.
    pub fn max_size(&self) -> usize {
        self.max_size
    }

    /// Whether the input stream contains logical padding cells.
    pub fn input_has_padding(&self) -> bool {
        self.input_has_padding
    }

    /// The guard the filter applies: over a padded input, `guard` and the validity the valid count
    /// generator writes to tag bit 3, so `guard` may not constrain that bit itself.
    pub fn guard(&self, guard: TagGuard) -> Result<TagGuard, FilterCompactionLayoutError> {
        if !self.input_has_padding {
            return Ok(guard);
        }
        match guard.pattern() {
            None => Ok(TagGuard::matches([
                BitReq::Ignore,
                BitReq::Ignore,
                BitReq::Ignore,
                BitReq::One,
            ])),
            Some((&[bit0, bit1, bit2, BitReq::Ignore], false)) => {
                Ok(TagGuard::matches([bit0, bit1, bit2, BitReq::One]))
            }
            Some(_) => Err(FilterCompactionLayoutError::ValidityBit),
        }
    }
}

/// A malformed filter-compaction input/output stream relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum FilterCompactionLayoutError {
    /// One logical axis was split into nonconsecutive stream positions.
    #[error("one logical filter axis must occupy consecutive stream mappings")]
    NonconsecutiveAxis,
    /// Repeated factors of one logical axis disagree about its declared size.
    #[error("one logical filter axis has inconsistent declared sizes")]
    InconsistentAxisSize,
    /// The output did not remove an input axis.
    #[error("vector_filter must remove an input axis")]
    NoRemovedAxis,
    /// The output is not one compacted axis.
    #[error("vector_filter output must be one compacted axis")]
    InvalidOutputAxes,
    /// The output reused an input label for the compacted axis.
    #[error("the compacted output axis must be distinct from every input axis")]
    ReusedCompactedAxis,
    /// The output kept an outer stream axis: the device compacts each slice's whole stream into one
    /// list, so a list per outer coordinate takes one filter pass per coordinate.
    #[error("vector_filter compacts each slice's whole stream into one list; keep no outer stream axis")]
    RetainedAxis,
    /// The list has padding before its last element: the device fills a list's flits densely.
    #[error("the vector_filter list may be padded only after its last element")]
    InteriorPadding,
    /// A padded input's guard constrains tag bit 3, which carries each element's validity, or is
    /// negated, so validity cannot be added to it.
    #[error(
        "vector_filter over a padded input adds validity to its guard on tag bit 3: the guard must be \
         a pattern that leaves bit 3 unconstrained"
    )]
    ValidityBit,
}

fn logical_stream_axes(time: &Mapping, packet: &Mapping) -> Result<Vec<(Ident, usize)>, FilterCompactionLayoutError> {
    let mut axes = Vec::new();
    for (symbol, size) in stream_terms(time).into_iter().chain(stream_terms(packet)) {
        if let Some((last, last_size)) = axes.last()
            && *last == symbol
        {
            if *last_size != size {
                return Err(FilterCompactionLayoutError::InconsistentAxisSize);
            }
            continue;
        }
        if axes.iter().any(|(axis, _)| *axis == symbol) {
            return Err(FilterCompactionLayoutError::NonconsecutiveAxis);
        }
        axes.push((symbol, size));
    }
    Ok(axes)
}

/// The axes of `mapping`'s terms in stream order, outermost first.
fn stream_terms(mapping: &Mapping) -> Vec<(Ident, usize)> {
    match mapping {
        Mapping::Symbol { symbol, size } => vec![(*symbol, *size)],
        Mapping::Stride { inner, .. }
        | Mapping::Modulo { inner, .. }
        | Mapping::Resize { inner, .. }
        | Mapping::Padding { inner, .. } => stream_terms(inner),
        Mapping::Pair { left, right } => stream_terms(left).into_iter().chain(stream_terms(right)).collect(),
        Mapping::Broadcast { .. } => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(name: &'static str, size: usize) -> Mapping {
        Mapping::Symbol {
            symbol: Ident::new(name),
            size,
        }
    }

    #[test]
    fn rejects_a_retained_outer_axis() {
        let layout = FilterCompactionLayout::new(
            &axis("Outer", 2),
            &axis("Candidate", 8),
            &axis("Outer", 2),
            &axis("Packed", 4).padding(8, PaddingKind::Top),
        );

        assert_eq!(layout, Err(FilterCompactionLayoutError::RetainedAxis));
    }

    #[test]
    fn derives_the_filter_axes_and_logical_capacity() {
        let layout = FilterCompactionLayout::new(
            &Mapping::identity(),
            &axis("Candidate", 8),
            &Mapping::identity(),
            &axis("Packed", 4).padding(8, PaddingKind::Top),
        )
        .unwrap();

        assert_eq!(layout.filter_axes(), &[Ident::new("Candidate")]);
        assert_eq!(layout.compacted_axis(), Ident::new("Packed"));
        assert_eq!(layout.max_size(), 4);
        assert!(!layout.input_has_padding());
    }

    #[test]
    fn reads_axes_in_stream_order() {
        let late = Mapping::Symbol {
            symbol: Ident::new("B"),
            size: 16,
        };
        let layout = FilterCompactionLayout::new(
            &axis("Z", 2).pair(late.clone().stride(8)),
            &late.modulo(8).pair(axis("A", 4)),
            &Mapping::identity(),
            &axis("Packed", 8),
        )
        .unwrap();

        assert_eq!(
            layout.filter_axes(),
            &[Ident::new("Z"), Ident::new("B"), Ident::new("A")]
        );
    }

    #[test]
    fn rejects_padding_inside_the_list() {
        let packed = Mapping::Symbol {
            symbol: Ident::new("Packed"),
            size: 8,
        };
        let layout = FilterCompactionLayout::new(
            &Mapping::identity(),
            &axis("Candidate", 8),
            &packed.clone().stride(4),
            &packed.modulo(4).padding(8, PaddingKind::Top),
        );

        assert_eq!(layout, Err(FilterCompactionLayoutError::InteriorPadding));
    }

    #[test]
    fn detects_input_padding_without_counting_output_alignment() {
        let layout = FilterCompactionLayout::new(
            &Mapping::identity(),
            &axis("Candidate", 6).padding(8, PaddingKind::Top),
            &Mapping::identity(),
            &axis("Packed", 4).padding(8, PaddingKind::Top),
        )
        .unwrap();

        assert!(layout.input_has_padding());
        assert_eq!(layout.max_size(), 4);
    }

    #[test]
    fn a_padded_input_adds_validity_to_the_guard() {
        let layout = FilterCompactionLayout::new(
            &Mapping::identity(),
            &axis("Candidate", 6).padding(8, PaddingKind::Top),
            &Mapping::identity(),
            &axis("Packed", 4).padding(8, PaddingKind::Top),
        )
        .unwrap();
        let bit0 = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

        assert!(layout.input_has_padding());
        assert_eq!(
            layout.guard(bit0),
            Ok(TagGuard::matches([
                BitReq::One,
                BitReq::Ignore,
                BitReq::Ignore,
                BitReq::One
            ]))
        );
        assert_eq!(
            layout.guard(TagGuard::all()),
            Ok(TagGuard::matches([
                BitReq::Ignore,
                BitReq::Ignore,
                BitReq::Ignore,
                BitReq::One
            ]))
        );
        assert_eq!(
            layout.guard(TagGuard::matches([
                BitReq::One,
                BitReq::Ignore,
                BitReq::Ignore,
                BitReq::Zero
            ])),
            Err(FilterCompactionLayoutError::ValidityBit)
        );
        assert_eq!(
            layout.guard(TagGuard::not_matches([
                BitReq::One,
                BitReq::One,
                BitReq::Ignore,
                BitReq::Ignore
            ])),
            Err(FilterCompactionLayoutError::ValidityBit)
        );
    }
}
