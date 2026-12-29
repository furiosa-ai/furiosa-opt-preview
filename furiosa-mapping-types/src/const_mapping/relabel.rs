//! Which mappings read one tensor alike.

use super::{ConstMapping, Factor};

impl ConstMapping {
    /// Whether every element keeps its place and its value when a tensor of this mapping is read as
    /// one of `to`.
    ///
    /// - A digit takes the name of an axis that this mapping does not hold. One of an axis that it
    ///   does hold stays in place: `m![A, B]` is no relabeling of `m![B, A]`.
    /// - Copies stay copies, or take names where they lie whole multiples of `unit` elements apart, as
    ///   the slices of a tensor lie one slice's elements apart.
    /// - Padding stays the same padding.
    /// - A mapping that names a digit twice, has an [`Opaque`](Factor::Opaque) factor or has no
    ///   elements relabels nothing, and nothing relabels it.
    pub const fn relabels(self, to: Self, unit: usize) -> bool {
        if self.size() == 0 || self.size() != to.size() || !self.has_distinct_digits() || !to.has_distinct_digits() {
            return false;
        }
        let mut at = 1;
        let mut i = to.len;
        while i > 0 {
            i -= 1;
            if !self.backs(to, i, at, unit) {
                return false;
            }
            at *= to.factors[i].extent();
        }
        true
    }

    /// Whether factor `index` of `to`, which steps `at` elements, reads what lies there.
    const fn backs(self, to: Self, index: usize, at: usize, unit: usize) -> bool {
        let factor = to.factors[index];
        let end = at * factor.extent();
        let held = self.holds(factor);
        let mut start = 1;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let source = self.factors[i];
            let stop = start * source.extent();
            if start < end && at < stop {
                let low = if start > at { start } else { at };
                let high = if stop < end { stop } else { end };
                // Both have a digit of the elements `low..high` where each bound divides the next.
                let aligned = low.is_multiple_of(start)
                    && low.is_multiple_of(at)
                    && high.is_multiple_of(low)
                    && stop.is_multiple_of(high)
                    && end.is_multiple_of(high);
                match (source, factor) {
                    (Factor::Copies { .. }, Factor::Copies { .. }) if aligned => {}
                    (Factor::Padding { kind: a, .. }, Factor::Padding { kind: b, .. }) => {
                        if start != at || stop != end || a as u8 != b as u8 {
                            return false;
                        }
                    }
                    (Factor::Axis { .. }, Factor::Axis { .. }) if !held => {}
                    (Factor::Axis { .. }, Factor::Axis { .. }) => {
                        if !aligned
                            || !source
                                .slice(low / start, high / start)
                                .eq(factor.slice(low / at, high / at))
                        {
                            return false;
                        }
                    }
                    // Neighbouring copies are one factor, so only `low` tells those of two units apart.
                    (Factor::Copies { .. }, Factor::Axis { .. })
                        if unit > 0 && low >= unit && low.is_multiple_of(unit) =>
                    {
                        if held && !(aligned && self.disjoint_factor(factor.slice(low / at, high / at))) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            start = stop;
        }
        true
    }
}
