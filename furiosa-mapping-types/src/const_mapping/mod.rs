//! Mappings as compile-time values.
//!
//! [`M::CONST`](crate::M::CONST) is the [`ConstMapping`] of a mapping type: its [`Factor`]s,
//! outermost first. A `const` block asks it what [`Mapping`](crate::Mapping) answers at run time:
//! which axes a mapping holds, and whether it splits at a size.

pub use factor::Factor;

use crate::PaddingKind;

mod factor;
mod relabel;

const CAPACITY: usize = 32;

/// The factors of a mapping, outermost first, with neighbours that make one factor joined: two
/// spellings of one mapping, such as `m![A]` and `m![A / 8, A % 8]`, have the same factors.
#[derive(Clone, Copy, Debug)]
pub struct ConstMapping {
    factors: [Factor; CAPACITY],
    len: usize,
}

impl ConstMapping {
    /// The mapping of one element.
    pub const fn unit() -> Self {
        Self {
            factors: [Factor::Copies { extent: 1 }; CAPACITY],
            len: 0,
        }
    }

    /// The mapping of one factor.
    pub const fn of(factor: Factor) -> Self {
        Self::unit().push(factor)
    }

    /// The factors, outermost first. Each adds elements to those inside it.
    pub const fn factors(&self) -> &[Factor] {
        self.factors.split_at(self.len).0
    }

    /// Whether the mapping has one element.
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Elements of the mapping.
    pub const fn size(self) -> usize {
        let mut size = 1;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            size = self.factors[i].end(size);
        }
        size
    }

    /// Whether both place the same digits, copies and padding.
    pub const fn eq(self, other: Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let mut i = 0;
        while i < self.len {
            if !self.factors[i].eq(other.factors[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// The mapping `m![self, inner]`.
    pub const fn concat(mut self, inner: Self) -> Self {
        let mut i = 0;
        while i < inner.len {
            self = self.push(inner.factors[i]);
            i += 1;
        }
        self
    }

    /// The mapping, then padding up to `size` elements.
    pub(crate) const fn pad(self, size: usize, kind: PaddingKind) -> Self {
        Self::of(Factor::padding(kind, self.size(), size)).concat(self)
    }

    /// The first `size` elements, or `None` where they are no product of digits: they end partway
    /// through the inner digits, or past the mapping.
    pub const fn try_prefix(self, size: usize) -> Option<Self> {
        if size == 0 || self.size() == 0 {
            return None;
        }
        let mut prefix = Self::unit();
        let mut at = 1;
        let mut i = self.len;
        while i > 0 && at < size {
            i -= 1;
            let factor = self.factors[i];
            let end = factor.end(at);
            let stop = if size < end { size } else { end };
            if stop < end && (factor.is_opaque() || (!factor.is_padding() && !stop.is_multiple_of(at))) {
                return None;
            }
            prefix = Self::of(factor.slice(at, at, stop)).concat(prefix);
            at = stop;
        }
        if at < size { None } else { Some(prefix) }
    }

    /// The mapping in an outer part and an inner one of `size` elements, or `None` where no digit
    /// splits there.
    pub const fn try_split_tail(self, size: usize) -> Option<(Self, Self)> {
        let (Some(inner), Some(outer)) = (self.try_prefix(size), self.try_outside(size)) else {
            return None;
        };
        // Padding that ends partway through `size` elements leaves the outer part no whole size.
        if outer.size() * size == self.size() {
            Some((outer, inner))
        } else {
            None
        }
    }

    /// The mapping with its part `index` cut to the first `len` elements, then padding of `hole` up
    /// to the whole part; `None` where `index` is no such part, or has fewer elements.
    pub const fn tile(self, index: Self, len: usize, hole: PaddingKind) -> Option<Self> {
        let size = index.size();
        if size == 1 {
            return if len == 1 { Some(self) } else { None };
        }
        let Some(window) = index.try_prefix(len) else {
            return None;
        };
        let digit = index.factors[index.len - 1];
        let mut start = 1;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let factor = self.factors[i];
            if let (Factor::Axis { stride: step, .. }, Factor::Axis { stride, .. }) = (factor, digit)
                && factor.same_axis(digit)
                && stride.is_multiple_of(step)
            {
                let at = start * (stride / step);
                if let (Some(inner), Some(part), Some(outer)) = (
                    self.try_prefix(at),
                    self.try_prefix(at * size),
                    self.try_outside(at * size),
                ) && part.eq(index.concat(inner))
                {
                    return Some(outer.concat(window.pad(size, hole)).concat(inner));
                }
            }
            start = factor.end(start);
        }
        None
    }

    /// The factors outside the first `size` elements, where no digit is cut unevenly.
    const fn try_outside(self, size: usize) -> Option<Self> {
        let mut outer = Self::unit();
        let mut at = 1;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let factor = self.factors[i];
            let end = factor.end(at);
            if at >= size {
                outer = Self::of(factor).concat(outer);
            } else if end > size {
                if !end.is_multiple_of(size) {
                    return None;
                }
                outer = Self::of(factor.slice(at, size, end)).concat(outer);
            }
            at = end;
        }
        Some(outer)
    }

    /// The outermost digit of an axis.
    pub const fn first_named(self) -> Option<Factor> {
        let mut i = 0;
        while i < self.len {
            if self.factors[i].is_axis() {
                return Some(self.factors[i]);
            }
            i += 1;
        }
        None
    }

    /// Whether a digit of an axis of `factor`'s name is here, or may be.
    pub const fn holds(self, factor: Factor) -> bool {
        let mut i = 0;
        while i < self.len {
            if self.factors[i].same_name(factor) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// The product of the digits of `factor`'s axis, which is 1 where there is none.
    pub const fn extent_of(self, factor: Factor) -> usize {
        let mut extent = 1;
        let mut i = 0;
        while i < self.len {
            if self.factors[i].same_axis(factor) {
                extent *= self.factors[i].extent();
            }
            i += 1;
        }
        extent
    }

    /// Whether some axis has a digit in both, or may.
    pub const fn shares_axis(self, other: Self) -> bool {
        let mut i = 0;
        while i < self.len {
            if other.holds(self.factors[i]) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether no digit of an axis overlaps one of the same axis in `other`, and no axis there has
    /// its name and another size.
    pub const fn disjoint(self, other: Self) -> bool {
        let mut i = 0;
        while i < self.len {
            if !other.disjoint_factor(self.factors[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Whether the digits here make up `factor`; for copies or padding, whether one factor of that
    /// kind here is as large.
    pub const fn contains(self, factor: Factor) -> bool {
        let Factor::Axis { stride, extent, .. } = factor else {
            let mut i = 0;
            while i < self.len {
                let as_large = match (self.factors[i], factor) {
                    (Factor::Copies { extent: n }, Factor::Copies { extent }) => n >= extent,
                    (
                        Factor::Padding {
                            kind: a,
                            live: cells,
                            extent: n,
                        },
                        Factor::Padding { kind: b, live, extent },
                    ) => a as u8 == b as u8 && n * live >= extent * cells,
                    _ => false,
                };
                if as_large {
                    return true;
                }
                i += 1;
            }
            return false;
        };
        if stride == 0 || extent == 0 {
            return false;
        }
        let mut covered = stride;
        while covered < stride * extent {
            let mut next = covered;
            let mut i = 0;
            while i < self.len {
                if let Factor::Axis { stride, extent, .. } = self.factors[i]
                    && self.factors[i].same_axis(factor)
                    && stride <= covered
                    && covered.is_multiple_of(stride)
                    && stride * extent > next
                {
                    next = stride * extent;
                }
                i += 1;
            }
            if next == covered {
                return false;
            }
            covered = next;
        }
        true
    }

    /// Whether this mapping [`contains`](Self::contains) every factor of `part`.
    pub const fn contains_map(self, part: Self) -> bool {
        let mut i = 0;
        while i < part.len {
            if !self.contains(part.factors[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// The outermost factors that are [`disjoint`](Self::disjoint) from `other`, and the rest.
    /// Padding stays with the digits that its parts are made of.
    pub const fn split_leading_disjoint(self, other: Self) -> (Self, Self) {
        let mut parts = (Self::unit(), self);
        let mut at = 0;
        while at < self.len && other.disjoint_factor(self.factors[at]) {
            at += 1;
            let (outer, inner) = self.split_at(at);
            if outer.size() * inner.size() == self.size() {
                parts = (outer, inner);
            }
        }
        parts
    }

    /// The factors outside the innermost ones that are [`disjoint`](Self::disjoint) from `other`,
    /// and those. Padding stays with the digits that its parts are made of.
    pub const fn split_trailing_disjoint(self, other: Self) -> (Self, Self) {
        let mut parts = (self, Self::unit());
        let mut at = self.len;
        while at > 0 && other.disjoint_factor(self.factors[at - 1]) {
            at -= 1;
            let (outer, inner) = self.split_at(at);
            if outer.size() * inner.size() == self.size() {
                parts = (outer, inner);
            }
        }
        parts
    }

    const fn disjoint_factor(self, factor: Factor) -> bool {
        let mut i = 0;
        while i < self.len {
            if !self.factors[i].disjoint(factor) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Whether the mapping names no digit twice, and gives no name to axes of two sizes.
    const fn has_distinct_digits(self) -> bool {
        let mut i = 0;
        while i < self.len {
            if !self.split_at(i).0.disjoint_factor(self.factors[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// The outermost `at` factors, and the rest.
    const fn split_at(self, at: usize) -> (Self, Self) {
        let (mut outer, mut inner) = (Self::unit(), Self::unit());
        let mut i = 0;
        while i < self.len {
            if i < at {
                outer = outer.push(self.factors[i]);
            } else {
                inner = inner.push(self.factors[i]);
            }
            i += 1;
        }
        (outer, inner)
    }

    /// The mapping `m![self, factor]`.
    const fn push(mut self, factor: Factor) -> Self {
        if factor.is_unit() {
            return self;
        }
        if self.len > 0
            && let Some(joined) = self.factors[self.len - 1].join(factor)
        {
            self.factors[self.len - 1] = joined;
            return self;
        }
        assert!(
            self.len < CAPACITY,
            "a mapping has more factors than ConstMapping holds"
        );
        self.factors[self.len] = factor;
        self.len += 1;
        self
    }
}
