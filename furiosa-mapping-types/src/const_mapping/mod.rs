//! Mappings as compile-time values.
//!
//! [`M::CONST`](crate::M::CONST) is the [`ConstMapping`] of a mapping type: its [`Factor`]s,
//! outermost first. A `const` block asks it what [`Mapping`](crate::Mapping) answers at run time:
//! which axes a mapping holds, and whether it splits at a size.

pub use factor::Factor;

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

    /// The factors, outermost first. None has the extent 1.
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
        let mut i = 0;
        while i < self.len {
            size *= self.factors[i].extent();
            i += 1;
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

    /// The first `size` elements, or `None` where they are no product of digits: they end partway
    /// through the inner digits, or past the mapping.
    pub const fn try_prefix(self, size: usize) -> Option<Self> {
        if size == 0 {
            return None;
        }
        let mut prefix = Self::unit();
        let mut rest = size;
        let mut i = self.len;
        while i > 0 && rest > 1 {
            i -= 1;
            let factor = self.factors[i];
            let extent = if rest < factor.extent() { rest } else { factor.extent() };
            if !rest.is_multiple_of(extent) || (factor.is_opaque() && extent < factor.extent()) {
                return None;
            }
            prefix = Self::of(factor.slice(1, extent)).concat(prefix);
            rest /= extent;
        }
        if rest > 1 { None } else { Some(prefix) }
    }

    /// The mapping in an outer part and an inner one of `size` elements, or `None` where no digit
    /// splits there.
    pub const fn try_split_tail(self, size: usize) -> Option<(Self, Self)> {
        if size == 0 || self.size() == 0 || !self.size().is_multiple_of(size) {
            return None;
        }
        let (mut outer, mut inner) = (Self::unit(), Self::unit());
        let mut rest = size;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let factor = self.factors[i];
            let extent = factor.extent();
            if rest.is_multiple_of(extent) {
                inner = Self::of(factor).concat(inner);
                rest /= extent;
            } else if extent.is_multiple_of(rest) && (rest == 1 || !factor.is_opaque()) {
                inner = Self::of(factor.slice(1, rest)).concat(inner);
                outer = Self::of(factor.slice(rest, extent)).concat(outer);
                rest = 1;
            } else {
                return None;
            }
        }
        Some((outer, inner))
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
                let same_kind = match (self.factors[i], factor) {
                    (Factor::Copies { .. }, Factor::Copies { .. }) => true,
                    (Factor::Padding { kind: a, .. }, Factor::Padding { kind: b, .. }) => a as u8 == b as u8,
                    _ => false,
                };
                if same_kind && self.factors[i].extent() >= factor.extent() {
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
    pub const fn split_leading_disjoint(self, other: Self) -> (Self, Self) {
        let mut at = 0;
        while at < self.len && other.disjoint_factor(self.factors[at]) {
            at += 1;
        }
        self.split_at(at)
    }

    /// The factors outside the innermost ones that are [`disjoint`](Self::disjoint) from `other`,
    /// and those.
    pub const fn split_trailing_disjoint(self, other: Self) -> (Self, Self) {
        let mut at = self.len;
        while at > 0 && other.disjoint_factor(self.factors[at - 1]) {
            at -= 1;
        }
        self.split_at(at)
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
        if factor.extent() == 1 {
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
