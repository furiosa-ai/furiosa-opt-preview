//! The factors that a mapping is a product of.

use crate::{AxisName, Ident, PaddingKind};

/// One factor of a mapping: its elements repeat what is inside it `extent` times.
///
/// An axis is its name and size: two types that share both are one axis. Two that share the name
/// alone collide, as the device reads a coordinate by its name.
#[derive(Clone, Copy, Debug)]
pub enum Factor {
    /// The digit `axis / stride % extent`.
    Axis {
        /// The axis's name.
        name: Ident,
        /// The size of the whole axis.
        size: usize,
        /// How far one step moves along the axis.
        stride: usize,
        /// Steps of the digit.
        extent: usize,
    },
    /// Equal copies.
    Copies {
        /// Number of copies.
        extent: usize,
    },
    /// What is inside, once, then padding.
    Padding {
        /// What the padding holds.
        kind: PaddingKind,
        /// Extent of what is inside with its padding.
        extent: usize,
    },
    /// Cells that are no product of digits, such as `m![A # 8]` where `A` is 3. Nothing is proved
    /// about them: they equal and contain nothing, and may hold any axis.
    Opaque {
        /// Number of cells.
        extent: usize,
    },
}

impl Factor {
    /// The whole axis `A`.
    pub const fn axis<A: AxisName>() -> Self {
        Self::Axis {
            name: A::NAME,
            size: A::SIZE,
            stride: 1,
            extent: A::SIZE,
        }
    }

    /// Positions of the factor.
    pub const fn extent(self) -> usize {
        match self {
            Self::Axis { extent, .. }
            | Self::Copies { extent }
            | Self::Padding { extent, .. }
            | Self::Opaque { extent } => extent,
        }
    }

    /// Whether both are digits of one axis, of one name and size.
    pub const fn same_axis(self, other: Self) -> bool {
        match (self, other) {
            (
                Self::Axis {
                    name: a, size: whole, ..
                },
                Self::Axis { name: b, size, .. },
            ) => whole == size && same_ident(a, b),
            _ => false,
        }
    }

    /// Whether the device may read both under one name.
    pub(super) const fn same_name(self, other: Self) -> bool {
        match (self, other) {
            (Self::Axis { name: a, .. }, Self::Axis { name: b, .. }) => same_ident(a, b),
            (Self::Opaque { .. }, Self::Axis { .. } | Self::Opaque { .. })
            | (Self::Axis { .. }, Self::Opaque { .. }) => true,
            _ => false,
        }
    }

    /// Whether the two give no name two coordinates: of two digits of one axis, one steps whole
    /// multiples of the other's end.
    pub(super) const fn disjoint(self, other: Self) -> bool {
        match (self, other) {
            (
                Self::Axis {
                    stride: a, extent: n, ..
                },
                Self::Axis { stride: b, extent, .. },
            ) => {
                !self.same_name(other)
                    || (self.same_axis(other)
                        && ((a * n > 0 && b.is_multiple_of(a * n)) || (b * extent > 0 && a.is_multiple_of(b * extent))))
            }
            _ => !matches!(self, Self::Opaque { .. }) && !matches!(other, Self::Opaque { .. }),
        }
    }

    pub(super) const fn eq(self, other: Self) -> bool {
        match (self, other) {
            (
                Self::Axis {
                    stride: a, extent: n, ..
                },
                Self::Axis { stride: b, extent, .. },
            ) => self.same_axis(other) && a == b && n == extent,
            (Self::Copies { extent: n }, Self::Copies { extent }) => n == extent,
            (Self::Padding { kind: a, extent: n }, Self::Padding { kind: b, extent }) => {
                a as u8 == b as u8 && n == extent
            }
            _ => false,
        }
    }

    pub(super) const fn is_opaque(self) -> bool {
        matches!(self, Self::Opaque { .. })
    }

    pub(super) const fn is_axis(self) -> bool {
        matches!(self, Self::Axis { .. })
    }

    /// The factor `self / from % (to / from)`.
    pub(super) const fn slice(self, from: usize, to: usize) -> Self {
        let extent = to / from;
        match self {
            Self::Axis { name, size, stride, .. } => Self::Axis {
                name,
                size,
                stride: stride * from,
                extent,
            },
            Self::Copies { .. } => Self::Copies { extent },
            Self::Padding { kind, .. } => Self::Padding { kind, extent },
            Self::Opaque { .. } => Self::Opaque { extent },
        }
    }

    /// Both as one factor, `self` outermost, where one can say it.
    pub(super) const fn join(self, inner: Self) -> Option<Self> {
        let extent = self.extent() * inner.extent();
        match (self, inner) {
            (
                Self::Axis {
                    stride: outer,
                    name,
                    size,
                    ..
                },
                Self::Axis {
                    stride, extent: steps, ..
                },
            ) if self.same_axis(inner) && outer == stride * steps => Some(Self::Axis {
                name,
                size,
                stride,
                extent,
            }),
            (Self::Copies { .. }, Self::Copies { .. }) => Some(Self::Copies { extent }),
            (Self::Padding { kind: a, .. }, Self::Padding { kind: b, .. }) if a as u8 == b as u8 => {
                Some(Self::Padding { kind: a, extent })
            }
            _ => None,
        }
    }
}

const fn same_ident(a: Ident, b: Ident) -> bool {
    let (a, b) = (a.as_str().as_bytes(), b.as_str().as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}
