//! The factors that a mapping is a product of.

use crate::{AxisName, Ident, PaddingKind};

/// One factor of a mapping: its elements repeat what is inside it `extent` times, except that
/// [`Padding`](Self::Padding) has what is inside once.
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
    /// What is inside, once, then padding: all that is inside makes `live` equal parts of `extent`,
    /// in lowest terms. `m![A # 8, B]` is `m![[A, B] # 32]`, 3 parts of 8 where `A` is 3.
    Padding {
        /// What the padding holds.
        kind: PaddingKind,
        /// Parts that hold what is inside.
        live: usize,
        /// Parts with the padding.
        extent: usize,
    },
    /// Cells that are no product of digits, such as `m![[A, B] = 6]` where `B` is 4. Nothing is
    /// proved about them: they equal and contain nothing, and may hold any axis.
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

    /// `live` elements, then padding up to `size`.
    pub const fn padding(kind: PaddingKind, live: usize, size: usize) -> Self {
        let (mut common, mut rest) = (size, live);
        while rest > 0 {
            (common, rest) = (rest, common % rest);
        }
        Self::Padding {
            kind,
            live: live / common,
            extent: size / common,
        }
    }

    /// Positions of the factor, each of all that is inside.
    ///
    /// # Panics
    ///
    /// Panics on uneven padding, which is no whole number of them: [`end`](Self::end) places it.
    pub const fn extent(self) -> usize {
        match self {
            Self::Padding { live, extent, .. } => {
                assert!(live == 1, "uneven padding has no whole extent, only an end");
                extent
            }
            Self::Axis { extent, .. } | Self::Copies { extent } | Self::Opaque { extent } => extent,
        }
    }

    /// Elements of the factor where those inside it are `inside`.
    pub const fn end(self, inside: usize) -> usize {
        match self {
            Self::Padding { live, extent, .. } => inside * extent / live,
            _ => inside * self.extent(),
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
            (
                Self::Padding {
                    kind: a,
                    live: cells,
                    extent: n,
                },
                Self::Padding { kind: b, live, extent },
            ) => a as u8 == b as u8 && cells == live && n == extent,
            _ => false,
        }
    }

    /// Whether the factor is what is inside, and nothing more.
    pub(super) const fn is_unit(self) -> bool {
        match self {
            Self::Padding { live, extent, .. } => live == extent,
            _ => self.extent() == 1,
        }
    }

    pub(super) const fn is_opaque(self) -> bool {
        matches!(self, Self::Opaque { .. })
    }

    pub(super) const fn is_padding(self) -> bool {
        matches!(self, Self::Padding { .. })
    }

    pub(super) const fn is_axis(self) -> bool {
        matches!(self, Self::Axis { .. })
    }

    /// The part of the factor, which steps `at` elements, between the elements `low` and `high`.
    pub(super) const fn slice(self, at: usize, low: usize, high: usize) -> Self {
        let extent = high / low;
        match self {
            Self::Axis { name, size, stride, .. } => Self::Axis {
                name,
                size,
                stride: stride * (low / at),
                extent,
            },
            Self::Copies { .. } => Self::Copies { extent },
            Self::Padding { kind, .. } => Self::padding(kind, low, high),
            Self::Opaque { .. } => Self::Opaque { extent },
        }
    }

    /// Both as one factor, `self` outermost, where one can say it.
    pub(super) const fn join(self, inner: Self) -> Option<Self> {
        match (self, inner) {
            (
                Self::Axis {
                    stride: outer,
                    name,
                    size,
                    extent: n,
                },
                Self::Axis { stride, extent, .. },
            ) if self.same_axis(inner) && outer == stride * extent => Some(Self::Axis {
                name,
                size,
                stride,
                extent: n * extent,
            }),
            (Self::Copies { extent: n }, Self::Copies { extent }) => Some(Self::Copies { extent: n * extent }),
            (
                Self::Padding {
                    kind: a,
                    live: cells,
                    extent: n,
                },
                Self::Padding { kind: b, live, extent },
            ) if a as u8 == b as u8 => Some(Self::padding(a, cells * live, n * extent)),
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
