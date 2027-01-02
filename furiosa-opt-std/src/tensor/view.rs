use std::cmp::Ordering;
use std::marker::PhantomData;

use abi_stable::std_types::RBox;
use furiosa_mapping::*;
use furiosa_opt_lower::{PadInput, TileInput, TileMappingInput, config_pad, config_tile, tile_mapping};
use furiosa_opt_macro::primitive;

use super::Tensor;
use crate::backend::{Backend, internal};
use crate::runtime::CurrentBackend;
use crate::scalar::*;

/// The mapping of a tile: `Element` with its part `Index` cut to the first `LEN` cells, and padding
/// of `HOLE_FILL` in place of the others. `Tiled<m![A], m![A, B], 1, _>` is `m![A = 1 # A, B]`.
#[primitive(mapping::Tiled)]
pub struct Tiled<Index, Element, const LEN: usize, const HOLE_FILL: PaddingKind>(PhantomData<(Index, Element)>);

impl<Index, Element, const LEN: usize, const HOLE_FILL: PaddingKind> std::fmt::Debug
    for Tiled<Index, Element, LEN, HOLE_FILL>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Tiled").field(&self.0).finish()
    }
}

impl<Index, Element, const LEN: usize, const HOLE_FILL: PaddingKind> Clone for Tiled<Index, Element, LEN, HOLE_FILL> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<Index: M, Element: M, const LEN: usize, const HOLE_FILL: PaddingKind> M for Tiled<Index, Element, LEN, HOLE_FILL> {
    const SIZE: usize = Element::SIZE;
    const CONST: ConstMapping = match Element::CONST.tile(Index::CONST, LEN, HOLE_FILL) {
        Some(tile) => tile,
        None => ConstMapping::of(Factor::Opaque { extent: Self::SIZE }),
    };

    fn to_value() -> Mapping {
        tile_mapping(TileMappingInput {
            index: Index::to_value(),
            element: Element::to_value(),
            len: LEN,
            hole_fill: HOLE_FILL,
        })
        .unwrap_or_else(|error| panic!("{error}"))
    }

    fn map(index: usize) -> Cell {
        Self::to_value().index(index)
    }
}

/// Panics if `E2`'s type-level derivation (e.g. a [`Tiled`] built from an invalid split) is not
/// well-formed. Does not, and cannot, check that `E2` actually corresponds to any particular
/// source mapping -- only that its own derivation holds together.
pub(super) fn assert_valid_derivation<E2: M>() {
    E2::to_value();
}

/// Which cells of a base tensor a view covers, without the base's cells: an offset into the base,
/// with the view's own mapping `E` at the type level. A [`View`] pairs it with the cells; an HBM
/// view applies it to the bytes it loads from device memory with [`Self::over`].
pub(crate) struct Window<E: M> {
    offset: Index,
    // Elements before the window besides `offset`: the copies an `m![N]` factor makes share one
    // coordinate, so only a position tells them apart.
    skip: usize,
    // The base tensor's live-axis mapping, set at construction, renamed by `reshape` and left untouched
    // by `retile` (which only narrows `E`). A tile records its axis in `offset` as a live `Symbol` but represents it in
    // `E` as padding; `base_map` keeps the axis live so a partial-view relayout can resolve the
    // offset's physical wire base against the real layout (see [`Backend::transpose`]).
    base_map: Mapping,
    _marker: PhantomData<E>,
}

impl<E: M> std::fmt::Debug for Window<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Window")
            .field("offset", &self.offset)
            .field("skip", &self.skip)
            .field("base_map", &self.base_map)
            .field("_marker", &self._marker)
            .finish()
    }
}

impl<E: M> Clone for Window<E> {
    fn clone(&self) -> Self {
        Self {
            offset: self.offset.clone(),
            skip: self.skip,
            base_map: self.base_map.clone(),
            _marker: PhantomData,
        }
    }
}

impl<E: M> Window<E> {
    /// Every cell of a base tensor laid out as `E`.
    pub(crate) fn new() -> Self {
        Self {
            offset: Index::new(),
            skip: 0,
            base_map: E::to_value(),
            _marker: PhantomData,
        }
    }

    /// The window with `I` fixed at `start`, declared as `E2`; a start on padding panics, and `kind`
    /// says which padding a tile leaves around itself. `E2` is trusted, as
    /// [`TensorViewMut::retile`] describes.
    /// Panics if the window of `len` positions starting at `start` exceeds `I`'s extent.
    pub(crate) fn retile<I: M, E2: M>(self, start: usize, len: usize, kind: PaddingKind) -> Window<E2> {
        assert!(
            start.checked_add(len).is_some_and(|end| end <= I::SIZE),
            "tile window exceeds index extent: start {start}, length {len}, extent {}",
            I::SIZE,
        );
        let mut offset = self.offset;
        offset
            .add_mapping::<I>(start, kind)
            .unwrap_or_else(|kind| panic!("tile start maps to {kind:?} padding"));
        Window {
            offset,
            skip: self.skip,
            base_map: self.base_map,
            _marker: PhantomData,
        }
    }

    /// The same cells declared as `E2`, which the caller states moves no cell.
    pub(crate) fn redeclare<E2: M>(self) -> Window<E2> {
        Window {
            offset: self.offset,
            skip: self.skip,
            base_map: self.base_map,
            _marker: PhantomData,
        }
    }

    /// The same cells under the names of `E2`, the mapping `m![Outer, Element]`, by which later tiles
    /// find them: what the old names placed before the window becomes elements to skip.
    ///
    /// [`redeclare`](Self::redeclare) may leave `Element` another extent than the owner has there, at
    /// its outermost.
    pub(crate) fn reshape<Outer: M, Element: M, E2: M>(self) -> Window<E2> {
        let inner = RBox::new(Element::to_value());
        let extent = self.base_len() / Outer::SIZE;
        let element = match extent.cmp(&Element::SIZE) {
            Ordering::Equal => Element::to_value(),
            Ordering::Greater => Mapping::Padding {
                inner,
                padding: extent,
                kind: PaddingKind::Top,
            },
            Ordering::Less => Mapping::Resize { inner, resize: extent },
        };
        Window {
            offset: Index::new(),
            skip: self.window_base(),
            base_map: Outer::to_value().pair(element),
            _marker: PhantomData,
        }
    }

    /// Element position where this window starts in the base tensor's wire layout, 0 for an untiled
    /// view. Walks the base mapping, so it is computed on demand rather than carried.
    pub(crate) fn window_base(&self) -> usize {
        self.skip + crate::storage::window_base(&self.base_map, &self.offset)
    }

    /// Element count of the base tensor.
    pub(crate) fn base_len(&self) -> usize {
        self.base_map.size()
    }

    /// This window's cells of `base`, the storage of the tensor the window was taken from.
    pub(crate) fn over<'b, D: Scalar, B: Backend>(&self, base: &'b B::Storage<D>) -> TensorView<'b, D, E, B> {
        TensorView {
            inner: base,
            window: self.clone(),
            marker: PhantomData,
        }
    }

    /// [`Self::over`], to write.
    pub(crate) fn over_mut<'b, D: Scalar, B: Backend>(
        &self,
        base: &'b mut B::Storage<D>,
    ) -> TensorViewMut<'b, D, E, B> {
        TensorViewMut {
            inner: base,
            window: self.clone(),
            marker: PhantomData,
        }
    }
}

/// The cells of a base tensor a view covers: `inner` is where the base tensor's cells are, and
/// `window` which of them the view covers, in the view's current logical layout `E` (changed by
/// tiling). `S` is the only thing the kinds of view differ in:
/// - [`TensorView`] / [`TensorViewMut`]: the base tensor's host storage, which the view reads and
///   writes directly.
/// - an HBM view's device memory, whose cells a device function reads only through the backend.
pub struct View<'l, D: Scalar, E: M, B: Backend, S> {
    pub(crate) inner: S,
    pub(crate) window: Window<E>,
    pub(crate) marker: PhantomData<fn() -> (&'l (), D, B)>,
}

/// Mutable view into a tensor's host storage. Borrows the concrete storage of some base tensor
/// (mapping-agnostic after the storage-layer mapping erasure, so retiling is a plain rewrap of the
/// same borrow, no cast).
pub type TensorViewMut<'l, D, E, B = CurrentBackend> = View<'l, D, E, B, &'l mut <B as internal::Backend>::Storage<D>>;

impl<'l, D: Scalar, E: M, B: Backend, S: std::fmt::Debug> std::fmt::Debug for View<'l, D, E, B, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("View")
            .field("inner", &self.inner)
            .field("offset", &self.window.offset)
            .finish()
    }
}

/// Immutable view into a tensor's host storage; see [`TensorViewMut`].
pub type TensorView<'l, D, E, B = CurrentBackend> = View<'l, D, E, B, &'l <B as internal::Backend>::Storage<D>>;

impl<'l, D: Scalar, E: M, B: Backend, S> View<'l, D, E, B, S> {
    /// Every cell of the base tensor `inner` holds.
    pub(crate) fn whole(inner: S) -> Self {
        Self {
            inner,
            window: Window::new(),
            marker: PhantomData,
        }
    }

    /// [`Window::reshape`] of the view.
    pub(crate) fn reshape_window<Outer: M, Element: M, E2: M>(self) -> View<'l, D, E2, B, S> {
        View {
            inner: self.inner,
            window: self.window.reshape::<Outer, Element, _>(),
            marker: PhantomData,
        }
    }

    /// Tiles `I` of the factor `Whole`, which sits right inside `Outer`, the outermost factors of `E`.
    /// A tile of all of `Whole` starts by position, so each copy of an `m![N]` factor is its own.
    pub(crate) fn retile_factor<Outer: M, Whole: M, I: M, E2: M>(
        self,
        start: usize,
        len: usize,
        kind: PaddingKind,
    ) -> View<'l, D, E2, B, S> {
        assert_valid_derivation::<E2>();
        let cells = self.window.base_len() / (Outer::SIZE * Whole::SIZE);
        let offset = self.window.offset.clone();
        let mut window = self.window.retile::<I, E2>(start, len, kind);
        if I::to_value() == Whole::to_value() {
            window.offset = offset;
            window.skip += start * cells;
        }
        View {
            inner: self.inner,
            window,
            marker: PhantomData,
        }
    }
}

impl<'l, D: Scalar, E: M, B: Backend, S: Clone> Clone for View<'l, D, E, B, S> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            window: self.window.clone(),
            marker: PhantomData,
        }
    }
}

impl<'l, D: Scalar, E: M, B: Backend> From<TensorViewMut<'l, D, E, B>> for TensorView<'l, D, E, B> {
    fn from(view: TensorViewMut<'l, D, E, B>) -> Self {
        Self {
            inner: view.inner,
            window: view.window,
            marker: PhantomData,
        }
    }
}

impl<'l, D: Scalar, E: M, B: Backend> TensorViewMut<'l, D, E, B> {
    pub(crate) fn reborrow(&mut self) -> TensorViewMut<'_, D, E, B> {
        TensorViewMut {
            inner: &mut *self.inner,
            window: self.window.clone(),
            marker: PhantomData,
        }
    }

    /// Creates a new tensor view mut.
    pub(crate) fn new(inner: &'l mut B::Storage<D>) -> Self {
        Self {
            inner,
            window: Window::new(),
            marker: PhantomData,
        }
    }

    /// Splits the tensor view by tiling. As a write destination, the cells outside
    /// the tile must be down padding ([`PaddingKind::Bottom`]) so the commit
    /// sequencer never writes them.
    pub fn tile<I: M, E2: M, const LEN: usize>(self, start: usize) -> TensorViewMut<'l, D, E2, B> {
        config_tile(TileInput {
            index: I::to_value(),
            element: E::to_value(),
            expected: E2::to_value(),
            len: LEN,
            hole_fill: PaddingKind::Bottom,
        })
        .unwrap_or_else(|e| panic!("{e}"));
        self.retile::<I, E2>(start, LEN)
    }

    /// Creates a mutable tile whose mapping is derived from the source mapping.
    pub(crate) fn tile_derived<I: M, const LEN: usize>(
        self,
        start: usize,
    ) -> TensorViewMut<'l, D, Tiled<I, E, LEN, { PaddingKind::Bottom }>, B> {
        self.retile_derived::<I, Tiled<I, E, LEN, { PaddingKind::Bottom }>>(start, LEN)
    }

    /// Rewraps a derived tile, panicking if its type-level split is invalid. `assert_valid_derivation`
    /// only catches a broken *derivation* (e.g. an invalid [`Tiled`]); it does not, and cannot, check
    /// that `E2` actually corresponds to `E` -- see [`Self::retile`]'s warning. Only call this with an
    /// `E2` derived from `E` by construction.
    pub(crate) fn retile_derived<I: M, E2: M>(self, start: usize, len: usize) -> TensorViewMut<'l, D, E2, B> {
        assert_valid_derivation::<E2>();
        self.retile::<I, E2>(start, len)
    }

    /// The rewrap half of [`Self::tile`], for a caller that has already checked the split. A
    /// `DmTensorView` checks the one axis class its tile retargets, which its combined `E` cannot state.
    ///
    /// `E2` is trusted, not verified: only `I`'s position is checked against `E` (via the offset), and
    /// `E2` itself is recorded solely at the type level, with no comparison to `E` or the base mapping.
    /// Passing an `E2` that is not actually `E` with `I` fixed at `start` (byte-for-byte, including
    /// every other axis's stride) compiles and does not panic; it silently reads or writes the wrong
    /// addresses. Only pass an `E2` derived from the caller's *own* `E` by construction (see
    /// [`Tiled`], or a type checked the way [`Self::tile`] checks `E2` with [`config_tile`]) -- never a
    /// type merely declared to have the right shape.
    pub(crate) fn retile<I: M, E2: M>(self, start: usize, len: usize) -> TensorViewMut<'l, D, E2, B> {
        TensorViewMut {
            inner: self.inner,
            window: self.window.retile::<I, E2>(start, len, PaddingKind::Bottom),
            marker: PhantomData,
        }
    }

    /// Reshapes the view to a different mapping `E2` over the same borrow, consuming `self`. A reshape
    /// is a MOVE: a rewrap of the same mapping-agnostic storage borrow (no data copied, no second
    /// handle). The view keeps its place in the owner, and later tiles name the new axes.
    /// Sound on every backend, whose storage is mapping-agnostic (bare buffer / codegen relabel).
    ///
    /// # Safety
    ///
    /// `E::SIZE == E2::SIZE` is asserted below; the genuine precondition is that `E` and `E2` lay the
    /// elements out in the SAME physical (wire) order, so the relabel moves no data. Axis regrouping
    /// (merge/split) preserves wire order and is valid; a permutation is not (use [`Self::transpose`]).
    ///
    /// Kept a *runtime* `assert_eq!`, not a `const` block: every
    /// `{Dm,Hbm}TensorView(Mut)::reshape` delegates its `Element`-inclusive combined mapping here (see
    /// [`Tensor::reshape`]'s matching note -- a `const` block trips at monomorphization regardless of
    /// whether the call is ever reached at runtime).
    pub unsafe fn reshape<E2: M>(self) -> TensorViewMut<'l, D, E2, B> {
        assert_eq!(E::SIZE, E2::SIZE);
        self.reshape_window::<Identity, E2, _>()
    }

    /// Reads the mutable view without consuming it.
    pub(crate) fn read(&self) -> Tensor<D, E, B> {
        self.window.over::<D, B>(&*self.inner).read()
    }

    /// Transposes from a tensor. Delegates to [`Backend::transpose`], passing both storages, where
    /// each view starts in its storage, and the source's live-axis map.
    pub fn transpose<'lsrc, Src: M>(&mut self, src: TensorView<'lsrc, D, Src, B>, allow_broadcast: bool) {
        B::transpose::<D, Src, E>(
            self.inner,
            src.inner,
            src.window.window_base(),
            self.window.window_base(),
            &src.window.base_map,
            allow_broadcast,
        );
    }
}

impl<'l, D: Scalar, E: M, B: Backend> TensorView<'l, D, E, B> {
    /// Splits the tensor view by tiling. As a read source, the cells outside the
    /// tile stay accessible ([`PaddingKind::Top`]).
    pub fn tile<I: M, E2: M, const LEN: usize>(&self, start: usize) -> TensorView<'l, D, E2, B> {
        config_tile(TileInput {
            index: I::to_value(),
            element: E::to_value(),
            expected: E2::to_value(),
            len: LEN,
            hole_fill: PaddingKind::Top,
        })
        .unwrap_or_else(|e| panic!("{e}"));
        self.retile::<I, E2>(start, LEN)
    }

    /// Creates a tile whose mapping is derived from the source mapping.
    pub(crate) fn tile_derived<I: M, const LEN: usize>(
        &self,
        start: usize,
    ) -> TensorView<'l, D, Tiled<I, E, LEN, { PaddingKind::Top }>, B> {
        self.retile_derived::<I, Tiled<I, E, LEN, { PaddingKind::Top }>>(start, LEN)
    }

    /// Rewraps a derived tile, panicking if its type-level split is invalid. `assert_valid_derivation`
    /// only catches a broken *derivation* (e.g. an invalid [`Tiled`]); it does not, and cannot, check
    /// that `E2` actually corresponds to `E` -- see [`Self::retile`]'s warning. Only call this with an
    /// `E2` derived from `E` by construction.
    pub(crate) fn retile_derived<I: M, E2: M>(&self, start: usize, len: usize) -> TensorView<'l, D, E2, B> {
        assert_valid_derivation::<E2>();
        self.retile::<I, E2>(start, len)
    }

    /// The rewrap half of [`Self::tile`], for a caller that has already checked the split. See
    /// [`TensorViewMut::retile`] -- same trust, same silent-misaddress risk if `E2` is not truly `E`
    /// with `I` fixed at `start`.
    pub(crate) fn retile<I: M, E2: M>(&self, start: usize, len: usize) -> TensorView<'l, D, E2, B> {
        TensorView {
            inner: self.inner,
            window: self.window.clone().retile::<I, E2>(start, len, PaddingKind::Top),
            marker: PhantomData,
        }
    }

    /// Creates a view at one position of each independent axis.
    pub(crate) fn retile_axes<E2: M>(&self, axes: &[Mapping], starts: &[usize]) -> TensorView<'l, D, E2, B> {
        assert_eq!(axes.len(), starts.len());
        let mut window = self.window.clone().redeclare::<E2>();
        for (axis, &start) in axes.iter().zip(starts) {
            match axis.index(start) {
                Cell::Index(index) => window.offset.add(index),
                Cell::Padding(kind) => panic!("tile start maps to {kind:?} padding"),
                Cell::OutOfBounds => panic!("tile start maps out of bounds"),
            }
        }
        TensorView {
            inner: self.inner,
            window,
            marker: PhantomData,
        }
    }

    /// Reshapes the view to a different mapping `E2` over the same borrow, consuming `self`. A reshape
    /// is a MOVE: a rewrap of the same mapping-agnostic storage borrow (no data copied, no second
    /// handle). The view keeps its place in the owner, and later tiles name the new axes.
    /// Sound on every backend, whose storage is mapping-agnostic (bare buffer / codegen relabel).
    ///
    /// # Safety
    ///
    /// `E::SIZE == E2::SIZE` is asserted below; the genuine precondition is that `E` and `E2` lay the
    /// elements out in the SAME physical (wire) order, so the relabel moves no data. Axis regrouping
    /// (merge/split) preserves wire order and is valid; a permutation is not (use `transpose`).
    ///
    /// Kept a *runtime* `assert_eq!`, not a `const` block: every
    /// `{Dm,Hbm}TensorView(Mut)::reshape` delegates its `Element`-inclusive combined mapping here (see
    /// [`Tensor::reshape`]'s matching note -- a `const` block trips at monomorphization regardless of
    /// whether the call is ever reached at runtime).
    pub unsafe fn reshape<E2: M>(self) -> TensorView<'l, D, E2, B> {
        assert_eq!(E::SIZE, E2::SIZE);
        self.reshape_window::<Identity, E2, _>()
    }

    /// Reads the whole view's bytes as `D2` cells laid out as `E2`, consuming `self`: a rewrap of the
    /// same borrow under another scalar, no data copied.
    ///
    /// # Safety
    ///
    /// `E2` must lay out each `D2` cell where its bytes sit in `E`'s layout of `D`. The view must
    /// cover its whole owner, as a tiled view's offset counts `D` cells (asserted).
    pub(crate) unsafe fn reinterpret<D2: Scalar, E2: M>(self) -> TensorView<'l, D2, E2, B> {
        assert!(
            self.window.window_base() == 0 && self.window.base_len() == E::SIZE,
            "only a view of its whole owner reads its bytes as another scalar"
        );
        TensorView {
            inner: B::reinterpret(self.inner),
            window: Window::new(),
            marker: PhantomData,
        }
    }

    /// Views the same cells inside the wider buffer they sit in: `m![A, B]` as `m![A # n, B]`. Safe for
    /// the reason a `Top` pad is: the added cells are declared don't-care, so a read never resolves one.
    ///
    /// Padding only at the OUTERMOST position ([`config_pad`]), which leaves every cell where it is.
    /// Use it where a consumer needs the extent stated and the view's type has dropped it, such as the
    /// two operands of an interleave, which must agree on one `Element`.
    pub fn pad<E2: M>(self) -> TensorView<'l, D, E2, B> {
        config_pad(PadInput {
            element: E::to_value(),
            expected: E2::to_value(),
        })
        .unwrap_or_else(|e| panic!("{e}"));
        self.redeclare()
    }

    /// Views a padded buffer's live cells alone: `m![A # n, B]` as `m![A, B]`, the inverse of
    /// [`Self::pad`]. Address-preserving for the same reason: an OUTERMOST pad sits above every live
    /// cell, so dropping it moves none of them and only stops the declaration short of the pad.
    ///
    /// This is what a consumer of a wider-staged producer needs, and it is NOT the same as tiling the
    /// live rows out: a tile leaves the base buffer as the source, so a fetch from it still spans the
    /// extent. An unpad re-declares the buffer, so the fetch spans the live cells alone.
    pub fn unpad<E2: M>(self) -> TensorView<'l, D, E2, B> {
        config_pad(PadInput {
            element: E2::to_value(),
            expected: E::to_value(),
        })
        .unwrap_or_else(|e| panic!("{e}"));
        self.redeclare()
    }

    /// The rewrap [`Self::pad`] and [`Self::unpad`] share, with no check of its own. Callers that hold
    /// the mapping CLASSES apart (`DmTensorView`) check the one class whose extent changes and come here
    /// for the rewrap, since padding their combined mapping at the outermost would pad the distribution
    /// axes instead of the buffer.
    pub(crate) fn redeclare<E2: M>(self) -> TensorView<'l, D, E2, B> {
        TensorView {
            inner: self.inner,
            window: self.window.redeclare(),
            marker: PhantomData,
        }
    }

    /// Reads the tensor view into a new tensor. Delegates to [`Backend::transpose`], so the read is a
    pub fn read(self) -> Tensor<D, E, B> {
        let mut result = Tensor::zeroed();
        result.view_mut().transpose(self, false);
        result
    }

    /// Creates a new tensor view.
    pub(crate) fn new(inner: &'l B::Storage<D>) -> Self {
        Self {
            inner,
            window: Window::new(),
            marker: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    /// A tile says the same mapping at compile time as at run time.
    #[test]
    fn tile_constant_is_its_value() {
        fn assert_tile<Index: M, const LEN: usize, Element: M, Want: M>() {
            type Hole<Index, Element, const LEN: usize> = Tiled<Index, Element, LEN, { PaddingKind::Bottom }>;
            let tile = Hole::<Index, Element, LEN>::CONST;
            assert!(tile.eq(Want::CONST), "{tile:?} for {:?}", Want::CONST);
            assert_eq!(
                Hole::<Index, Element, LEN>::to_value().normalize(),
                Want::to_value().normalize()
            );
        }
        axes![A = 8, B = 4, Three = 3, One = 1];
        assert_tile::<m![A], 1, m![A, B], m![A = 1 #{!} 8, B]>();
        assert_tile::<m![A], 4, m![B, A], m![B, A = 4 #{!} 8]>();
        assert_tile::<m![A], 3, m![A, B], m![A = 3 #{!} 8, B]>();
        assert_tile::<m![A / 2], 3, m![B, A], m![B, A / 2 = 3 #{!} 4, A % 2]>();
        assert_tile::<m![A = 6], 2, m![A = 6, B], m![A = 2 #{!} 6, B]>();
        assert_tile::<m![A = 6], 4, m![A = 6 # 8, B], m![A = 4 #{!} 6 # 8, B]>();
        assert_tile::<m![Three # 8], 1, m![Three # 8, B], m![1 #{!} 8, B]>();
        assert_tile::<m![B # 8], 2, m![A, B # 8], m![A, B = 2 #{!} 8]>();
        assert_tile::<m![One], 1, m![A, One, B], m![A, B]>();
        assert_tile::<m![1], 1, m![A, B], m![A, B]>();
    }

    /// Renaming a contiguous prefix preserves its distinct values after removing outer padding.
    #[test]
    fn reads_renamed_prefix() {
        axes![Capacity = 16, Selected = 4];
        let source = Tensor::<i32, m![Capacity], Cpu>::from_vec(100..116);
        let prefix = source.view().tile::<m![Capacity], m![Capacity = 4 # Capacity], 4>(0);
        // SAFETY: the zero-offset prefix keeps the same physical cell order and buffer size.
        let renamed = unsafe { prefix.reshape::<m![Selected # Capacity]>() };
        assert_eq!(renamed.unpad::<m![Selected]>().read().into_vec(), [100, 101, 102, 103]);
    }

    /// A displaced view retains its owner's coordinates after an address-preserving reshape.
    #[test]
    fn reads_displaced_prefix() {
        axes![Capacity = 16];
        let source = Tensor::<i32, m![Capacity], Cpu>::from_vec(100..116);
        let prefix = source.view().tile::<m![Capacity], m![Capacity = 4 # Capacity], 4>(8);
        // SAFETY: the mapping and offset axes are unchanged.
        let reshaped = unsafe { prefix.reshape::<m![Capacity = 4 # Capacity]>() };
        assert_eq!(
            reshaped.unpad::<m![Capacity = 4]>().read().into_vec(),
            [108, 109, 110, 111]
        );
    }

    /// A mutable origin view can tile the new axes after renaming a prefix.
    #[test]
    fn writes_renamed_prefix() {
        axes![Capacity = 16, Selected = 4];
        let mut destination = Tensor::<i32, m![Capacity], Cpu>::from_vec(100..116);
        let prefix = destination
            .view_mut()
            .tile::<m![Capacity], m![Capacity = 4 #{!} Capacity], 4>(0);
        // SAFETY: the origin prefix preserves physical cell order and buffer size.
        let renamed = unsafe { prefix.reshape::<m![Selected #{!} Capacity]>() };
        renamed
            .tile::<m![Selected], m![Selected = 1 #{!} Capacity], 1>(2)
            .transpose(Tensor::<i32, m![Selected = 1], Cpu>::from_vec([999]).view(), false);
        assert_eq!(
            destination.into_vec(),
            [
                100, 101, 999, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115
            ]
        );
    }
}
