//! Control-flow shaping primitives.

use std::fmt::Display;

use furiosa_opt_macro::primitive;

/// Carries `#[unroll]` from macro expansion to the device translator.
/// The marker is a call because rustc does not preserve loop attributes in MIR.
#[doc(hidden)]
#[primitive(loop_hint::unroll)]
pub fn __loop_hint_unroll() {}

/// Carries the `MAX` of `#[bound(MAX)]` from macro expansion to the device translator. On the CPU
/// backend it also checks the loop index, so an index outside `0..MAX` panics.
#[doc(hidden)]
#[primitive(loop_hint::bound)]
#[track_caller]
pub fn __loop_hint_bound<I: Copy + Display + TryInto<usize>>(index: I, max: usize) {
    assert!(
        index.try_into().is_ok_and(|index| index < max),
        "a `#[bound({max})]` loop reached index {index}, outside 0..{max}"
    );
}

#[cfg(test)]
mod tests {
    use super::__loop_hint_bound;

    #[test]
    fn a_bounded_loop_accepts_every_index_in_its_range() {
        __loop_hint_bound(0i32, 8);
        __loop_hint_bound(7i32, 8);
    }
}
