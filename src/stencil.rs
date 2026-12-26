//! Local maps on dense fields. Each output site reads only the previous state.
use crate::compute::{Element, Error, Field, Result, Transition};

/// Apply an elementwise map without exposing temporary buffers.
pub fn pointwise<T: Element>(
    state: &mut Field<T>,
    map: impl Fn(&T) -> T + Send + Sync + 'static,
) -> Result<Transition> {
    state.manifest().ordered(state, |mut dst| {
        dst.update("pointwise", move |old, out| {
            for (y, x) in out.iter_mut().zip(old) {
                *y = map(x);
            }
            Ok(())
        })
    })
}

/// Map left, center and right neighbors periodically along the first axis.
/// Accepts `[sites]` or `[sites, independent columns]`. A one-site ring reads itself.
pub fn periodic<T: Element>(
    state: &mut Field<T>,
    map: impl Fn(&T, &T, &T) -> T + Send + Sync + 'static,
) -> Result<Transition> {
    let columns = match state.shape() {
        [_] => 1,
        [_, c] => *c,
        _ => return Err(Error::ShapeMismatch),
    };
    state.manifest().ordered(state, |mut dst| {
        dst.update("periodic stencil", move |old, out| {
            let n = old.len();
            for (j, y) in out.iter_mut().enumerate() {
                let left = if j < columns {
                    n - columns + j
                } else {
                    j - columns
                };
                let right = if j >= n - columns {
                    j - (n - columns)
                } else {
                    j + columns
                };
                *y = map(&old[left], &old[j], &old[right]);
            }
            Ok(())
        })
    })
}
