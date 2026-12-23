//! Derive each complete planner key from the types in its result branch.
use crate::{Encoding, Number, Real, Representation};

mod private {
    pub trait Sealed {}
}

/// The common width of one real group, or an ordered tuple of two to twelve
/// group widths. Every element belongs to the real domain. Only the library
/// defines how types correspond to planner keys.
///
/// ```compile_fail
/// use staged_math::RealWidths;
/// let _ = <(f64, i32)>::key();
/// ```
pub trait RealWidths: private::Sealed {
    /// One representation for a single group, a fixed-size array for a tuple.
    type Key: Copy + Eq;

    /// The exact representation of each group in declaration order.
    fn key() -> Self::Key;
}

impl<R: Number<Domain = Real>> private::Sealed for R {}
impl<R: Number<Domain = Real>> RealWidths for R {
    type Key = Representation<Real>;

    fn key() -> Self::Key {
        Encoding::<R>::TYPE.key()
    }
}

// Generate one implementation per arity. The type parameters stay generic,
// so no Cartesian product of widths is generated.
macro_rules! widths {
    ($n:literal, $($group:ident),+) => {
        impl<$($group: Number<Domain = Real>),+> private::Sealed for ($($group,)+) {}
        impl<$($group: Number<Domain = Real>),+> RealWidths for ($($group,)+) {
            type Key = [Representation<Real>; $n];

            fn key() -> Self::Key {
                [$(Encoding::<$group>::TYPE.key()),+]
            }
        }
    };
}

widths!(2, A, B);
widths!(3, A, B, C);
widths!(4, A, B, C, D);
widths!(5, A, B, C, D, E);
widths!(6, A, B, C, D, E, F);
widths!(7, A, B, C, D, E, F, G);
widths!(8, A, B, C, D, E, F, G, H);
widths!(9, A, B, C, D, E, F, G, H, I);
widths!(10, A, B, C, D, E, F, G, H, I, J);
widths!(11, A, B, C, D, E, F, G, H, I, J, K);
widths!(12, A, B, C, D, E, F, G, H, I, J, K, L);
