//! Scientific permission for a first binding belongs to math. Compute checks
//! the available implementations and their costs only after this filter.
use crate::{
    Domain, Encoding, Error, F64, Number, Real, Representation, Result,
    compute::{Automatic, Preferred, Required, Selection},
};

/// An unbound real representation, shared by the operands that must use the
/// same width. An available implementation cannot grant numerical permission.
#[derive(Clone, Debug)]
#[must_use]
pub struct RealBinding {
    admitted: Vec<Representation<Real>>,
    pub(super) request: Request<Representation<Real>>,
}

impl Real {
    /// Admit f64 alone until the caller explicitly names another representation.
    pub fn unbound() -> RealBinding {
        RealBinding {
            admitted: vec![F64.key()],
            request: Request::new(),
        }
    }
}

impl RealBinding {
    /// Extend the eligible set without expressing a preference.
    /// A required width continues to restrict the final choice.
    ///
    /// ```compile_fail
    /// use staged_math::{Real,I32};
    /// let choice = Real::unbound().allow_representation(I32);
    /// ```
    pub fn allow_representation<R: Number<Domain = Real>>(mut self, encoding: Encoding<R>) -> Self {
        self.admit(encoding.key());
        self
    }

    fn admit(&mut self, key: Representation<Real>) {
        if !self.admitted.contains(&key) {
            self.admitted.push(key);
        }
    }

    /// Naming a preferred or required width explicitly admits it. Automatic
    /// preserves existing restrictions and adds no new permission.
    pub fn select_representation(mut self, policy: Selection<Representation<Real>>) -> Self {
        if let Required(key) | Preferred(key) = policy {
            self.admit(key);
        }
        self.request.add(policy);
        self
    }

    /// Check scientific eligibility before resource and implementation checks.
    pub fn admits(&self, key: Representation<Real>) -> bool {
        self.request.permits(key) && self.admitted.contains(&key)
    }
}

/// A type inferred from a later operand must never expand the default real
/// precision. Concrete declarations and named selections already opt in.
pub(crate) fn check_typed_selection<D: Domain, R: Number<Domain = D>>(
    policy: Selection<Encoding<R>>,
) -> Result<()> {
    if matches!(policy, Automatic)
        && std::any::TypeId::of::<D>() == std::any::TypeId::of::<Real>()
        && Encoding::<R>::TYPE.key() != Encoding::<D::Repr>::TYPE.key()
    {
        return Err(Error::Kernel(
            "automatic real binding requires f64 unless another width is explicitly admitted",
        ));
    }
    Ok(())
}

/// Restrictions and preferences narrow the candidates already authorized by
/// the owner. The single-width interface separately admits named tokens.
#[derive(Clone, Debug)]
pub(super) struct Request<K> {
    required: Option<K>,
    preferred: Option<K>,
    conflict: bool,
}

impl<K: Copy + Eq> Request<K> {
    pub(super) fn new() -> Self {
        Self {
            required: None,
            preferred: None,
            conflict: false,
        }
    }

    pub(super) fn add(&mut self, policy: Selection<K>) {
        match policy {
            Required(key) => {
                self.conflict |= self.required.is_some_and(|old| old != key);
                self.required = Some(key);
            }
            Preferred(key) => self.preferred = Some(key),
            Automatic => {}
        }
    }

    pub(super) fn permits(&self, key: K) -> bool {
        !self.conflict && self.required.is_none_or(|k| k == key)
    }

    /// Requirements filter before declaration. Retain any preference for
    /// compute to report, even if a requirement ruled out the preferred key.
    pub(super) fn preference(&self) -> Result<Selection<K>> {
        if self.conflict {
            return Err(Error::Kernel("conflicting required real representations"));
        }
        Ok(self.preferred.map_or(Automatic, Preferred))
    }
}
