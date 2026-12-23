//! Scientific permission for a first binding belongs to math. Compute checks
//! the available implementations and their costs only after this filter.
use crate::{
    Domain, Encoding, Error, F64, Number, Real, Representation, Result,
    compute::{
        Automatic, ExecutionContext, Plan, Preferred, Program, Required, Resolution, Selection,
    },
};

/// An unbound real representation, shared by the operands that must use the
/// same width. An available implementation cannot grant numerical permission.
#[derive(Clone, Debug)]
#[must_use]
pub struct RealBinding {
    admitted: Vec<Representation<Real>>,
    required: Option<Representation<Real>>,
    preferred: Option<Representation<Real>>,
    conflict: bool,
}

impl Real {
    /// Admit f64 alone until the caller explicitly names another representation.
    pub fn unbound() -> RealBinding {
        RealBinding {
            admitted: vec![F64.key()],
            required: None,
            preferred: None,
            conflict: false,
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
        match policy {
            Required(key) => {
                self.admit(key);
                self.conflict |= self.required.is_some_and(|old| old != key);
                self.required = Some(key);
            }
            Preferred(key) => {
                self.admit(key);
                self.preferred = Some(key);
            }
            Automatic => {}
        }
        self
    }

    /// Check scientific eligibility before resource and implementation checks.
    pub fn admits(&self, key: Representation<Real>) -> bool {
        !self.conflict && self.required.is_none_or(|k| k == key) && self.admitted.contains(&key)
    }

    /// Resolve one common first binding for complete typed specializations of
    /// the same formula. An excluded program is neither prepared nor costed.
    pub fn prepare<'a>(
        &self,
        context: &ExecutionContext,
        candidates: impl IntoIterator<Item = (Representation<Real>, &'a Program)>,
        recurring_ps: impl Fn(Representation<Real>, &Plan) -> u128,
    ) -> Result<Resolution<Representation<Real>>> {
        if self.conflict {
            return Err(Error::Kernel("conflicting required real representations"));
        }
        let policy = self.preferred.map_or(Automatic, Preferred);
        context.prepare_alternatives(
            policy,
            candidates.into_iter().filter(|(key, _)| self.admits(*key)),
            recurring_ps,
        )
    }
}

/// A type inferred from a later operand must never expand the default real
/// precision. Concrete declarations and named selections already opt in.
pub(super) fn check_typed_selection<D: Domain, R: Number<Domain = D>>(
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
