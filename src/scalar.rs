use crate::{
    Result,
    compute::{Element, Field, Inputs},
};

/// Mathematical domain with its exact supported host representation.
pub trait Domain {
    /// Numeric type required at the binding boundary.
    type Repr: Element;
}

/// The first real-valued workload uses binary64 throughout.
pub enum Real {}
impl Domain for Real {
    type Repr = f64;
}

/// A scalar input represented by a rank-zero field, independent of any particular plan.
pub struct Scalar<D: Domain> {
    field: Field<D::Repr>,
}

impl<D: Domain> Scalar<D> {
    /// Declare a scalar identity without binding a value.
    pub fn declare() -> Result<Self> {
        Ok(Self {
            field: Field::new([])?,
        })
    }
    /// Bind one element of this domain's representation, without conversion.
    ///
    /// ```compile_fail
    /// use staged_math::{Scalar,Real,compute::Inputs};
    /// let c=Scalar::<Real>::declare().unwrap();
    /// c.bind(&mut Inputs::new(),1_f32).unwrap();
    /// ```
    pub fn bind(&self, inputs: &mut Inputs, value: D::Repr) -> Result<()> {
        inputs.bind_shaped(&self.field, [], [value])
    }
    /// The original field for a typed kernel or read-only observation.
    pub fn field(&self) -> &Field<D::Repr> {
        &self.field
    }
}
