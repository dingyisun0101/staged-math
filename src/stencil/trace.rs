//! Specialize a pure local rule once, after CUDA admission. Only fixed
//! operators, internal indices and numeric bit patterns enter the source.
use super::{Boundary, Coefficient, Component, Neighborhood, Rule, Variable};
use std::{
    cell::RefCell,
    fmt::Write,
    marker::PhantomData,
    ops::{Add, Div, Mul, Neg, Sub},
};

#[derive(Default)]
struct Code {
    body: String,
    next: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Value<'a, R> {
    code: &'a RefCell<Code>,
    id: usize,
    width: PhantomData<R>,
}

impl<'a, R> Value<'a, R> {
    fn emit(code: &'a RefCell<Code>, expr: impl std::fmt::Display) -> Self {
        let mut program = code.borrow_mut();
        let id = program.next;
        program.next += 1;
        writeln!(program.body, "    const Real t{id} = {expr};").unwrap();
        Self {
            code,
            id,
            width: PhantomData,
        }
    }
}

impl<R> Neg for Value<'_, R> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::emit(self.code, format_args!("-t{}", self.id))
    }
}

macro_rules! arithmetic {
    ($op:ident, $method:ident, $sign:literal, $($real:ty),+) => {
        impl<R> $op for Value<'_, R> {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                Self::emit(self.code, format_args!(concat!("t{} ", $sign, " t{}"), self.id, rhs.id))
            }
        }
        $(
            impl $op<$real> for Value<'_, $real> {
                type Output = Self;
                fn $method(self, rhs: $real) -> Self { self.$method(self.constant(rhs)) }
            }
            impl<'a> $op<Value<'a, $real>> for $real {
                type Output = Value<'a, $real>;
                fn $method(self, rhs: Self::Output) -> Self::Output { rhs.constant(self).$method(rhs) }
            }
        )+
    };
}
arithmetic!(Add, add, "+", f32, f64);
arithmetic!(Sub, sub, "-", f32, f64);
arithmetic!(Mul, mul, "*", f32, f64);
arithmetic!(Div, div, "/", f32, f64);

impl Variable<f32> for Value<'_, f32> {
    fn constant(self, value: f32) -> Self {
        Self::emit(
            self.code,
            format_args!("__uint_as_float(0x{:08x}u)", value.to_bits()),
        )
    }
}
impl Variable<f64> for Value<'_, f64> {
    fn constant(self, value: f64) -> Self {
        Self::emit(
            self.code,
            format_args!("__longlong_as_double(0x{:016x}ULL)", value.to_bits()),
        )
    }
}

pub(super) fn source<R, const N: usize, F: Rule<R, N>>(rule: &F, boundary: Boundary) -> String
where
    for<'a> Value<'a, R>: Variable<R>,
    R: Component + for<'a> Coefficient<Value<'a, R>>,
{
    let code = RefCell::new(Code::default());
    let record = |index: &str| {
        std::array::from_fn(|k| Value::<R>::emit(&code, format_args!("old[{k}u * size + {index}]")))
    };
    let result = rule.apply(Neighborhood {
        left: record("left"),
        center: record("j"),
        right: record("right"),
    });
    let mut program = code.borrow_mut();
    for (k, value) in result.into_iter().enumerate() {
        let id = value.id;
        writeln!(program.body, "    out[{k}u * size + j] = t{id};").unwrap();
        writeln!(
            program.body,
            "    if (!isfinite(t{id})) atomicExch(failed, 1u);"
        )
        .unwrap();
    }
    let (left, right) = match boundary {
        Boundary::Periodic => ("j + span", "j - span"),
        Boundary::Clamp => ("j", "j"),
    };
    include_str!("site.cu")
        .replace(
            "@type@",
            if size_of::<R>() == 4 {
                "float"
            } else {
                "double"
            },
        )
        .replace("@left@", left)
        .replace("@right@", right)
        .replace("@body@", &program.body)
}
