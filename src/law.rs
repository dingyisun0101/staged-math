//! Typed scalar laws of one sample. Rust specializes the node types into
//! ordinary arithmetic. The same nodes emit CUDA at preparation, without
//! accepting source text or interpreting instructions for individual sites.
use crate::Number;
use std::marker::PhantomData;

mod private {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for u64 {}
}

/// Exact input representations supported by both implementations.
pub trait SampleValue: Number + PartialOrd + private::Sealed {
    #[cfg(feature = "cuda")]
    #[doc(hidden)]
    const CUDA_TYPE: &'static str;
    #[cfg(feature = "cuda")]
    #[doc(hidden)]
    fn literal(self) -> String;
}
impl SampleValue for u64 {
    #[cfg(feature = "cuda")]
    const CUDA_TYPE: &'static str = "unsigned long long";
    #[cfg(feature = "cuda")]
    fn literal(self) -> String {
        format!("{self}ULL")
    }
}
impl SampleValue for f64 {
    #[cfg(feature = "cuda")]
    const CUDA_TYPE: &'static str = "double";
    #[cfg(feature = "cuda")]
    fn literal(self) -> String {
        // Preserve subnormals and signed zero without decimal parsing.
        let bits = i64::from_ne_bytes(self.to_ne_bytes());
        let value = if bits == i64::MIN {
            "(-9223372036854775807LL-1LL)".to_owned()
        } else {
            format!("({bits}LL)")
        };
        format!("__longlong_as_double({value})")
    }
}

/// Closed set of expression nodes. The same node determines the value
/// type, checked CPU operation and generated CUDA operation.
pub trait Term<S: SampleValue>: private::Sealed + Copy + Send + Sync + 'static {
    /// Intermediate representation, including predicates.
    type Value;
    #[doc(hidden)]
    fn at(self, input: S) -> Option<Self::Value>;
    #[cfg(feature = "cuda")]
    #[doc(hidden)]
    fn code(self) -> String;
}

#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct Argument;
impl private::Sealed for Argument {}
impl<S: SampleValue> Term<S> for Argument {
    type Value = S;
    fn at(self, input: S) -> Option<S> {
        Some(input)
    }
    #[cfg(feature = "cuda")]
    fn code(self) -> String {
        "sample".into()
    }
}

impl<S: SampleValue> Term<S> for f64 {
    type Value = f64;
    fn at(self, _: S) -> Option<f64> {
        Some(self)
    }
    #[cfg(feature = "cuda")]
    fn code(self) -> String {
        self.literal()
    }
}

/// An expression with one typed argument. Reuse a subexpression by value.
/// There are no mutable fields, generator calls or implicit casts.
///
/// ```
/// use staged_math::law::Law;
/// let word = Law::<u64>::input();
/// let sign = word.bit::<63>().select(1.0,-1.0).finish().unwrap();
/// assert_eq!(sign.evaluate(1 << 63), Some(1.0));
/// let x = Law::<f64>::input();
/// let f = x.scalar_multiplication(x).scalar_subtraction(1.0).finish().unwrap();
/// assert_eq!(f.evaluate(3.0), Some(8.0));
/// ```
///
/// ```compile_fail
/// use staged_math::law::Law;
/// let bad = Law::<u64>::input().scalar_addition(1.0);
/// ```
///
/// ```compile_fail
/// use staged_math::law::Law;
/// let bad = Law::<f64>::input().scalar_multiplication(2_u64);
/// ```
#[must_use]
#[derive(Clone, Copy)]
pub struct Law<S: SampleValue, N = Argument> {
    term: N,
    valid: bool,
    input: PhantomData<S>,
}
impl<S: SampleValue> Law<S> {
    /// Begin a formula at its sample argument.
    pub fn input() -> Self {
        Self::new(Argument, true)
    }
    /// A binary64 constant independent of the sample.
    pub fn constant(value: f64) -> Law<S, f64> {
        Law::new(value, value.is_finite())
    }
}
impl<S: SampleValue, N> Law<S, N> {
    fn new(term: N, valid: bool) -> Self {
        Self {
            term,
            valid,
            input: PhantomData,
        }
    }
}

/// A real operand is a binary64 literal or another real-valued law
/// over the same argument type.
pub trait Operand<S: SampleValue> {
    #[doc(hidden)]
    type Node: Term<S, Value = f64>;
    #[doc(hidden)]
    fn expression(self) -> Law<S, Self::Node>;
}
impl<S: SampleValue> Operand<S> for f64 {
    type Node = f64;
    fn expression(self) -> Law<S, f64> {
        Law::constant(self)
    }
}
impl<S: SampleValue, N: Term<S, Value = f64>> Operand<S> for Law<S, N> {
    type Node = N;
    fn expression(self) -> Self {
        self
    }
}

macro_rules! arithmetic {
    ($node:ident, $method:ident, $evaluate:ident, $op:literal) => {
        #[doc(hidden)]
        #[derive(Clone, Copy)]
        pub struct $node<A, B>(A, B);
        impl<A, B> private::Sealed for $node<A, B> {}
        impl<S: SampleValue, A: Term<S, Value = f64>, B: Term<S, Value = f64>> Term<S>
            for $node<A, B>
        {
            type Value = f64;
            #[inline]
            fn at(self, input: S) -> Option<f64> {
                self.0.at(input)?.$evaluate(self.1.at(input)?)
            }
            #[cfg(feature = "cuda")]
            fn code(self) -> String {
                format!(
                    "law_local_checked(({}) {} ({}),failed)",
                    self.0.code(),
                    $op,
                    self.1.code()
                )
            }
        }
        impl<S: SampleValue, A: Term<S, Value = f64>> Law<S, A> {
            #[doc=concat!("Apply checked binary64 `",$op,"` in declaration order.")]
            pub fn $method<B: Operand<S>>(self, rhs: B) -> Law<S, $node<A, B::Node>> {
                let b = rhs.expression();
                Law::new($node(self.term, b.term), self.valid && b.valid)
            }
        }
    };
}
arithmetic!(Add, scalar_addition, sum, "+");
arithmetic!(Subtract, scalar_subtraction, difference, "-");
arithmetic!(Multiply, scalar_multiplication, product, "*");
arithmetic!(Divide, scalar_division, quotient, "/");

#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct Bit<const K: u32>;
impl<const K: u32> private::Sealed for Bit<K> {}
impl<const K: u32> Term<u64> for Bit<K> {
    type Value = bool;
    fn at(self, input: u64) -> Option<bool> {
        Some(input & (1_u64 << K) != 0)
    }
    #[cfg(feature = "cuda")]
    fn code(self) -> String {
        format!("((sample & (1ULL << {K})) != 0ULL)")
    }
}
impl Law<u64> {
    /// Test one bit of an unsigned word, from zero through 63.
    pub fn bit<const K: u32>(self) -> Law<u64, Bit<K>> {
        const {
            assert!(K < 64);
        }
        Law::new(Bit, true)
    }
}

#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct Less<A, T>(A, T);
impl<A, T> private::Sealed for Less<A, T> {}
impl<S: SampleValue, A: Term<S, Value = T>, T: SampleValue> Term<S> for Less<A, T> {
    type Value = bool;
    fn at(self, input: S) -> Option<bool> {
        Some(self.0.at(input)? < self.1)
    }
    #[cfg(feature = "cuda")]
    fn code(self) -> String {
        format!("(({}) < ({}))", self.0.code(), self.1.literal())
    }
}
impl<S: SampleValue, A: Term<S>> Law<S, A>
where
    A::Value: SampleValue,
{
    /// Compare to a threshold in exactly the current representation.
    pub fn less_than(self, value: A::Value) -> Law<S, Less<A, A::Value>> {
        Law::new(Less(self.term, value), self.valid && value.valid())
    }
}

#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct Select<P, A, B>(P, A, B);
impl<P, A, B> private::Sealed for Select<P, A, B> {}
impl<S: SampleValue, P: Term<S, Value = bool>, A: Term<S, Value = f64>, B: Term<S, Value = f64>>
    Term<S> for Select<P, A, B>
{
    type Value = f64;
    fn at(self, input: S) -> Option<f64> {
        if self.0.at(input)? {
            self.1.at(input)
        } else {
            self.2.at(input)
        }
    }
    #[cfg(feature = "cuda")]
    fn code(self) -> String {
        format!(
            "(({}) ? ({}) : ({}))",
            self.0.code(),
            self.1.code(),
            self.2.code()
        )
    }
}
impl<S: SampleValue, P: Term<S, Value = bool>> Law<S, P> {
    /// Validate both branches at construction. Evaluate only the chosen one.
    pub fn select<A: Operand<S>, B: Operand<S>>(
        self,
        yes: A,
        no: B,
    ) -> Law<S, Select<P, A::Node, B::Node>> {
        let (a, b) = (yes.expression(), no.expression());
        Law::new(
            Select(self.term, a.term, b.term),
            self.valid && a.valid && b.valid,
        )
    }
}

/// A valid scalar map with a binary64 output.
#[derive(Clone, Copy)]
pub struct CompiledLaw<S, N>(N, PhantomData<S>);
impl<S: SampleValue, N: Term<S, Value = f64>> Law<S, N> {
    /// Reject non-finite constants before building any execution plan.
    pub fn finish(self) -> Option<CompiledLaw<S, N>> {
        self.valid.then_some(CompiledLaw(self.term, PhantomData))
    }
}
impl<S: SampleValue, N: Term<S, Value = f64>> CompiledLaw<S, N> {
    /// Compute directly in native code. A non-finite argument or evaluated
    /// intermediate rejects the result, even if a later value would be finite.
    #[inline]
    pub fn evaluate(self, sample: S) -> Option<f64> {
        if !sample.valid() {
            return None;
        }
        self.0.at(sample)
    }

    /// Emit one device function for a trusted provider, with an unsigned
    /// 32-bit sticky error flag. Use precise division, preserve subnormals
    /// and disable contraction. The source contains no user-supplied text.
    #[cfg(feature = "cuda")]
    pub fn cuda_source(self) -> String {
        let input = if S::CUDA_TYPE == "double" {
            "*failed |= law_nonfinite(sample);"
        } else {
            ""
        };
        format!(
            r#"
// IEEE binary64 has exponent 0x7ff for every infinity and NaN.
__device__ __forceinline__ unsigned int law_nonfinite(double x) {{
    return static_cast<unsigned int>((__double2hiint(x) & 0x7ff00000) == 0x7ff00000);
}}
__device__ __forceinline__ double law_local_checked(double x, unsigned int* failed) {{
    *failed |= law_nonfinite(x);
    return x;
}}
__device__ __forceinline__ double staged_local_law({0} sample, unsigned int* failed) {{
    {input}
    return {1};
}}
__device__ __forceinline__ double staged_law({0} sample, unsigned int* failed) {{
    unsigned int invalid = 0u;
    const double result = staged_local_law(sample,&invalid);
    if (invalid) atomicExch(failed,1u);
    return result;
}}
"#,
            S::CUDA_TYPE,
            self.0.code()
        )
    }
}
