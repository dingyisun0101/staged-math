//! Keep cuFFT plans, device storage and NVRTC source on the same ABI.
macro_rules! provider {
    ($module:ident,$real:ty,$pair:ident,$kind:ident,$exec:ident,$component:literal) => {
        mod $module {
            type Real = $real;
            use super::super::{Complex, Error, Field, Operation, Program, Result};
            use crate::compute::DeviceBlock;
            use cudarc::{
                cufft::{
                    CudaFft, FftDirection,
                    sys::{cufftType::$kind, $pair},
                },
                driver::{
                    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
                },
                nvrtc::{CompileOptions, compile_ptx_with_opts},
            };
            use std::sync::Arc;
            type Z = Complex<Real>;

            fn provider(e: impl std::fmt::Display) -> Error {
                Error::Provider(e.to_string())
            }
            fn compile() -> Result<CudaFunction> {
                let ctx = CudaContext::new(0).map_err(provider)?;
                let (major, minor) = ctx.compute_capability().map_err(provider)?;
                let ptx = compile_ptx_with_opts(
                    include_str!("operators.cu").replace("double", $component),
                    CompileOptions {
                        fmad: Some(false),
                        prec_div: Some(true),
                        ftz: Some(false),
                        options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                        ..Default::default()
                    },
                )
                .map_err(provider)?;
                ctx.load_module(ptx)
                    .and_then(|module| module.load_function("apply"))
                    .map_err(provider)
            }

            #[derive(Clone, Copy)]
            enum Action {
                Product(usize),
                Transform(bool),
            }
            struct Resident {
                stream: Arc<CudaStream>,
                apply: CudaFunction,
                fft: Option<CudaFft>,
                signal: CudaSlice<$pair>,
                work: CudaSlice<$pair>,
                failed: CudaSlice<u32>,
                factors: Vec<CudaSlice<$pair>>,
                actions: Vec<Action>,
                n: u32,
            }
            impl DeviceBlock for Resident {
                #[allow(unsafe_code)]
                fn advance(&mut self, steps: u64) -> Result<()> {
                    for _ in 0..steps {
                        for &op in &self.actions {
                            let mut scale: Real = 1.;
                            if let Action::Transform(inverse) = op {
                                let dir = if inverse {
                                    scale = 1. / self.n as Real;
                                    FftDirection::Inverse
                                } else {
                                    FftDirection::Forward
                                };
                                self.fft
                                    .as_mut()
                                    .ok_or(Error::IncompatibleProvider)?
                                    .$exec(&mut self.signal, &mut self.work, dir)
                                    .map_err(provider)?;
                                std::mem::swap(&mut self.signal, &mut self.work);
                            }
                            let mut call = self.stream.launch_builder(&self.apply);
                            call.arg(&mut self.signal);
                            let null = 0_u64;
                            match op {
                                Action::Product(i) => {
                                    call.arg(&self.factors[i]);
                                }
                                Action::Transform(_) => {
                                    call.arg(&null);
                                }
                            }
                            call.arg(&self.n).arg(&scale).arg(&mut self.failed);
                            // SAFETY: the matched CUDA ABI uses a 64-bit device pointer (zero
                            // for scaling). Arrays are disjoint, length n, and each thread
                            // writes one element. The one-word error flag is atomic.
                            unsafe { call.launch(LaunchConfig::for_num_elems(self.n)) }
                                .map_err(provider)?;
                        }
                    }
                    let flag = self.stream.clone_dtoh(&self.failed).map_err(provider)?;
                    self.stream.synchronize().map_err(provider)?;
                    if flag[0] != 0 {
                        return Err(Error::Kernel("nonfinite spectral result"));
                    }
                    Ok(())
                }
            }

            impl super::super::private::Provider for Real {
                fn offer(
                    program: Program,
                    state: &Field<Z>,
                    ops: &[Operation<'_, Real>],
                ) -> Result<Program> {
                    let fft = ops.iter().any(|op| !matches!(op, Operation::Multiply(_)));
                    let n = state.shape()[0];
                    if n > i32::MAX as usize || !crate::cuda::libraries(fft) {
                        return Ok(program);
                    }
                    let mut masks: Vec<&Field<Z>> = Vec::new();
                    let actions: Vec<_> = ops
                        .iter()
                        .map(|&op| match op {
                            Operation::Multiply(mask) => {
                                let idx = masks
                                    .iter()
                                    .position(|&m| std::ptr::eq(m, mask))
                                    .unwrap_or_else(|| {
                                        masks.push(mask);
                                        masks.len() - 1
                                    });
                                Action::Product(idx)
                            }
                            Operation::Forward => Action::Transform(false),
                            Operation::Inverse => Action::Transform(true),
                        })
                        .collect();
                    // Two signal buffers, distinct immutable factors, one status word and
                    // a conservative allowance for eight complex arrays of cuFFT scratch.
                    let buffers = masks
                        .len()
                        .checked_add(if fft { 10 } else { 2 })
                        .ok_or(Error::SizeOverflow)?;
                    let bytes = n
                        .checked_mul(buffers)
                        .and_then(|s| s.checked_mul(size_of::<Z>()))
                        .and_then(|s| s.checked_add(4))
                        .ok_or(Error::SizeOverflow)?;
                    let mut bindings =
                        state
                            .manifest()
                            .device::<Resident>("cuda-spectral", n, bytes);
                    let signal = bindings.state(state, [n], |r| {
                        Ok(r.stream
                            .clone_dtoh(&r.signal)
                            .map_err(provider)?
                            .into_iter()
                            .map(|z| Z::new(z.x, z.y))
                            .collect())
                    })?;
                    let masks = masks
                        .into_iter()
                        .map(|mask| bindings.input(mask, [n]))
                        .collect::<Result<Vec<_>>>()?;
                    program.with_device_block(bindings, compile, move |apply, inputs| {
                        let stream = CudaContext::new(0).map_err(provider)?.default_stream();
                        let upload = |v: &[Z]| {
                            stream
                                .clone_htod(
                                    &v.iter()
                                        .map(|z| $pair { x: z.re, y: z.im })
                                        .collect::<Vec<_>>(),
                                )
                                .map_err(provider)
                        };
                        let fft = if fft {
                            Some(
                                CudaFft::plan_1d(n as i32, $kind, 1, stream.clone())
                                    .map_err(provider)?,
                            )
                        } else {
                            None
                        };
                        Ok(Resident {
                            signal: upload(inputs.get(&signal)?)?,
                            work: stream.alloc_zeros(n).map_err(provider)?,
                            factors: masks
                                .iter()
                                .map(|m| upload(inputs.get(m)?))
                                .collect::<Result<_>>()?,
                            failed: stream.alloc_zeros(1).map_err(provider)?,
                            actions: actions.clone(),
                            stream,
                            fft,
                            apply: apply.clone(),
                            n: n as u32,
                        })
                    })
                }
            }
        }
    };
}
provider!(single, f32, float2, CUFFT_C2C, exec_c2c, "float");
provider!(double, f64, double2, CUFFT_Z2Z, exec_z2z, "double");
