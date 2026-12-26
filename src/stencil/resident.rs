//! Double-buffer the complete batch on one stream, with one launch per generation.
use super::{Boundary, Component, Rule, rule::private::Provider, trace};
use crate::compute::{DeviceBlock, Error, Field, Program, Result};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
        ValidAsZeroBits,
    },
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::sync::Arc;

fn provider(e: impl std::fmt::Display) -> Error {
    Error::Provider(e.to_string())
}

fn kernel(source: &str) -> Result<CudaFunction> {
    let ctx = CudaContext::new(0).map_err(provider)?;
    let (major, minor) = ctx.compute_capability().map_err(provider)?;
    let ptx = compile_ptx_with_opts(
        source,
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
        .and_then(|module| module.load_function("site_step"))
        .map_err(provider)
}

struct Block<R> {
    stream: Arc<CudaStream>,
    step: CudaFunction,
    state: CudaSlice<R>,
    scratch: CudaSlice<R>,
    size: u32,
    columns: u32,
    failed: CudaSlice<u32>,
}

impl<R: Component + DeviceRepr> DeviceBlock for Block<R> {
    #[allow(unsafe_code)]
    fn advance(&mut self, steps: u64) -> Result<()> {
        for _ in 0..steps {
            let mut call = self.stream.launch_builder(&self.step);
            call.arg(&self.state)
                .arg(&mut self.scratch)
                .arg(&self.size)
                .arg(&self.columns)
                .arg(&mut self.failed);
            // SAFETY: the generated ABI uses the selected R and two disjoint,
            // checked N * size buffers. Each thread writes one site and the
            // shared error flag is set atomically. All launches use one stream.
            unsafe { call.launch(LaunchConfig::for_num_elems(self.size)) }.map_err(provider)?;
            std::mem::swap(&mut self.state, &mut self.scratch);
        }
        let flag = self.stream.clone_dtoh(&self.failed).map_err(provider)?;
        self.stream.synchronize().map_err(provider)?;
        if flag[0] != 0 {
            return Err(Error::Kernel("nonfinite stencil state"));
        }
        Ok(())
    }
}

fn offer<R: Component + DeviceRepr + ValidAsZeroBits>(
    program: Program,
    field: &Field<R>,
    source: impl Fn() -> String + Send + Sync + 'static,
) -> Result<Program> {
    let &[planes, sites, columns] = field.shape() else {
        return Err(Error::ShapeMismatch);
    };
    let count = sites.checked_mul(columns).ok_or(Error::SizeOverflow)?;
    let total = count.checked_mul(planes).ok_or(Error::SizeOverflow)?;
    // Leave room for rounding the launch up to a whole block.
    if count > (u32::MAX - 1024) as usize
        || total > u32::MAX as usize
        || !crate::cuda::libraries(false)
    {
        return Ok(program);
    }
    let bytes = total
        .checked_mul(2 * size_of::<R>())
        .and_then(|n| n.checked_add(size_of::<u32>()))
        .ok_or(Error::SizeOverflow)?;
    let mut bindings = field
        .manifest()
        .device::<Block<R>>("cuda-site-stencil", count, bytes);
    let state = bindings.state(field, [planes, sites, columns], |b| {
        b.stream.clone_dtoh(&b.state).map_err(provider)
    })?;
    program.with_device_block(
        bindings,
        move || kernel(&source()),
        move |step, inputs| {
            let stream = CudaContext::new(0).map_err(provider)?.default_stream();
            Ok(Block {
                state: stream.clone_htod(inputs.get(&state)?).map_err(provider)?,
                scratch: stream.alloc_zeros(total).map_err(provider)?,
                failed: stream.alloc_zeros(1).map_err(provider)?,
                stream,
                step: step.clone(),
                size: count as u32,
                columns: columns as u32,
            })
        },
    )
}

macro_rules! provider {
    ($real:ty) => {
        impl Provider for $real {
            fn offer<const N: usize, F: Rule<Self, N>>(
                program: Program,
                field: &Field<Self>,
                boundary: Boundary,
                rule: Arc<F>,
            ) -> Result<Program> {
                offer(program, field, move || {
                    trace::source::<Self, N, F>(&rule, boundary)
                })
            }
        }
    };
}
provider!(f32);
provider!(f64);
