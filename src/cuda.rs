//! Optional discovery for the first CUDA device visible to this process.
//! The caller owns admission. Discovery never launches a numerical kernel.
use crate::compute::{Error, Result};

/// Initialize the driver and identify device zero in the visible set.
#[allow(unsafe_code)]
pub fn device() -> Result<String> {
    // SAFETY: cudarc only probes its platform CUDA driver names.
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Err(Error::Provider("CUDA driver unavailable".into()));
    }
    let ctx = cudarc::driver::CudaContext::new(0).map_err(|e| Error::Provider(e.to_string()))?;
    let name = ctx.name().map_err(|e| Error::Provider(e.to_string()))?;
    Ok(format!("cuda:0 {name}"))
}

/// Check the driver, runtime compiler and, when requested, cuFFT loader.
/// Availability of these libraries alone does not establish device admission.
#[allow(unsafe_code)]
pub fn libraries(fft: bool) -> bool {
    // SAFETY: these are cudarc loader probes for the installed NVIDIA libraries.
    unsafe {
        cudarc::driver::sys::is_culib_present()
            && cudarc::nvrtc::sys::is_culib_present()
            && (!fft || cudarc::cufft::sys::is_culib_present())
    }
}
