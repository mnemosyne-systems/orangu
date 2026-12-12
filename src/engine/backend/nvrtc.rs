// Copyright (C) 2026 The orangu community
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! NVRTC, CUDA's runtime compiler, loaded from whichever CUDA toolkit is
//! installed: 13, 12 or 11.
//!
//! The CUDA backend compiles its kernels to PTX at startup. `cudarc`'s own
//! NVRTC binding looks only for the library names of the CUDA version it was
//! built against, so a machine with only a newer toolkit would find no
//! compiler. The handful of NVRTC calls a compile needs have kept their C
//! signatures across every CUDA release since 11, so they are loaded here by
//! name from the first library that opens. Needs no GPU and no driver: a
//! compile is a host-side translation.

use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

/// `nvrtcResult`: `0` is `NVRTC_SUCCESS`.
type NvrtcResult = c_int;
/// `nvrtcProgram`, an opaque handle.
type Program = *mut c_void;

type CreateProgram = unsafe extern "C" fn(
    *mut Program,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> NvrtcResult;
type CompileProgram = unsafe extern "C" fn(Program, c_int, *const *const c_char) -> NvrtcResult;
type GetSize = unsafe extern "C" fn(Program, *mut usize) -> NvrtcResult;
type GetText = unsafe extern "C" fn(Program, *mut c_char) -> NvrtcResult;
type DestroyProgram = unsafe extern "C" fn(*mut Program) -> NvrtcResult;
type Version = unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult;

/// The library's entry points, resolved once.
struct Nvrtc {
    create: CreateProgram,
    compile: CompileProgram,
    ptx_size: GetSize,
    ptx: GetText,
    log_size: GetSize,
    log: GetText,
    destroy: DestroyProgram,
    version: Version,
    /// Where the library was opened from, for messages.
    name: String,
    /// Keeps the entry points above valid for the life of the process.
    _library: libloading::Library,
}

/// The file names NVRTC goes by, newest first: the versioned names a
/// runtime-only install has, then the unversioned one a development
/// install adds.
fn library_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &[
            "nvrtc64_130_0.dll",
            "nvrtc64_120_0.dll",
            "nvrtc64_112_0.dll",
        ]
    } else if cfg!(target_os = "macos") {
        &[]
    } else {
        &[
            "libnvrtc.so.13",
            "libnvrtc.so.12",
            "libnvrtc.so.11.2",
            "libnvrtc.so",
        ]
    }
}

/// Where to look for each name: the loader's own search path first, then
/// the toolkit's library folder under `CUDA_PATH`/`CUDA_HOME`, then the
/// default install location.
fn candidates() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = ["CUDA_PATH", "CUDA_HOME"]
        .iter()
        .filter_map(|key| std::env::var_os(key).map(PathBuf::from))
        .collect();
    if cfg!(unix) {
        roots.push(PathBuf::from("/usr/local/cuda"));
    }
    let folders = if cfg!(windows) {
        &["bin", "bin/x64"][..]
    } else {
        &["lib64", "lib"][..]
    };
    let mut paths = Vec::new();
    for name in library_names() {
        paths.push(PathBuf::from(name));
        for root in &roots {
            for folder in folders {
                paths.push(root.join(folder).join(name));
            }
        }
    }
    paths
}

impl Nvrtc {
    fn open() -> Result<Self, String> {
        let tried = candidates();
        for path in &tried {
            // SAFETY: opening a library runs its initialisers. NVRTC's are
            // the vendor's own and take no input from this process.
            let Ok(library) = (unsafe { libloading::Library::new(path) }) else {
                continue;
            };
            if let Some(nvrtc) = Self::resolve(library, path.display().to_string()) {
                return Ok(nvrtc);
            }
        }
        Err(format!(
            "no NVRTC library found (tried {})",
            library_names().join(", ")
        ))
    }

    /// Every entry point from `library`, or `None` when one is missing.
    fn resolve(library: libloading::Library, name: String) -> Option<Self> {
        // SAFETY: each symbol is read at the type NVRTC's header declares
        // for it, and every release since CUDA 11 declares the same one.
        unsafe {
            Some(Self {
                create: *library.get(b"nvrtcCreateProgram\0").ok()?,
                compile: *library.get(b"nvrtcCompileProgram\0").ok()?,
                ptx_size: *library.get(b"nvrtcGetPTXSize\0").ok()?,
                ptx: *library.get(b"nvrtcGetPTX\0").ok()?,
                log_size: *library.get(b"nvrtcGetProgramLogSize\0").ok()?,
                log: *library.get(b"nvrtcGetProgramLog\0").ok()?,
                destroy: *library.get(b"nvrtcDestroyProgram\0").ok()?,
                version: *library.get(b"nvrtcVersion\0").ok()?,
                name,
                _library: library,
            })
        }
    }

    /// The text `size` and `text` read off `program`, without its NUL.
    ///
    /// # Safety
    ///
    /// `program` is a live program of this library, and `size`/`text` a
    /// matching pair of its getters.
    unsafe fn text(&self, program: Program, size: GetSize, text: GetText) -> Option<String> {
        let mut len = 0usize;
        // SAFETY: per this function's contract.
        if unsafe { size(program, &mut len) } != 0 {
            return None;
        }
        let mut buffer = vec![0u8; len.max(1)];
        // SAFETY: the buffer holds the `len` bytes NVRTC said it writes.
        if unsafe { text(program, buffer.as_mut_ptr().cast()) } != 0 {
            return None;
        }
        let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
        buffer.truncate(end);
        Some(String::from_utf8_lossy(&buffer).into_owned())
    }

    fn compile(&self, source: &str) -> Result<String, String> {
        let source = CString::new(source).map_err(|_| "kernel source holds a NUL".to_string())?;
        let mut program: Program = std::ptr::null_mut();
        // SAFETY: the source and name outlive the call, and no headers are
        // passed, so their two arrays may be null.
        let created = unsafe {
            (self.create)(
                &mut program,
                source.as_ptr(),
                c"orangu.cu".as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if created != 0 || program.is_null() {
            return Err(format!("nvrtcCreateProgram failed ({created})"));
        }
        // SAFETY: `program` was just created and is destroyed below, after
        // its last use.
        let compiled = unsafe { (self.compile)(program, 0, std::ptr::null()) };
        let result = if compiled == 0 {
            // SAFETY: a live program, with the PTX getter pair.
            unsafe { self.text(program, self.ptx_size, self.ptx) }
                .ok_or_else(|| "nvrtcGetPTX failed".to_string())
        } else {
            // SAFETY: a live program, with the log getter pair.
            let log = unsafe { self.text(program, self.log_size, self.log) }.unwrap_or_default();
            Err(format!("NVRTC refused the kernel ({compiled}):\n{log}"))
        };
        // SAFETY: the program is not used again.
        unsafe { (self.destroy)(&mut program) };
        result
    }
}

fn library() -> Result<&'static Nvrtc, String> {
    static NVRTC: OnceLock<Result<Nvrtc, String>> = OnceLock::new();
    NVRTC
        .get_or_init(Nvrtc::open)
        .as_ref()
        .map_err(Clone::clone)
}

/// `source`, CUDA C, compiled to PTX.
pub fn compile_ptx(source: &str) -> Result<String, String> {
    library()?.compile(source)
}

/// The NVRTC version that was found, and the file it was opened from.
pub fn version() -> Result<((i32, i32), &'static str), String> {
    let nvrtc = library()?;
    let (mut major, mut minor) = (0, 0);
    // SAFETY: writes two integers.
    let status = unsafe { (nvrtc.version)(&mut major, &mut minor) };
    if status != 0 {
        return Err(format!("nvrtcVersion failed ({status})"));
    }
    Ok(((major, minor), nvrtc.name.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every name is tried bare first, so the loader's own search path wins
    /// over the fallbacks.
    #[test]
    fn bare_names_come_before_folders() {
        let names = library_names();
        let paths = candidates();
        if let Some(first) = names.first() {
            assert_eq!(paths[0], PathBuf::from(first));
        }
    }

    /// Every CUDA kernel the backend builds, compiled through the NVRTC that
    /// is installed. Needs a CUDA toolkit but no GPU, so it is `#[ignore]`d
    /// and run by CI's CUDA job (`cargo test --lib nvrtc -- --ignored`).
    #[test]
    #[ignore = "needs a CUDA toolkit's NVRTC"]
    fn every_cuda_kernel_compiles() {
        let ((major, minor), from) = version().expect("NVRTC");
        eprintln!("NVRTC {major}.{minor} from {from}");
        let workgroup = super::super::vendor_shaders::workgroup();
        let mut failed = Vec::new();
        for &ggml_type in super::super::vendor_shaders::SUPPORTED_TYPES {
            let source = super::super::vendor_shaders::kernel_source_with(
                super::super::vendor_shaders::Dialect::Cuda,
                ggml_type,
                workgroup,
            )
            .unwrap_or_else(|| panic!("no CUDA source for ggml type {ggml_type}"));
            match compile_ptx(&source) {
                Ok(ptx) => assert!(
                    ptx.contains(super::super::vendor_shaders::KERNEL_NAME),
                    "ggml type {ggml_type}: PTX has no `{}` entry",
                    super::super::vendor_shaders::KERNEL_NAME
                ),
                Err(err) => failed.push(format!("ggml type {ggml_type}: {err}")),
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n\n"));
    }
}
