#![no_std]

extern crate alloc;

#[cfg(any(feature = "aarch32", feature = "aarch64"))]
mod arm;
#[cfg(any(feature = "aarch64", feature = "x86"))]
mod format;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
mod label;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
#[macro_use]
mod macros;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
mod names;
mod runs;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
mod text;
pub use runs::Runs;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
pub use text::SourceLocation;

#[cfg(feature = "aarch32")]
pub mod aarch32;
#[cfg(feature = "aarch64")]
pub mod aarch64;
#[cfg(feature = "x86")]
pub mod x86;
