//! Retrograde tablebase generation.
pub mod config;
mod generate;

pub use generate::{Codec, Target, generate, generate_family, generate_five, generate_four};
pub use tablebase_probe::{Tablebase, Wdl};
