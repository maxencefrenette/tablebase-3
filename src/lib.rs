//! Retrograde tablebase generation.
mod four;
mod generate;

pub use four::generate_four;
pub use generate::generate;
pub use tablebase_probe::{Tablebase, Wdl};
