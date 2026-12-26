//! Retrograde tablebase generation.
mod five;
mod four;
mod generate;

pub use five::generate_five;
pub use four::generate_four;
pub use generate::generate;
pub use tablebase_probe::{Tablebase, Wdl};
