//! Native Rust port of ztools subsystems: Twitter summarizer and Weekend planner.

pub mod autoswitch;
pub mod deps;
pub mod embeddings;
pub mod eval;
pub mod image_renamer;
pub mod kernel;
pub mod llm;
pub mod model_eval;
pub mod model_health;
pub mod on_device;
pub mod refcheck;
pub mod rename;
pub mod residency;
pub mod scout;
pub mod select;
pub mod settings;
pub mod status;
pub mod store;
pub mod store_corpus;
pub mod twitter;
pub mod twitter_status;
pub mod weekend;
pub mod weekend_cache;

#[cfg(test)]
mod model_health_tests;

#[cfg(test)]
mod gpu_lock_callers_tests;
#[cfg(all(test, target_os = "macos"))]
mod kernel_tests;

use std::io::{IsTerminal, Write};
use std::process::{Command, Stdio};

/// Print formatted markdown to stdout, using `bat` for rich terminal rendering.
///
/// In a terminal a missing `bat` is installed (the `deps` table's row); into
/// a pipe it is only used when already present, so a scheduled run never
/// stops to install a cosmetic renderer. Without it the text prints plain.
pub fn print_formatted_markdown(content: &str) {
    let bat = if std::io::stdout().is_terminal() {
        deps::ensure_system("bat")
            .location()
            .map(std::path::PathBuf::from)
    } else {
        deps::on_path("bat")
    };
    if let Some(bat) = bat
        && let Ok(mut child) = Command::new(bat)
            .args(["-l", "md", "--color", "always", "--style", "plain"])
            .stdin(Stdio::piped())
            .spawn()
        && let Some(mut stdin) = child.stdin.take()
        && stdin.write_all(content.as_bytes()).is_ok()
    {
        drop(stdin);
        if child.wait().is_ok() {
            return;
        }
    }
    print!("{content}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn print_formatted_markdown_does_not_panic() {
        // The function should not panic regardless of whether `bat` is present.
        print_formatted_markdown("# Hello world\n");
        print_formatted_markdown("");
    }
}
