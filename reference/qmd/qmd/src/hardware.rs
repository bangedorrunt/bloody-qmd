// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

//! Hardware detection and resource estimation.

use std::process::Command;

/// Get total system memory in bytes.
///
/// Returns a fallback of 4GB if detection fails.
#[must_use]
pub fn total_memory() -> u64 {
    // Default to 4GB if detection fails
    let fallback = 4 * 1024 * 1024 * 1024;

    if cfg!(target_os = "macos") {
        Command::new("sysctl")
            .arg("-n")
            .arg("hw.memsize")
            .output()
            .ok()
            .and_then(|o| {
                let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                s.parse::<u64>().ok()
            })
            .unwrap_or(fallback)
    } else if cfg!(target_os = "linux") {
        Command::new("grep")
            .arg("MemTotal")
            .arg("/proc/meminfo")
            .output()
            .ok()
            .and_then(|o| {
                let s = String::from_utf8_lossy(&o.stdout);
                let parts: Vec<&str> = s.split_whitespace().collect();
                parts.get(1)?.parse::<u64>().ok().map(|k| k * 1024)
            })
            .unwrap_or(fallback)
    } else {
        fallback
    }
}
