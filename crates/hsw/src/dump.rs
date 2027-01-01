//! With `HSW_DUMP` set to a folder, what the driver builds is written there:
//! each shader's SPIR-V and IR, each kernel and each batch, numbered in the order
//! they happened. The files hold the application's data, so nothing is written
//! unless asked for, and then costs nothing.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

fn folder() -> Option<&'static Path> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    let found = FOLDER.get_or_init(|| {
        let folder = PathBuf::from(std::env::var_os("HSW_DUMP")?);
        match std::fs::create_dir_all(&folder) {
            Ok(()) => Some(folder),
            Err(e) => {
                eprintln!("hsw-umd: cannot dump to {}: {e}", folder.display());
                None
            }
        }
    });
    found.as_deref()
}

/// Writes `<process>-<number>-<name>`. `contents` is only made when dumping.
pub(crate) fn write(name: &str, contents: impl FnOnce() -> Vec<u8>) {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let Some(folder) = folder() else {
        return;
    };
    let number = NEXT.fetch_add(1, Ordering::Relaxed);
    let file = format!("{}-{number:05}-{name}", std::process::id());
    if let Err(e) = std::fs::write(folder.join(file), contents()) {
        eprintln!("hsw-umd: cannot dump: {e}");
    }
}

pub(crate) fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
