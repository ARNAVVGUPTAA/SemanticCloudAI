//! OS-specific locations and optional native tool discovery.
use anyhow::{bail, Context, Result};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

pub fn data_dir() -> Result<PathBuf> {
    if let Some(p) = env::var_os("SC_DATA_DIR") {
        return absolute(Path::new(&p));
    }
    let home = env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let path = if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| home.map(|h| h.join("AppData/Local")))
            .map(|p| p.join("SemanticCloud"))
    } else if cfg!(target_os = "macos") {
        home.map(|h| h.join("Library/Application Support/SemanticCloud"))
    } else {
        env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| home.map(|h| h.join(".local/share")))
            .map(|p| p.join("semantic-cloud"))
    };
    absolute(&path.context("Cannot find user data directory. Set SC_DATA_DIR.")?)
}
pub fn absolute(p: &Path) -> Result<PathBuf> {
    Ok(if p.is_absolute() {
        p.into()
    } else {
        env::current_dir()?.join(p)
    })
}
pub fn create_private_dir(path: &Path) -> Result<()> {
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}
pub fn model_dir() -> Result<PathBuf> {
    if let Some(p) = env::var_os("SC_MODEL_DIR") {
        return absolute(Path::new(&p));
    }
    let mut candidates = vec![data_dir()?.join("model")];
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join("model"));
        }
    }
    // Existing development checkouts can reuse already downloaded assets.
    candidates.push(env::current_dir()?.join("model"));
    Ok(candidates
        .iter()
        .find(|p| p.join("model.onnx").is_file() && p.join("tokenizer.json").is_file())
        .cloned()
        .unwrap_or(candidates[0].clone()))
}
pub fn tool(name: &str) -> Command {
    let key = format!("SC_{}", name.to_uppercase());
    if let Some(p) = env::var_os(&key) {
        return Command::new(p);
    }
    let file = format!("{name}{}", env::consts::EXE_SUFFIX);
    let mut dirs = Vec::new();
    if let Some(p) = env::var_os("SC_TOOLS_DIR") {
        dirs.push(PathBuf::from(p));
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(p) = exe.parent() {
            dirs.push(p.join("tools"));
        }
    }
    if cfg!(windows) {
        if let Some(p) = env::var_os("ProgramFiles") {
            dirs.push(PathBuf::from(p).join("Tesseract-OCR"));
        }
        if let Some(p) = env::var_os("ChocolateyInstall") {
            dirs.push(PathBuf::from(p).join("bin"));
        }
    }
    if cfg!(target_os = "macos") {
        dirs.extend([
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/usr/local/bin"),
        ]);
    }
    for dir in dirs {
        if dir.join(&file).is_file() {
            return Command::new(dir.join(file));
        }
    }
    Command::new(file)
}
pub fn doctor() -> Result<()> {
    println!("Data directory {}", data_dir()?.display());
    let dir = model_dir()?;
    println!("Model directory {}", dir.display());
    let mut failed = false;
    for file in ["model.onnx", "tokenizer.json"] {
        let ok = dir.join(file).is_file();
        println!(
            "{file} {}",
            if ok {
                "found"
            } else {
                "missing — run semantic-cloud setup"
            }
        );
        failed |= !ok;
    }
    for (name, arg) in [
        ("pdftotext", "-v"),
        ("pdftoppm", "-v"),
        ("tesseract", "--list-langs"),
    ] {
        match tool(name).arg(arg).output() {
            Ok(out) if out.status.success() => {
                let ok = name != "tesseract"
                    || String::from_utf8_lossy(&out.stdout)
                        .lines()
                        .chain(String::from_utf8_lossy(&out.stderr).lines())
                        .any(|s| s.trim() == "eng");
                println!(
                    "{name} {}",
                    if ok {
                        "ready"
                    } else {
                        "English OCR data missing"
                    }
                );
                failed |= !ok;
            }
            _ => {
                println!(
                    "{name} unavailable. Install it or set SC_{} to its executable path.",
                    name.to_uppercase()
                );
                failed = true;
            }
        }
    }
    if failed {
        bail!("Dependencies are missing. See RUST.md for this operating system.")
    }
    Ok(())
}

pub fn setup() -> Result<()> {
    use std::io::{Read, Write};
    let data = data_dir()?;
    create_private_dir(&data)?;
    let dest = data.join("model");
    create_private_dir(&dest)?;
    let existing = model_dir()?;
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()?;
    for (name, remote, expected) in [
        (
            "model.onnx",
            "onnx/model_quantized.onnx",
            "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
        ),
        (
            "tokenizer.json",
            "tokenizer.json",
            "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
        ),
    ] {
        let target = dest.join(name);
        if target.is_file() && crate::engine::hash(&fs::read(&target)?) == expected {
            continue;
        }
        let local = existing.join(name);
        let mut bytes = Vec::new();
        if local.is_file() {
            bytes = fs::read(local)?;
        }
        if crate::engine::hash(&bytes) != expected {
            println!("Downloading {name}");
            bytes.clear();
            client
                .get(format!(
                    "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/{remote}"
                ))
                .send()?
                .error_for_status()?
                .take(40 * 1024 * 1024)
                .read_to_end(&mut bytes)?;
        }
        anyhow::ensure!(
            crate::engine::hash(&bytes) == expected,
            "Model asset changed or download is incomplete: {name}"
        );
        let mut tmp = tempfile::NamedTempFile::new_in(&dest)?;
        tmp.write_all(&bytes)?;
        tmp.as_file().sync_all()?;
        tmp.persist(target)?;
    }
    println!("Model installed in {}", dest.display());
    doctor()
}
