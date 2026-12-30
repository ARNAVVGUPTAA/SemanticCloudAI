fn main() {
    println!("cargo:rerun-if-env-changed=ORT_LIB_LOCATION");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
    if os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
    if os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
    }
    // ort copies its downloaded runtime. Also support an explicitly supplied runtime.
    if let Ok(source) = std::env::var("ORT_LIB_LOCATION") {
        let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        let profile = std::env::var("PROFILE").unwrap();
        let dest = out
            .ancestors()
            .find(|p| p.file_name().is_some_and(|s| s == profile.as_str()))
            .expect("Cargo profile directory");
        for dir in [
            std::path::PathBuf::from(&source),
            std::path::PathBuf::from(&source).join("lib"),
        ] {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for item in entries.flatten() {
                    let name = item.file_name();
                    let text = name.to_string_lossy();
                    if text.contains("onnxruntime")
                        && (text.contains(".so")
                            || text.ends_with(".dylib")
                            || text.ends_with(".dll"))
                    {
                        std::fs::copy(item.path(), dest.join(name))
                            .expect("Copy ONNX runtime beside executable");
                    }
                }
            }
        }
    }
}
