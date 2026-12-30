mod native {
    include!("../build.rs");
    pub fn configure() {
        main();
    }
}
fn main() {
    native::configure();
    tauri_build::build();
}
