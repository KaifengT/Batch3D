fn main() {
    println!("cargo:rerun-if-changed=app_icon.rc");
    println!("cargo:rerun-if-changed=../icons/batch3d-windows.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile_for("app_icon.rc", ["batch3d-desktop"], embed_resource::NONE)
            .manifest_required()
            .expect("failed to embed the Batch3D application icon");
    }
}
