use gl_generator::{Api, Fallbacks, Profile, Registry, StructGenerator};
use std::{env, fs::File, path::PathBuf};

fn main() {
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("gl.rs");
    Registry::new(Api::Gl, (4, 1), Profile::Core, Fallbacks::All, [])
        .write_bindings(StructGenerator, &mut File::create(output).unwrap())
        .unwrap();
    println!("cargo:rerun-if-changed=native/context.c");
    cc::Build::new()
        .file("native/context.c")
        .compile("batch3d_context");
    match env::var("CARGO_CFG_TARGET_OS").unwrap().as_str() {
        "windows" => {
            for lib in ["user32", "gdi32", "opengl32"] {
                println!("cargo:rustc-link-lib={lib}");
            }
        }
        "macos" => println!("cargo:rustc-link-lib=framework=OpenGL"),
        _ => {}
    }
}
