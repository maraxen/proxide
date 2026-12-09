fn main() {
    println!("cargo:rerun-if-changed=proto/rotlib.proto");
    println!("cargo:rerun-if-changed=proto/residue_geometry.proto");
    println!("cargo:rerun-if-env-changed=PROTOC");
    prost_build::compile_protos(
        &["proto/rotlib.proto", "proto/residue_geometry.proto"],
        &["proto/"],
    )
    .expect("failed to compile protobuf files");
}
