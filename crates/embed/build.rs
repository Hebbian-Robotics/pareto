use std::env;
use std::fs;
use std::path::PathBuf;

use serde::Deserialize;

#[derive(Deserialize)]
struct SiglipModelManifest {
    repository: String,
    revision: String,
    embedding_dimension: usize,
    text_max_token_length: usize,
    text_pad_token_id: u32,
}

fn main() {
    let manifest_path = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("manifest dir"))
        .join("../../packages/pareto-siglip-model-manifest/src/pareto_siglip_model_manifest/manifest.json");
    println!("cargo:rerun-if-changed={}", manifest_path.display());

    let manifest_text = fs::read_to_string(&manifest_path).expect("read SigLIP model manifest");
    let manifest: SiglipModelManifest =
        serde_json::from_str(&manifest_text).expect("parse SigLIP model manifest");
    let generated_constants = format!(
        "pub const DEFAULT_SIGLIP_MODEL: &str = {repository:?};\n\
         pub const DEFAULT_SIGLIP_REVISION: &str = {revision:?};\n\
         pub const DEFAULT_SIGLIP_DIMENSION: usize = {embedding_dimension};\n\
         pub const DEFAULT_SIGLIP_TEXT_MAX_TOKEN_LENGTH: usize = {text_max_token_length};\n\
         pub const DEFAULT_SIGLIP_TEXT_PAD_TOKEN_ID: u32 = {text_pad_token_id};\n",
        repository = manifest.repository,
        revision = manifest.revision,
        embedding_dimension = manifest.embedding_dimension,
        text_max_token_length = manifest.text_max_token_length,
        text_pad_token_id = manifest.text_pad_token_id,
    );
    let output_path =
        PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR")).join("siglip_model_manifest.rs");
    fs::write(output_path, generated_constants).expect("write generated SigLIP constants");
}
