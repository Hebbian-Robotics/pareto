//! `pareto annotate` / `pareto annotations` / `pareto annotation-rm`:
//! persistent, namespaced episode annotations.
//!
//! Direct mode uses the async [`AnnotationStore`] over the index's
//! [`pareto_storage::Storage`] (one object per annotation, no shared lock);
//! proxy mode calls the server annotation API. The acting principal is `"cli"`
//! in direct mode and the `X-Pareto-Actor: cli` header in proxy mode.

use std::path::Path;

use anyhow::Context;
use pareto_index::{AnnotationKey, AnnotationStore};

use crate::args::{AnnotateArgs, AnnotationRmArgs, AnnotationsArgs};
use crate::commands::{open_index_storage, print_envelope, resolve_index_dir};
use crate::context::CliContext;
use crate::contract::{
    AnnotationData, AnnotationRemovalData, AnnotationRemovalOutcome, AnnotationsData, EnvelopeKind,
};
use crate::human::{format_annotation_line, format_annotations_table};

/// Actor recorded on every annotation written by this binary.
const CLI_ACTOR: &str = "cli";

pub(crate) async fn run_add(args: AnnotateArgs, context: &CliContext) -> anyhow::Result<()> {
    let value = parse_annotation_value(&args.value)?;
    let annotation = if let Some(client) = context.server_client()? {
        client
            .annotate(
                &args.dataset,
                args.episode,
                &args.key,
                &value,
                args.note.as_deref(),
            )
            .await?
    } else {
        let key = AnnotationKey::parse(&args.key)?;
        let store = open_store(&args.dataset, args.index_dir.as_deref()).await?;
        store
            .add(CLI_ACTOR, args.episode, key, value, args.note.clone())
            .await
            .context("adding the annotation")?
            .into()
    };

    if args.json {
        print_envelope(EnvelopeKind::Annotation, &annotation)?;
    } else {
        print!("{}", format_annotation_line(&annotation));
    }
    Ok(())
}

pub(crate) async fn run_list(args: AnnotationsArgs, context: &CliContext) -> anyhow::Result<()> {
    let annotations = if let Some(client) = context.server_client()? {
        client
            .list_annotations(&args.dataset, args.episode, args.key_prefix.as_deref())
            .await?
    } else {
        let store = open_store(&args.dataset, args.index_dir.as_deref()).await?;
        store
            .list(args.episode, args.key_prefix.as_deref())
            .await
            .context("listing annotations")?
            .into_iter()
            .map(AnnotationData::from)
            .collect()
    };

    if args.json {
        print_envelope(EnvelopeKind::Annotations, &AnnotationsData { annotations })?;
    } else {
        print!("{}", format_annotations_table(&annotations));
    }
    Ok(())
}

pub(crate) async fn run_remove(args: AnnotationRmArgs, context: &CliContext) -> anyhow::Result<()> {
    let removal = if let Some(client) = context.server_client()? {
        client
            .remove_annotation(&args.dataset, &args.annotation_id)
            .await?
    } else {
        let store = open_store(&args.dataset, args.index_dir.as_deref()).await?;
        let outcome = store
            .remove(&args.annotation_id)
            .await
            .context("removing the annotation")?;
        AnnotationRemovalData {
            id: args.annotation_id.clone(),
            outcome: outcome.into(),
        }
    };

    if args.json {
        print_envelope(EnvelopeKind::AnnotationRemoval, &removal)?;
    } else {
        match removal.outcome {
            AnnotationRemovalOutcome::Removed => println!("removed {}", removal.id),
            AnnotationRemovalOutcome::NotFound => {
                println!(
                    "no live annotation with id {} (nothing removed)",
                    removal.id
                );
            }
        }
    }
    Ok(())
}

/// Parses the `--value` argument: valid JSON scalars are stored as their JSON
/// type (`true`, `3.5`, `"quoted"`), anything that is not valid JSON becomes
/// a plain string, and explicit non-scalar JSON is rejected with the store's
/// own rule spelled out.
pub(crate) fn parse_annotation_value(raw_value: &str) -> anyhow::Result<serde_json::Value> {
    match serde_json::from_str::<serde_json::Value>(raw_value) {
        Ok(
            parsed @ (serde_json::Value::String(_)
            | serde_json::Value::Number(_)
            | serde_json::Value::Bool(_)),
        ) => Ok(parsed),
        Ok(non_scalar) => anyhow::bail!(
            "annotation values must be JSON scalars (string, number, or bool); \
             got the JSON {kind} {non_scalar}",
            kind = match non_scalar {
                serde_json::Value::Null => "null",
                serde_json::Value::Array(_) => "array",
                _ => "object",
            },
        ),
        Err(_) => Ok(serde_json::Value::String(raw_value.to_owned())),
    }
}

async fn open_store(dataset: &str, index_dir: Option<&Path>) -> anyhow::Result<AnnotationStore> {
    let index_location = resolve_index_dir(Path::new(dataset), index_dir);
    let storage = open_index_storage(&index_location)?;
    AnnotationStore::open(storage).await.with_context(|| {
        format!(
            "opening the annotation store at {}",
            index_location.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_scalars_keep_their_json_type() {
        assert_eq!(
            parse_annotation_value("true").expect("bool parses"),
            serde_json::json!(true)
        );
        assert_eq!(
            parse_annotation_value("3.5").expect("number parses"),
            serde_json::json!(3.5)
        );
        assert_eq!(
            parse_annotation_value("-7").expect("integer parses"),
            serde_json::json!(-7)
        );
        assert_eq!(
            parse_annotation_value("\"quoted\"").expect("string parses"),
            serde_json::json!("quoted")
        );
    }

    #[test]
    fn non_json_text_falls_back_to_a_plain_string() {
        assert_eq!(
            parse_annotation_value("gripper occluded").expect("plain text is a string"),
            serde_json::json!("gripper occluded")
        );
        assert_eq!(
            parse_annotation_value("0.5.1").expect("non-JSON numeric-ish text is a string"),
            serde_json::json!("0.5.1")
        );
    }

    #[test]
    fn explicit_non_scalar_json_is_rejected() {
        for non_scalar in ["null", "[1, 2]", "{\"nested\": true}"] {
            let rejection =
                parse_annotation_value(non_scalar).expect_err("non-scalars must be rejected");
            assert!(
                rejection.to_string().contains("JSON scalars"),
                "unhelpful error for {non_scalar:?}: {rejection}"
            );
        }
    }
}
