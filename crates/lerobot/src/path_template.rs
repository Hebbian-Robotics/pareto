use crate::error::LerobotError;

/// Renders a `LeRobot` v3 python-format path template such as
/// `videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4`.
///
/// Supported placeholders are `{video_key}`, `{chunk_index}`, and
/// `{file_index}`, each optionally with a zero-pad format spec like `:03d`.
pub(crate) fn render_path_template(
    template: &str,
    video_key: Option<&str>,
    chunk_index: u32,
    file_index: u32,
) -> Result<String, LerobotError> {
    let mut rendered = String::with_capacity(template.len());
    let mut remaining = template;

    while let Some(open_position) = remaining.find('{') {
        rendered.push_str(&remaining[..open_position]);
        let after_open = &remaining[open_position + 1..];
        let Some(close_position) = after_open.find('}') else {
            return Err(LerobotError::InconsistentMetadata {
                detail: format!("unclosed placeholder in path template {template:?}"),
            });
        };
        let placeholder = &after_open[..close_position];
        let (name, format_spec) = match placeholder.split_once(':') {
            Some((name, format_spec)) => (name, Some(format_spec)),
            None => (placeholder, None),
        };
        let substitution = match name {
            "video_key" => video_key
                .ok_or_else(|| LerobotError::InconsistentMetadata {
                    detail: format!(
                        "path template {template:?} requires a video key but none applies here"
                    ),
                })?
                .to_owned(),
            "chunk_index" => render_index_placeholder(chunk_index, format_spec, template)?,
            "file_index" => render_index_placeholder(file_index, format_spec, template)?,
            unknown_name => {
                return Err(LerobotError::InconsistentMetadata {
                    detail: format!(
                        "unsupported placeholder {{{unknown_name}}} in path template {template:?}"
                    ),
                });
            }
        };
        rendered.push_str(&substitution);
        remaining = &after_open[close_position + 1..];
    }

    rendered.push_str(remaining);
    Ok(rendered)
}

fn render_index_placeholder(
    value: u32,
    format_spec: Option<&str>,
    template: &str,
) -> Result<String, LerobotError> {
    match format_spec {
        None | Some("d") => Ok(value.to_string()),
        Some(spec) if spec.starts_with('0') && spec.ends_with('d') && spec.len() > 2 => {
            let width: usize = spec[1..spec.len() - 1].parse().map_err(|_| {
                LerobotError::InconsistentMetadata {
                    detail: format!(
                        "unsupported format spec {spec:?} in path template {template:?}"
                    ),
                }
            })?;
            Ok(format!("{value:0width$}"))
        }
        Some(unsupported_spec) => Err(LerobotError::InconsistentMetadata {
            detail: format!(
                "unsupported format spec {unsupported_spec:?} in path template {template:?}"
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_data_path_template() {
        let rendered = render_path_template(
            "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            None,
            0,
            0,
        )
        .unwrap();
        assert_eq!(rendered, "data/chunk-000/file-000.parquet");
    }

    #[test]
    fn renders_video_path_template_with_key() {
        let rendered = render_path_template(
            "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            Some("observation.images.up"),
            12,
            3,
        )
        .unwrap();
        assert_eq!(
            rendered,
            "videos/observation.images.up/chunk-012/file-003.mp4"
        );
    }

    #[test]
    fn index_wider_than_pad_is_not_truncated() {
        let rendered = render_path_template("chunk-{chunk_index:03d}", None, 12345, 0).unwrap();
        assert_eq!(rendered, "chunk-12345");
    }

    #[test]
    fn unpadded_placeholder_is_supported() {
        let rendered = render_path_template("file-{file_index}", None, 0, 7).unwrap();
        assert_eq!(rendered, "file-7");
    }

    #[test]
    fn unknown_placeholder_is_rejected() {
        let error =
            render_path_template("data/{episode_index:06d}.parquet", None, 0, 0).unwrap_err();
        assert!(matches!(error, LerobotError::InconsistentMetadata { .. }));
    }

    #[test]
    fn video_key_placeholder_without_key_is_rejected() {
        let error = render_path_template("videos/{video_key}/f.mp4", None, 0, 0).unwrap_err();
        assert!(matches!(error, LerobotError::InconsistentMetadata { .. }));
    }

    #[test]
    fn unclosed_placeholder_is_rejected() {
        let error = render_path_template("data/{chunk_index", None, 0, 0).unwrap_err();
        assert!(matches!(error, LerobotError::InconsistentMetadata { .. }));
    }

    #[test]
    fn unsupported_format_spec_is_rejected() {
        let error = render_path_template("data/{chunk_index:.2f}", None, 0, 0).unwrap_err();
        assert!(matches!(error, LerobotError::InconsistentMetadata { .. }));
    }
}
