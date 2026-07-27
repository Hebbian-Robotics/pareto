/// Progress events emitted by [`crate::build_index`].
///
/// Serializes with an internal `"type"` tag in `snake_case` (e.g.
/// `{"type":"frames_embedded","frames_done":3,...}`) so the server can stream
/// events over SSE without re-mapping.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IndexProgress {
    /// Emitted once before any work, after config validation.
    Started {
        total_episodes: u32,
        cameras: Vec<String>,
    },
    /// Emitted when an episode's sampling/embedding begins.
    EpisodeStarted { episode_index: u32 },
    /// Emitted after each frame is embedded. `frames_total_estimate` is the
    /// pre-computed `sum(ceil(segment_duration * sample_fps))` over every
    /// selected (episode, camera) pair — an upper bound; the final
    /// `frames_done` can fall slightly short of it.
    FramesEmbedded {
        frames_done: u64,
        frames_total_estimate: u64,
    },
    /// Emitted when every camera of an episode has been indexed; `frames` is
    /// the number of frames indexed for this episode across all cameras.
    EpisodeFinished { episode_index: u32, frames: u64 },
    /// Emitted once after the manifest is written.
    Finished { frames_indexed: u64 },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_serializes_with_snake_case_type_tag() {
        let started_value = serde_json::to_value(IndexProgress::Started {
            total_episodes: 3,
            cameras: vec!["observation.images.up".to_owned()],
        })
        .unwrap();
        assert_eq!(
            started_value,
            serde_json::json!({
                "type": "started",
                "total_episodes": 3,
                "cameras": ["observation.images.up"],
            })
        );

        let frames_embedded_value = serde_json::to_value(IndexProgress::FramesEmbedded {
            frames_done: 3,
            frames_total_estimate: 51,
        })
        .unwrap();
        assert_eq!(
            frames_embedded_value,
            serde_json::json!({
                "type": "frames_embedded",
                "frames_done": 3,
                "frames_total_estimate": 51,
            })
        );

        let episode_started_value =
            serde_json::to_value(IndexProgress::EpisodeStarted { episode_index: 7 }).unwrap();
        assert_eq!(
            episode_started_value,
            serde_json::json!({ "type": "episode_started", "episode_index": 7 })
        );

        let episode_finished_value = serde_json::to_value(IndexProgress::EpisodeFinished {
            episode_index: 7,
            frames: 16,
        })
        .unwrap();
        assert_eq!(
            episode_finished_value,
            serde_json::json!({ "type": "episode_finished", "episode_index": 7, "frames": 16 })
        );

        let finished_value =
            serde_json::to_value(IndexProgress::Finished { frames_indexed: 51 }).unwrap();
        assert_eq!(
            finished_value,
            serde_json::json!({ "type": "finished", "frames_indexed": 51 })
        );
    }
}
