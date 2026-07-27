//! HTTP boundary for the required Python HDBSCAN episode-ordering service.

use std::collections::HashMap;
use std::time::Duration;

use anyhow::Context as _;
use serde::Serialize;
use pareto_http_client_utils::{HttpServiceBaseUrl, summarize_error_response_body};

use crate::ordering::{ORDERING_K_NEIGHBORS, OrderingSidecar};

const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const HTTP_REQUEST_TIMEOUT: Duration = Duration::from_mins(10);

#[derive(Debug, Serialize)]
struct ClusterRequest<'uri> {
    index_uri: &'uri str,
    /// Per-episode task label (keyed by `episode_index`) so the service can scope
    /// clustering within tasks. Omitted for single-task datasets, where the
    /// service clusters the whole build together.
    #[serde(skip_serializing_if = "HashMap::is_empty")]
    episode_tasks: &'uri HashMap<i64, String>,
}

pub(crate) async fn request_clustered_episode_ordering(
    service_base_url: &str,
    index_uri: &str,
    expected_episode_indices: &[i64],
    task_by_episode: &HashMap<i64, String>,
) -> anyhow::Result<OrderingSidecar> {
    let cluster_endpoint_url = cluster_endpoint_url(service_base_url)?;
    let http_client = reqwest::Client::builder()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .timeout(HTTP_REQUEST_TIMEOUT)
        .build()
        .context("cluster service HTTP transport error")?;
    let response = http_client
        .post(cluster_endpoint_url)
        .json(&ClusterRequest {
            index_uri,
            episode_tasks: task_by_episode,
        })
        .send()
        .await
        .context("cluster service HTTP transport error")?;
    let status = response.status();
    let response_body = response
        .text()
        .await
        .context("cluster service HTTP transport error")?;
    if !status.is_success() {
        anyhow::bail!(
            "cluster service returned HTTP {}: {}",
            status.as_u16(),
            summarize_error_response_body(&response_body),
        );
    }

    let ordering_sidecar: OrderingSidecar =
        serde_json::from_str(&response_body).context("cluster service returned invalid JSON")?;
    validate_ordering_sidecar(&ordering_sidecar, expected_episode_indices)?;
    Ok(ordering_sidecar)
}

fn cluster_endpoint_url(service_base_url: &str) -> anyhow::Result<String> {
    let base_url =
        HttpServiceBaseUrl::parse(service_base_url).context("invalid cluster service URL")?;
    Ok(base_url.endpoint_url("cluster").to_string())
}

fn validate_ordering_sidecar(
    ordering_sidecar: &OrderingSidecar,
    expected_episode_indices: &[i64],
) -> anyhow::Result<()> {
    let expected_episode_count = u32::try_from(expected_episode_indices.len()).map_err(|_| {
        invalid_ordering("the expected episode count exceeds the sidecar's u32 contract")
    })?;
    if ordering_sidecar.episode_count != expected_episode_count
        || ordering_sidecar.episodes.len() != expected_episode_indices.len()
    {
        return Err(invalid_ordering(format!(
            "episode_count={}, episodes.len()={}, expected={expected_episode_count}",
            ordering_sidecar.episode_count,
            ordering_sidecar.episodes.len(),
        )));
    }

    let mut expected_indices = expected_episode_indices.to_vec();
    expected_indices.sort_unstable();
    let mut returned_indices = ordering_sidecar
        .episodes
        .iter()
        .map(|episode| episode.episode_index)
        .collect::<Vec<_>>();
    returned_indices.sort_unstable();
    if returned_indices != expected_indices {
        return Err(invalid_ordering(
            "episode indices do not match the active index build",
        ));
    }

    for (expected_order_index, episode_order) in ordering_sidecar.episodes.iter().enumerate() {
        let expected_order_index = u32::try_from(expected_order_index)
            .map_err(|_| invalid_ordering("order_index exceeds u32"))?;
        if episode_order.order_index != expected_order_index {
            return Err(invalid_ordering(format!(
                "episodes are not sorted into a dense order: found {} at position {expected_order_index}",
                episode_order.order_index,
            )));
        }
        if !episode_order.mean_knn_distance.is_finite() {
            return Err(invalid_ordering(format!(
                "episode {} has a non-finite mean_knn_distance",
                episode_order.episode_index,
            )));
        }
    }

    validate_hdbscan_sidecar(ordering_sidecar)
}

fn validate_hdbscan_sidecar(ordering_sidecar: &OrderingSidecar) -> anyhow::Result<()> {
    if ordering_sidecar.k_neighbors != u32::try_from(ORDERING_K_NEIGHBORS).unwrap_or(u32::MAX) {
        return Err(invalid_ordering("unexpected k_neighbors for hdbscan_v1"));
    }
    let cluster_histogram = ordering_sidecar
        .cluster_histogram
        .as_ref()
        .ok_or_else(|| invalid_ordering("hdbscan_v1 is missing cluster_histogram"))?;
    if cluster_histogram.is_empty()
        || cluster_histogram
            .windows(2)
            .any(|adjacent_sizes| adjacent_sizes[0] < adjacent_sizes[1])
    {
        return Err(invalid_ordering(
            "hdbscan_v1 cluster_histogram must be non-empty and descending",
        ));
    }
    let noise_fraction = ordering_sidecar
        .noise_fraction
        .ok_or_else(|| invalid_ordering("hdbscan_v1 is missing noise_fraction"))?;
    if !noise_fraction.is_finite() || !(0.0..=1.0).contains(&noise_fraction) {
        return Err(invalid_ordering(
            "hdbscan_v1 noise_fraction must be finite and between zero and one",
        ));
    }

    let mut cluster_sizes_by_id: HashMap<i32, u32> = HashMap::new();
    let mut noise_episode_count = 0_u32;
    for episode_order in &ordering_sidecar.episodes {
        let cluster_id = episode_order.cluster_id.ok_or_else(|| {
            invalid_ordering(format!(
                "episode {} is missing cluster_id",
                episode_order.episode_index,
            ))
        })?;
        let distance_to_midpoint = episode_order.dist_to_midpoint.ok_or_else(|| {
            invalid_ordering(format!(
                "episode {} is missing dist_to_midpoint",
                episode_order.episode_index,
            ))
        })?;
        if !distance_to_midpoint.is_finite() {
            return Err(invalid_ordering(format!(
                "episode {} has a non-finite dist_to_midpoint",
                episode_order.episode_index,
            )));
        }
        match cluster_id {
            -1 => noise_episode_count = noise_episode_count.saturating_add(1),
            0.. => {
                let cluster_size = cluster_sizes_by_id.entry(cluster_id).or_default();
                *cluster_size = cluster_size.saturating_add(1);
            }
            _ => {
                return Err(invalid_ordering(format!(
                    "episode {} has invalid cluster_id {cluster_id}",
                    episode_order.episode_index,
                )));
            }
        }
    }

    let mut computed_cluster_histogram = cluster_sizes_by_id.into_values().collect::<Vec<_>>();
    computed_cluster_histogram.sort_unstable_by(|left, right| right.cmp(left));
    if &computed_cluster_histogram != cluster_histogram {
        return Err(invalid_ordering(
            "cluster_histogram does not match per-episode cluster labels",
        ));
    }
    #[allow(clippy::cast_precision_loss)]
    let computed_noise_fraction =
        noise_episode_count as f32 / ordering_sidecar.episode_count as f32;
    if (computed_noise_fraction - noise_fraction).abs() > 1.0e-6 {
        return Err(invalid_ordering(
            "noise_fraction does not match per-episode cluster labels",
        ));
    }
    // Degeneracy POLICY (what counts as too much noise, whether a dominant
    // cluster is acceptable) is owned by the ordering service alone —
    // pareto-episode-ordering enforces its per-group bar and rescue
    // mechanisms (services/gpu-decode/packages/pareto-episode-ordering).
    // This validator checks only that the sidecar is structurally
    // self-consistent, avoiding a second policy threshold that could drift
    // from the ordering service.
    Ok(())
}

fn invalid_ordering(detail: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("cluster service returned an invalid ordering: {detail}")
}

#[cfg(test)]
mod tests {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::ordering::{EpisodeOrder, OrderingMethod};

    fn valid_hdbscan_sidecar() -> OrderingSidecar {
        OrderingSidecar {
            method: OrderingMethod::HdbscanV1,
            k_neighbors: 32,
            episode_count: 3,
            cluster_histogram: Some(vec![1, 1]),
            noise_fraction: Some(1.0 / 3.0),
            episodes: vec![
                EpisodeOrder {
                    episode_index: 8,
                    order_index: 0,
                    mean_knn_distance: 0.1,
                    cluster_id: Some(5),
                    dist_to_midpoint: Some(0.01),
                },
                EpisodeOrder {
                    episode_index: 13,
                    order_index: 1,
                    mean_knn_distance: 0.2,
                    cluster_id: Some(4),
                    dist_to_midpoint: Some(0.02),
                },
                EpisodeOrder {
                    episode_index: 21,
                    order_index: 2,
                    mean_knn_distance: 0.8,
                    cluster_id: Some(-1),
                    dist_to_midpoint: Some(0.7),
                },
            ],
        }
    }

    #[test]
    fn validates_the_existing_hdbscan_sidecar_contract() {
        validate_ordering_sidecar(&valid_hdbscan_sidecar(), &[8, 13, 21])
            .expect("valid HDBSCAN ordering");
    }

    #[test]
    fn rejects_cluster_summaries_that_disagree_with_episode_labels() {
        let mut invalid_sidecar = valid_hdbscan_sidecar();
        invalid_sidecar.cluster_histogram = Some(vec![3]);

        let validation_error = validate_ordering_sidecar(&invalid_sidecar, &[8, 13, 21])
            .expect_err("inconsistent cluster histogram must fail validation");

        assert!(validation_error.to_string().contains("cluster_histogram"));
    }

    /// Degeneracy policy belongs to the ordering service, not this client: a
    /// structurally consistent sidecar passes here even when noisy (the
    /// service's own per-group bar and rescue mechanisms already ran). A
    /// stricter Rust-side re-check would duplicate and potentially drift from
    /// the service's policy.
    #[test]
    fn noisy_but_consistent_hdbscan_results_pass_structural_validation() {
        let mut noisy_sidecar = valid_hdbscan_sidecar();
        noisy_sidecar.episodes[1].cluster_id = Some(-1);
        noisy_sidecar.episodes[2].cluster_id = Some(-1);
        noisy_sidecar.cluster_histogram = Some(vec![1]);
        noisy_sidecar.noise_fraction = Some(2.0 / 3.0);

        validate_ordering_sidecar(&noisy_sidecar, &[8, 13, 21])
            .expect("noisy-but-consistent ordering is the service's call, not the client's");
    }

    #[test]
    fn cluster_request_includes_task_labels_only_when_present() {
        let no_tasks = std::collections::HashMap::new();
        assert_eq!(
            serde_json::to_value(ClusterRequest {
                index_uri: "gs://x",
                episode_tasks: &no_tasks,
            })
            .expect("serialize empty-task request"),
            serde_json::json!({ "index_uri": "gs://x" }),
        );

        let tasks =
            std::collections::HashMap::from([(0_i64, "fold".to_owned()), (1, "stack".to_owned())]);
        let with_tasks = serde_json::to_value(ClusterRequest {
            index_uri: "gs://x",
            episode_tasks: &tasks,
        })
        .expect("serialize task-scoped request");
        assert_eq!(with_tasks["index_uri"], "gs://x");
        assert_eq!(with_tasks["episode_tasks"]["0"], "fold");
        assert_eq!(with_tasks["episode_tasks"]["1"], "stack");
    }

    #[test]
    fn builds_the_cluster_endpoint_from_a_normalized_base_url() {
        assert_eq!(
            cluster_endpoint_url(" http://127.0.0.1:8010/ ").expect("valid base URL"),
            "http://127.0.0.1:8010/cluster"
        );
        assert!(cluster_endpoint_url("gs://bucket/service").is_err());
    }

    #[tokio::test]
    async fn posts_the_active_build_uri_and_accepts_a_valid_ordering() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/cluster"))
            .respond_with(ResponseTemplate::new(200).set_body_json(valid_hdbscan_sidecar()))
            .mount(&mock_server)
            .await;

        let ordering_sidecar = request_clustered_episode_ordering(
            &mock_server.uri(),
            "gs://fixture/indexes/demo/builds/live",
            &[8, 13, 21],
            &std::collections::HashMap::new(),
        )
        .await
        .expect("valid cluster response");
        assert_eq!(ordering_sidecar.method, OrderingMethod::HdbscanV1);

        let recorded_requests = mock_server
            .received_requests()
            .await
            .expect("wiremock request recording is enabled");
        assert_eq!(recorded_requests.len(), 1);
        assert_eq!(recorded_requests[0].method, "POST");
        assert_eq!(recorded_requests[0].url.path(), "/cluster");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&recorded_requests[0].body)
                .expect("request JSON"),
            serde_json::json!({
                "index_uri": "gs://fixture/indexes/demo/builds/live",
            })
        );
    }
}
