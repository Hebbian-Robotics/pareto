//! Retry helper for the HTTP-backed SigLIP embedding client.
//!
//! The retry loop, exponential backoff, jitter, and attempt bound are delegated
//! to the `backon` crate. What is genuinely ours — and the only retry logic we
//! unit-test — is parsing the HTTP `Retry-After` header at the service boundary
//! and folding it into backon's `.adjust` hook.

use std::time::Duration;

/// Parses a delta-seconds `Retry-After` response header into a delay. The rarer
/// HTTP-date form (and any malformed or negative value) yields `None`, leaving
/// the caller on its normal exponential-backoff schedule.
pub(crate) fn parse_retry_after_header(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw_header_value = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    let delay_seconds = raw_header_value.trim().parse::<u64>().ok()?;
    Some(Duration::from_secs(delay_seconds))
}

/// backon `.adjust` hook. Given the error's server `Retry-After` and the
/// backoff delay backon scheduled (`None` once the attempt bound is reached),
/// returns the delay to actually wait before the next attempt — or `None` to
/// stop. A server-dictated delay wins, bounded by `max_honored_retry_after` so
/// a broken/hostile header cannot park the pipeline; exhaustion (`None` in)
/// always stops (`None` out) regardless of any header.
pub(crate) fn adjust_retry_delay_for_server_hint(
    server_retry_after: Option<Duration>,
    scheduled_backoff_delay: Option<Duration>,
    max_honored_retry_after: Duration,
) -> Option<Duration> {
    scheduled_backoff_delay.map(|backoff_delay| match server_retry_after {
        Some(server_requested_delay) => server_requested_delay.min(max_honored_retry_after),
        None => backoff_delay,
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use reqwest::header::{HeaderMap, HeaderValue, RETRY_AFTER};

    use super::{adjust_retry_delay_for_server_hint, parse_retry_after_header};

    const CAP: Duration = Duration::from_mins(1);

    fn headers_with_retry_after(raw_value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            RETRY_AFTER,
            HeaderValue::from_str(raw_value).expect("test header value is valid ASCII"),
        );
        headers
    }

    #[test]
    fn delta_seconds_value_is_parsed() {
        assert_eq!(
            parse_retry_after_header(&headers_with_retry_after("5")),
            Some(Duration::from_secs(5))
        );
    }

    #[test]
    fn surrounding_whitespace_is_tolerated() {
        assert_eq!(
            parse_retry_after_header(&headers_with_retry_after("  12 ")),
            Some(Duration::from_secs(12))
        );
    }

    #[test]
    fn zero_seconds_is_an_immediate_retry() {
        assert_eq!(
            parse_retry_after_header(&headers_with_retry_after("0")),
            Some(Duration::ZERO)
        );
    }

    #[test]
    fn missing_header_yields_none() {
        assert_eq!(parse_retry_after_header(&HeaderMap::new()), None);
    }

    #[test]
    fn http_date_form_is_not_honored_and_falls_back_to_none() {
        // The HTTP-date form is valid per the spec but we deliberately do not
        // honor it; the caller falls back to its exponential backoff instead.
        assert_eq!(
            parse_retry_after_header(&headers_with_retry_after("Wed, 21 Oct 2025 07:28:00 GMT")),
            None
        );
    }

    #[test]
    fn negative_or_garbage_values_yield_none() {
        assert_eq!(
            parse_retry_after_header(&headers_with_retry_after("-3")),
            None
        );
        assert_eq!(
            parse_retry_after_header(&headers_with_retry_after("soon")),
            None
        );
    }

    #[test]
    fn adjust_uses_the_backoff_delay_when_no_server_hint() {
        assert_eq!(
            adjust_retry_delay_for_server_hint(None, Some(Duration::from_secs(2)), CAP),
            Some(Duration::from_secs(2))
        );
    }

    #[test]
    fn adjust_prefers_a_server_hint_over_the_backoff_delay() {
        assert_eq!(
            adjust_retry_delay_for_server_hint(
                Some(Duration::from_secs(5)),
                Some(Duration::from_millis(500)),
                CAP
            ),
            Some(Duration::from_secs(5))
        );
    }

    #[test]
    fn adjust_bounds_a_server_hint_to_the_cap() {
        assert_eq!(
            adjust_retry_delay_for_server_hint(
                Some(Duration::from_hours(1)),
                Some(Duration::from_secs(1)),
                CAP
            ),
            Some(CAP)
        );
    }

    #[test]
    fn adjust_stops_when_backoff_is_exhausted_even_with_a_server_hint() {
        // `None` scheduled delay means backon hit its attempt bound; a server
        // hint must not resurrect a retry.
        assert_eq!(
            adjust_retry_delay_for_server_hint(Some(Duration::from_secs(5)), None, CAP),
            None
        );
    }
}
