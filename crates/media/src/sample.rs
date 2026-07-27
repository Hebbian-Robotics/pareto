/// One sampled frame, encoded as JPEG.
///
/// Frame sampling itself lives in the GPU decode sidecar
/// (`services/gpu-decode`); this type is the wire-independent shape its
/// clients hand to the index pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameSample {
    /// Absolute time of this frame within the SOURCE file, in seconds.
    /// For the n-th sampled frame (n starting at 0):
    /// `t_sec = start_sec + n / sample_fps`.
    pub t_sec: f64,
    /// JPEG-encoded image bytes.
    pub jpeg: Vec<u8>,
}
