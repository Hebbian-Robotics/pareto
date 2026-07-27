//! The preview rung ladder as a parsed value rather than a bare `Vec<u32>`.
//!
//! Every preview encoder in this crate needs the same three guarantees from
//! its rung list — non-empty, deduplicated, every height an even number `>= 2`
//! — because h264 yuv420p halves both dimensions for the chroma planes, so an
//! odd height has no valid chroma plane and ffmpeg rejects it at encoder-open.
//! Carrying those guarantees in the TYPE means the encoders state them in their
//! signatures instead of re-checking them on every call, and a caller that
//! resolves a ladder against a source height cannot accidentally hand an empty
//! list to ffmpeg.

/// Why a proposed preview ladder is not a usable one.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PreviewLadderError {
    /// A ladder with no rungs would encode nothing.
    #[error("preview ladder must list at least one rung")]
    NoRungs,
    /// h264 yuv420p chroma subsampling needs even dimensions.
    #[error("every preview rung must be an even number >= 2 (h264 yuv420p), got {height}")]
    RungNotEvenAtLeastTwo {
        /// The offending height, echoed so the message names it.
        height: u32,
    },
}

/// A preview rung ladder: non-empty, ascending, deduplicated, and every height
/// an even number `>= 2`.
///
/// Construct one with [`PreviewRungHeights::parse`] — the only way to make the
/// type, so holding a value IS the proof of those invariants, and
/// [`PreviewRungHeights::shortest`] / [`PreviewRungHeights::tallest`] are total
/// rather than `Option`-returning.
///
/// Duplicates are collapsed rather than rejected: a ladder is a SET of rungs,
/// and asking for 480p twice describes the same one-rung ladder. Callers whose
/// own contract treats a repeat as user error (an HTTP request body, say)
/// reject it before parsing.
/// The rungs are held as a plain `Vec` so [`PreviewRungHeights::heights`] can
/// hand ffmpeg one contiguous slice; non-emptiness is guaranteed by the
/// constructors below being the only way in, not by the container type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewRungHeights(Vec<u32>);

/// Every accessor below relies on this: the two constructors reject an empty
/// ladder, so indexing the first/last rung cannot fail.
const NEVER_EMPTY: &str = "a parsed preview ladder always has at least one rung";

impl PreviewRungHeights {
    /// Parses rung heights into a ladder, sorting ascending and collapsing
    /// duplicates.
    ///
    /// # Errors
    ///
    /// Returns [`PreviewLadderError::NoRungs`] for an empty list and
    /// [`PreviewLadderError::RungNotEvenAtLeastTwo`] for an odd or sub-2-pixel
    /// rung.
    pub fn parse(rung_heights: impl IntoIterator<Item = u32>) -> Result<Self, PreviewLadderError> {
        let mut heights: Vec<u32> = rung_heights.into_iter().collect();
        for &height in &heights {
            if height < 2 || !height.is_multiple_of(2) {
                return Err(PreviewLadderError::RungNotEvenAtLeastTwo { height });
            }
        }
        heights.sort_unstable();
        heights.dedup();
        Self::from_ascending_even_rungs(heights)
    }

    /// Wraps rungs this module has itself derived from an already-parsed
    /// ladder (so evenness, ordering, and distinctness hold by construction);
    /// only emptiness is still open.
    fn from_ascending_even_rungs(rung_heights: Vec<u32>) -> Result<Self, PreviewLadderError> {
        if rung_heights.is_empty() {
            return Err(PreviewLadderError::NoRungs);
        }
        Ok(Self(rung_heights))
    }

    /// The ladder's rungs, ascending.
    #[must_use]
    pub fn heights(&self) -> &[u32] {
        &self.0
    }

    /// The shortest rung. Total: the ladder is never empty.
    #[must_use]
    pub fn shortest(&self) -> u32 {
        *self.0.first().expect(NEVER_EMPTY)
    }

    /// The tallest rung — the ladder's cap. Total: the ladder is never empty
    /// and is stored ascending.
    #[must_use]
    pub fn tallest(&self) -> u32 {
        *self.0.last().expect(NEVER_EMPTY)
    }

    /// The distinct rungs to emit for a source video of `source_height`: every
    /// configured rung `<= source_height`, TOPPED with a native rung (the
    /// source height rounded DOWN to even) whenever the source sits strictly
    /// between the top kept rung and this ladder's cap.
    ///
    /// The native top rung keeps preview quality at SOURCE quality for sources
    /// between rungs: without it a source between rungs would preview only at
    /// the rung below itself — a visible downgrade. A 600p source with the
    /// default `[480, 720, 1080]` ladder therefore resolves to `[480, 600]`. A
    /// source taller than the cap resolves to the capped rungs alone (the cap
    /// IS the ceiling). When every configured rung exceeds the source, the
    /// single native rung is emitted alone, so a small source still gets one
    /// preview.
    ///
    /// Returns `None` for a degenerate source shorter than 2 pixels, which has
    /// no encodable rung at all — an outcome the caller must handle rather than
    /// pass an empty list on to ffmpeg.
    #[must_use]
    pub fn resolve_for_source(&self, source_height: u32) -> Option<Self> {
        let mut rungs: Vec<u32> = self
            .heights()
            .iter()
            .copied()
            .filter(|&rung_height| rung_height <= source_height)
            .collect();
        // Native top rung, rounded down to an even height (yuv420p needs even
        // dimensions), when the source is between the top kept rung and the cap.
        let native_even_height = source_height & !1;
        let top_kept_rung = rungs.last().copied().unwrap_or(0);
        if native_even_height > top_kept_rung
            && source_height <= self.tallest()
            && native_even_height >= 2
        {
            rungs.push(native_even_height);
        }
        // Already ascending and distinct: the kept rungs are, and the native
        // rung is strictly taller than every one of them.
        Self::from_ascending_even_rungs(rungs).ok()
    }

    /// The rungs of `resolve_for_source` that are STRICTLY below the source —
    /// the deferred downscale work, excluding the native rung ingest already
    /// stream-copied.
    ///
    /// Returns `None` when the source has no rung below it, which is the
    /// common case for a dataset whose videos sit at the ladder's bottom rung.
    #[must_use]
    pub fn downscale_rungs_for_source(&self, source_height: u32) -> Option<Self> {
        let resolved = self.resolve_for_source(source_height)?;
        let downscales: Vec<u32> = resolved
            .heights()
            .iter()
            .copied()
            .filter(|&rung_height| rung_height < source_height)
            .collect();
        Self::from_ascending_even_rungs(downscales).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsing_sorts_ascending_and_collapses_duplicate_rungs() {
        let ladder = PreviewRungHeights::parse([720, 360, 360, 720]).expect("valid rungs");
        assert_eq!(ladder.heights(), [360, 720]);
        assert_eq!(ladder.shortest(), 360);
        assert_eq!(ladder.tallest(), 720);
    }

    #[test]
    fn an_odd_or_empty_ladder_has_no_parse() {
        assert_eq!(
            PreviewRungHeights::parse([]),
            Err(PreviewLadderError::NoRungs)
        );
        assert_eq!(
            PreviewRungHeights::parse([479]),
            Err(PreviewLadderError::RungNotEvenAtLeastTwo { height: 479 })
        );
        assert_eq!(
            PreviewRungHeights::parse([0]),
            Err(PreviewLadderError::RungNotEvenAtLeastTwo { height: 0 })
        );
    }

    #[test]
    fn resolving_keeps_only_rungs_at_or_below_the_source() {
        let ladder = PreviewRungHeights::parse([360, 720, 1080]).expect("valid rungs");
        assert_eq!(
            ladder.resolve_for_source(1080).expect("rungs").heights(),
            [360, 720, 1080]
        );
        assert_eq!(
            ladder.resolve_for_source(720).expect("rungs").heights(),
            [360, 720]
        );
        assert_eq!(
            ladder.resolve_for_source(480).expect("rungs").heights(),
            [360, 480]
        );
    }

    #[test]
    fn a_source_taller_than_the_cap_resolves_to_the_capped_rungs_alone() {
        let ladder = PreviewRungHeights::parse([360, 720, 1080]).expect("valid rungs");
        assert_eq!(
            ladder.resolve_for_source(2160).expect("rungs").heights(),
            [360, 720, 1080]
        );
    }

    #[test]
    fn a_source_between_rungs_gains_an_even_native_top_rung() {
        let ladder = PreviewRungHeights::parse([360, 720, 1080]).expect("valid rungs");
        // 481 rounds DOWN to 480 so the native rung stays yuv420p-encodable.
        assert_eq!(
            ladder.resolve_for_source(481).expect("rungs").heights(),
            [360, 480]
        );
    }

    #[test]
    fn a_source_below_every_rung_still_gets_one_native_preview() {
        let ladder = PreviewRungHeights::parse([360, 720, 1080]).expect("valid rungs");
        assert_eq!(
            ladder.resolve_for_source(240).expect("rungs").heights(),
            [240]
        );
    }

    #[test]
    fn a_source_shorter_than_two_pixels_resolves_to_no_ladder_at_all() {
        let ladder = PreviewRungHeights::parse([360]).expect("valid rungs");
        assert_eq!(ladder.resolve_for_source(1), None);
    }

    #[test]
    fn downscale_rungs_exclude_the_native_rung_and_vanish_when_there_are_none() {
        let ladder = PreviewRungHeights::parse([480, 720, 1080]).expect("valid rungs");
        assert_eq!(
            ladder
                .downscale_rungs_for_source(1080)
                .expect("downscales")
                .heights(),
            [480, 720]
        );
        // A source AT the bottom rung has nothing below it to encode.
        assert_eq!(ladder.downscale_rungs_for_source(480), None);
    }
}
