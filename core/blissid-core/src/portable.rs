// SPDX-License-Identifier: GPL-3.0-or-later
//! Portable recommendation export/import with metadata matching.

use std::collections::HashSet;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::constants::PORTABLE_RECOMMENDATIONS_VERSION;
use crate::error::{CoreError, CoreResult};
use crate::types::{FeatureEntry, TrackMeta};

/// Recommendation data that can be shared between devices or users. Tracks
/// are identified by metadata instead of host ids, and no user data is
/// included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableRecommendations {
    /// Document version.
    pub version: i32,
    /// Exported tracks.
    pub tracks: Vec<PortableTrackRecommendation>,
}

impl Default for PortableRecommendations {
    fn default() -> Self {
        Self {
            version: PORTABLE_RECOMMENDATIONS_VERSION,
            tracks: Vec::new(),
        }
    }
}

impl PortableRecommendations {
    /// Serializes the document to JSON.
    pub fn to_json(&self) -> CoreResult<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Parses a JSON document without rejecting unknown versions (matching the
    /// Kotlin importer). Use [`Self::ensure_supported_version`] to reject them.
    pub fn from_json(json: &str) -> CoreResult<Self> {
        Ok(serde_json::from_str(json)?)
    }

    /// Rejects versions this crate does not implement.
    pub fn ensure_supported_version(&self) -> CoreResult<()> {
        if self.version == PORTABLE_RECOMMENDATIONS_VERSION {
            Ok(())
        } else {
            Err(CoreError::PortableVersion {
                version: self.version,
                expected: PORTABLE_RECOMMENDATIONS_VERSION,
            })
        }
    }
}

/// One exported track identified by metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableTrackRecommendation {
    /// Display title.
    pub title: String,
    /// Track artists.
    #[serde(default)]
    pub artists: Vec<String>,
    /// Album name, if any.
    #[serde(default)]
    pub album: Option<String>,
    /// Duration in milliseconds.
    #[serde(default)]
    pub duration_ms: i64,
    /// Bliss feature vector.
    pub features: Vec<f32>,
}

/// Result of merging a portable document into an analysis index.
#[derive(Debug, Clone, PartialEq)]
pub struct PortableIntegrationResult {
    /// Updated analysis index.
    pub analysis: IndexMap<i64, FeatureEntry>,
    /// Number of distinct tracks that received features.
    pub integrated: usize,
    /// Number of portable entries that could not be integrated.
    pub skipped: usize,
}

/// Extracts the recommendation features that can be matched against another
/// library, sorted by metadata for a stable document.
#[must_use]
pub fn build_portable_recommendations(
    analysis: &IndexMap<i64, FeatureEntry>,
    tracks: &[TrackMeta],
) -> PortableRecommendations {
    let tracks_by_id: IndexMap<i64, &TrackMeta> =
        tracks.iter().map(|track| (track.id, track)).collect();
    let mut recommendations: Vec<PortableTrackRecommendation> = analysis
        .values()
        .filter_map(|entry| {
            let features = entry
                .features
                .as_ref()
                .filter(|features| !features.is_empty())?;
            let track = tracks_by_id.get(&entry.track_id)?;
            Some(PortableTrackRecommendation {
                title: track.display_title(),
                artists: track.artists.clone(),
                album: track.album.clone(),
                duration_ms: track.duration_ms,
                features: features.clone(),
            })
        })
        .collect();
    recommendations.sort_by(|a, b| {
        a.title
            .to_lowercase()
            .cmp(&b.title.to_lowercase())
            .then_with(|| {
                a.artists
                    .join(", ")
                    .to_lowercase()
                    .cmp(&b.artists.join(", ").to_lowercase())
            })
            .then_with(|| {
                a.album
                    .clone()
                    .unwrap_or_default()
                    .to_lowercase()
                    .cmp(&b.album.clone().unwrap_or_default().to_lowercase())
            })
            .then_with(|| a.duration_ms.cmp(&b.duration_ms))
    });
    PortableRecommendations {
        version: PORTABLE_RECOMMENDATIONS_VERSION,
        tracks: recommendations,
    }
}

/// Merges `portable` into `analysis` by matching track metadata against
/// `tracks`. Entries without a matching track are omitted.
#[must_use]
pub fn integrate_portable_recommendations(
    portable: &PortableRecommendations,
    analysis: &IndexMap<i64, FeatureEntry>,
    tracks: &[TrackMeta],
) -> PortableIntegrationResult {
    let mut entries = analysis.clone();
    let mut integrated_ids: HashSet<i64> = HashSet::new();
    let mut skipped = 0;
    for recommendation in &portable.tracks {
        if recommendation.features.is_empty() {
            skipped += 1;
            continue;
        }
        let Some(track) = find_portable_match(recommendation, tracks) else {
            skipped += 1;
            continue;
        };
        entries.insert(
            track.id,
            FeatureEntry {
                track_id: track.id,
                version: track.version,
                features: Some(recommendation.features.clone()),
                failed: false,
            },
        );
        integrated_ids.insert(track.id);
    }
    PortableIntegrationResult {
        analysis: entries,
        integrated: integrated_ids.len(),
        skipped,
    }
}

fn find_portable_match<'a>(
    recommendation: &PortableTrackRecommendation,
    tracks: &'a [TrackMeta],
) -> Option<&'a TrackMeta> {
    let title = recommendation.title.trim();
    if title.is_empty() {
        return None;
    }
    let lowered = title.to_lowercase();
    let candidates: Vec<&TrackMeta> = tracks
        .iter()
        .filter(|track| track.display_title().trim().to_lowercase() == lowered)
        .collect();
    match candidates.len() {
        0 => return None,
        1 => return candidates.first().copied(),
        _ => {}
    }

    let scored: Vec<(&TrackMeta, i32)> = candidates
        .iter()
        .map(|track| {
            let mut score = 0;
            if recommendation.artists.iter().any(|artist| {
                track
                    .artists
                    .iter()
                    .any(|candidate| candidate.to_lowercase() == artist.to_lowercase())
            }) {
                score += 4;
            }
            if let (Some(recommendation_album), Some(track_album)) =
                (recommendation.album.as_ref(), track.album.as_ref())
            {
                if track_album.to_lowercase() == recommendation_album.to_lowercase() {
                    score += 2;
                }
            }
            if recommendation.duration_ms > 0 && track.duration_ms > 0 {
                let difference = (track.duration_ms - recommendation.duration_ms).abs();
                score += if difference <= 1_000 {
                    3
                } else if difference <= 5_000 {
                    1
                } else {
                    -1
                };
            }
            (*track, score)
        })
        .collect();
    // Kotlin maxByOrNull keeps the first maximum.
    let mut best: Option<(&TrackMeta, i32)> = None;
    for candidate in &scored {
        match best {
            Some((_, best_score)) if candidate.1 <= best_score => {}
            _ => best = Some(*candidate),
        }
    }
    let (track, best_score) = best?;
    if best_score <= 0 || scored.iter().filter(|c| c.1 == best_score).count() > 1 {
        return None;
    }
    Some(track)
}
