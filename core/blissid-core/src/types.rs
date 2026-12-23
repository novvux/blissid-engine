// SPDX-License-Identifier: GPL-3.0-or-later
//! Plain data types shared by every host. No Android, Flutter or JNI types.

use std::collections::BTreeSet;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::constants::{
    LISTENING_HISTORY_MAX_ENTRIES, LISTENING_HISTORY_MAX_TRANSITIONS_PER_SOURCE,
    LISTENING_HISTORY_MAX_TRANSITION_SOURCES,
};

/// The track metadata the recommendation engine needs.
///
/// `title` is the raw tag; when it is missing, [`TrackMeta::display_title`]
/// falls back to the file stem exactly like the Android app.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackMeta {
    /// Stable host identifier (Kotlin `Long` / MediaStore id).
    pub id: i64,
    /// Raw title tag.
    #[serde(default)]
    pub title: Option<String>,
    /// Track artists, in tag order.
    #[serde(default)]
    pub artists: Vec<String>,
    /// Album name, if any.
    #[serde(default)]
    pub album: Option<String>,
    /// Album artists, used to build [`TrackMeta::album_key`].
    #[serde(default)]
    pub album_artists: Vec<String>,
    /// Genres, in tag order.
    #[serde(default)]
    pub genres: Vec<String>,
    /// Duration in milliseconds.
    #[serde(default)]
    pub duration_ms: i64,
    /// Analysis metadata version, copied into integrated portable entries.
    #[serde(default)]
    pub version: i64,
    /// File path, only used for the display-title fallback.
    #[serde(default)]
    pub path: Option<String>,
}

impl TrackMeta {
    /// Minimal constructor with only an id.
    #[must_use]
    pub fn new(id: i64) -> Self {
        Self {
            id,
            ..Self::default()
        }
    }

    /// Title used in portable exports and metadata matching.
    ///
    /// Mirrors `Track.displayTitle`: the tag when present, otherwise the base
    /// name of the path (without directory or extension).
    #[must_use]
    pub fn display_title(&self) -> String {
        if let Some(title) = &self.title {
            return title.clone();
        }
        self.path
            .as_deref()
            .and_then(file_base_name)
            .unwrap_or_default()
    }

    /// Album identity used by MMR. Mirrors `Track.albumKey`, including its
    /// case-insensitive comparison of the album name and album artists.
    #[must_use]
    pub fn album_key(&self) -> Option<AlbumKey> {
        self.album.as_ref().map(|name| AlbumKey {
            name: name.to_lowercase(),
            album_artists: self
                .album_artists
                .iter()
                .map(|a| a.to_lowercase())
                .collect(),
        })
    }
}

fn file_base_name(path: &str) -> Option<String> {
    let name = path.rsplit(['/', '\\']).next()?;
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    Some(stem.to_owned())
}

/// Case-insensitive album identity (name + album artists).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlbumKey {
    /// Lower-cased album name.
    pub name: String,
    /// Lower-cased album artists.
    pub album_artists: Vec<String>,
}

/// One analyzed track: the port of Kotlin `AnalysisEntry`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FeatureEntry {
    /// Track id.
    pub track_id: i64,
    /// Analysis version.
    #[serde(default)]
    pub version: i64,
    /// The 23-dim bliss vector, or `None` when analysis failed / was not run.
    #[serde(default)]
    pub features: Option<Vec<f32>>,
    /// Whether analysis failed for this track.
    #[serde(default)]
    pub failed: bool,
}

impl FeatureEntry {
    /// Entry with features.
    #[must_use]
    pub fn analyzed(track_id: i64, features: Vec<f32>) -> Self {
        Self {
            track_id,
            version: 1,
            features: Some(features),
            failed: false,
        }
    }
}

/// Local playback statistics used to personalize ranking.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackListeningStats {
    pub play_count: i32,
    pub skip_count: i32,
    pub last_played_at: i64,
    pub last_skipped_at: i64,
    /// Sum of played fractions (0..1) over recorded plays.
    pub completion_sum: f32,
    pub disliked: bool,
}

impl TrackListeningStats {
    /// Mean completion over recorded plays (`0` when never played).
    #[must_use]
    pub fn average_completion(&self) -> f32 {
        if self.play_count == 0 {
            0.0
        } else {
            self.completion_sum / self.play_count as f32
        }
    }
}

/// Local listening history. Maps preserve insertion order like Kotlin's
/// `LinkedHashMap`, so ranking sees the same transition order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListeningHistory {
    pub entries: IndexMap<i64, TrackListeningStats>,
    /// From track id to (following track id to count).
    pub transitions: IndexMap<i64, IndexMap<i64, i32>>,
    pub banned_artists: BTreeSet<String>,
    pub revision: i64,
}

impl ListeningHistory {
    /// An empty history.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a completed or partial play at `timestamp_ms`.
    pub fn record_play(&mut self, track_id: i64, timestamp_ms: i64, completion: f32) {
        self.update(track_id, |stats| {
            stats.play_count += 1;
            stats.last_played_at = timestamp_ms;
            stats.completion_sum += completion.clamp(0.0, 1.0);
        });
    }

    /// Records a skip at `timestamp_ms`.
    pub fn record_skip(&mut self, track_id: i64, timestamp_ms: i64) {
        self.update(track_id, |stats| {
            stats.skip_count += 1;
            stats.last_skipped_at = timestamp_ms;
        });
    }

    /// Records that `to_track_id` started right after `from_track_id`.
    pub fn record_transition(&mut self, from_track_id: i64, to_track_id: i64) {
        if from_track_id == to_track_id {
            return;
        }
        let edges = self.transitions.entry(from_track_id).or_default();
        *edges.entry(to_track_id).or_insert(0) += 1;
        self.trim_transitions();
        self.revision += 1;
    }

    /// Sets or clears explicit dislike.
    pub fn set_disliked(&mut self, track_id: i64, disliked: bool) {
        self.update(track_id, |stats| stats.disliked = disliked);
    }

    /// Bans an artist.
    pub fn ban_artist(&mut self, artist: impl Into<String>) {
        let artist = artist.into();
        if self.banned_artists.insert(artist) {
            self.revision += 1;
        }
    }

    /// Unbans an artist.
    pub fn unban_artist(&mut self, artist: &str) {
        if self.banned_artists.remove(artist) {
            self.revision += 1;
        }
    }

    /// Clears everything.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Marks a track as recently played as soon as playback starts.
    pub fn mark_recently_played(&mut self, track_id: i64, timestamp_ms: i64) {
        if let Some(existing) = self.entries.get(&track_id) {
            if existing.last_played_at >= timestamp_ms {
                return;
            }
        }
        self.update(track_id, |stats| stats.last_played_at = timestamp_ms);
    }

    /// Whether the artist is banned.
    #[must_use]
    pub fn is_artist_banned(&self, artist: &str) -> bool {
        self.banned_artists.contains(artist)
    }

    fn update(&mut self, track_id: i64, transform: impl FnOnce(&mut TrackListeningStats)) {
        let stats = self.entries.entry(track_id).or_default();
        transform(stats);
        if self.entries.len() > LISTENING_HISTORY_MAX_ENTRIES {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, stats)| stats.last_played_at.max(stats.last_skipped_at))
                .map(|(id, _)| *id);
            if let Some(oldest) = oldest {
                self.entries.shift_remove(&oldest);
            }
        }
        self.revision += 1;
    }

    fn trim_transitions(&mut self) {
        while self.transitions.len() > LISTENING_HISTORY_MAX_TRANSITION_SOURCES {
            let least_used = self
                .transitions
                .iter()
                .min_by_key(|(_, edges)| edges.values().map(|c| i64::from(*c)).sum::<i64>())
                .map(|(from, _)| *from);
            match least_used {
                Some(from) => {
                    self.transitions.shift_remove(&from);
                }
                None => break,
            }
        }
        let sources: Vec<i64> = self.transitions.keys().copied().collect();
        for from in sources {
            let Some(edges) = self.transitions.get(&from) else {
                continue;
            };
            if edges.len() <= LISTENING_HISTORY_MAX_TRANSITIONS_PER_SOURCE {
                continue;
            }
            let mut sorted: Vec<(i64, i32)> = edges.iter().map(|(k, v)| (*k, *v)).collect();
            // Kotlin `sortedByDescending` is stable, so equal counts keep insertion order.
            sorted.sort_by_key(|edge| std::cmp::Reverse(edge.1));
            sorted.truncate(LISTENING_HISTORY_MAX_TRANSITIONS_PER_SOURCE);
            let replaced: IndexMap<i64, i32> = sorted.into_iter().collect();
            self.transitions.insert(from, replaced);
        }
    }
}

/// Content metric used to compare feature vectors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RecommendationMetric {
    /// Plain Euclidean distance on the normalized feature vector.
    #[default]
    Euclidean,
    /// Cosine distance on the normalized feature vector.
    Cosine,
    /// Euclidean distance in the 6-component PCA space.
    Pca,
    /// Cosine plus genre/artist diversity terms.
    ArtistBlend,
    /// Euclidean distance after covariance whitening.
    Mahalanobis,
}

impl RecommendationMetric {
    /// Every metric, in Kotlin enum order.
    pub const ALL: [Self; 5] = [
        Self::Euclidean,
        Self::Cosine,
        Self::Pca,
        Self::ArtistBlend,
        Self::Mahalanobis,
    ];
}

/// Switches for the individual ranking stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecommendationOptions {
    pub use_mmr: bool,
    pub use_ucb: bool,
    pub use_learned_ranker: bool,
}

impl Default for RecommendationOptions {
    fn default() -> Self {
        Self {
            use_mmr: false,
            use_ucb: false,
            use_learned_ranker: true,
        }
    }
}

/// One item of a recommendation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecommendationItem {
    /// Recommended track id.
    pub track_id: i64,
    /// Content distance (0 for the seed item).
    pub distance: f64,
    /// Final relevance score (infinite for the seed item).
    pub relevance: f64,
    /// Whether this item is the seed echoed at the front.
    pub is_seed: bool,
}

/// Request for [`crate::Engine::recommend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecommendRequest {
    pub seed_id: i64,
    #[serde(default)]
    pub exclude_ids: Vec<i64>,
    #[serde(default = "default_count")]
    pub count: usize,
    #[serde(default)]
    pub metric: RecommendationMetric,
    #[serde(default)]
    pub history: ListeningHistory,
    #[serde(default)]
    pub now_ms: i64,
    #[serde(default)]
    pub use_negative_feedback: bool,
    #[serde(default)]
    pub options: RecommendationOptions,
}

fn default_count() -> usize {
    50
}

impl RecommendRequest {
    /// Request with Kotlin's default arguments and a fixed clock.
    #[must_use]
    pub fn new(seed_id: i64) -> Self {
        Self {
            seed_id,
            exclude_ids: Vec::new(),
            count: 50,
            metric: RecommendationMetric::Euclidean,
            history: ListeningHistory::default(),
            now_ms: 0,
            use_negative_feedback: false,
            options: RecommendationOptions::default(),
        }
    }
}

/// Request for [`crate::Engine::recommend_from_seeds`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedsRequest {
    pub seed_ids: Vec<i64>,
    #[serde(default = "default_count")]
    pub count: usize,
    #[serde(default)]
    pub metric: RecommendationMetric,
    #[serde(default = "default_max_tracks_per_artist")]
    pub max_tracks_per_artist: usize,
    #[serde(default)]
    pub history: ListeningHistory,
    #[serde(default)]
    pub now_ms: i64,
    #[serde(default)]
    pub use_negative_feedback: bool,
    #[serde(default)]
    pub options: RecommendationOptions,
}

fn default_max_tracks_per_artist() -> usize {
    5
}

impl SeedsRequest {
    /// Request with Kotlin's default arguments and a fixed clock.
    #[must_use]
    pub fn new(seed_ids: Vec<i64>) -> Self {
        Self {
            seed_ids,
            count: 50,
            metric: RecommendationMetric::Euclidean,
            max_tracks_per_artist: 5,
            history: ListeningHistory::default(),
            now_ms: 0,
            use_negative_feedback: false,
            options: RecommendationOptions::default(),
        }
    }
}

/// Request for [`crate::Engine::cluster_tracks_by_mood`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MoodClusterRequest {
    /// Tracks to cluster, in host order. Duplicates are kept, like the Kotlin list.
    pub track_ids: Vec<i64>,
    pub cluster_count: usize,
    /// Seed for the ported Kotlin `XorWow` PRNG.
    #[serde(default)]
    pub random_seed: i32,
}

/// Request for [`crate::Engine::select_daily_mix_seeds`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DailyMixSeedRequest {
    /// Favourite track ids, in host order.
    #[serde(default)]
    pub favorite_ids: Vec<i64>,
    #[serde(default)]
    pub history: ListeningHistory,
    /// Wall clock supplied by the host; the core never reads a clock.
    #[serde(default)]
    pub now_ms: i64,
    pub epoch_day: i64,
    #[serde(default)]
    pub restock_token: i32,
}

/// Engine-level configuration. Defaults are the Kotlin constants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineConfig {
    /// Minimum analyzed tracks before normalization. Defaults to
    /// [`crate::constants::NORMALIZATION_MIN_TRACKS`]; tests may lower it to
    /// exercise tiny libraries, production hosts should keep the default.
    pub normalization_min_tracks: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            normalization_min_tracks: crate::constants::NORMALIZATION_MIN_TRACKS,
        }
    }
}
