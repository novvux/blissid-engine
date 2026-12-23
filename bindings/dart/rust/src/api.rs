// SPDX-License-Identifier: GPL-3.0-or-later
//! flutter_rust_bridge surface for the recommendation engine.

use std::collections::BTreeSet;

use blissid_core::{
    DailyMixSeedRequest, Engine, EngineConfig, FeatureEntry, ListeningHistory, MoodClusterRequest,
    PortableRecommendations, PortableTrackRecommendation, RecommendRequest, RecommendationMetric,
    RecommendationOptions, SeedsRequest, TrackListeningStats, TrackMeta,
};
use indexmap::IndexMap;

// --- Recommendation engine (blissid-core) ----------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationTrackDto {
    pub id: i64,
    pub title: Option<String>,
    pub artists: Vec<String>,
    pub album: Option<String>,
    pub album_artists: Vec<String>,
    pub genres: Vec<String>,
    pub duration_ms: i64,
    pub version: i64,
    pub path: Option<String>,
}

impl From<RecommendationTrackDto> for TrackMeta {
    fn from(value: RecommendationTrackDto) -> Self {
        Self {
            id: value.id,
            title: value.title,
            artists: value.artists,
            album: value.album,
            album_artists: value.album_artists,
            genres: value.genres,
            duration_ms: value.duration_ms,
            version: value.version,
            path: value.path,
        }
    }
}

impl From<&TrackMeta> for RecommendationTrackDto {
    fn from(value: &TrackMeta) -> Self {
        Self {
            id: value.id,
            title: value.title.clone(),
            artists: value.artists.clone(),
            album: value.album.clone(),
            album_artists: value.album_artists.clone(),
            genres: value.genres.clone(),
            duration_ms: value.duration_ms,
            version: value.version,
            path: value.path.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationFeatureDto {
    pub track_id: i64,
    pub version: i64,
    pub features: Option<Vec<f32>>,
    pub failed: bool,
}

impl From<RecommendationFeatureDto> for FeatureEntry {
    fn from(value: RecommendationFeatureDto) -> Self {
        Self {
            track_id: value.track_id,
            version: value.version,
            features: value.features,
            failed: value.failed,
        }
    }
}

impl From<&FeatureEntry> for RecommendationFeatureDto {
    fn from(value: &FeatureEntry) -> Self {
        Self {
            track_id: value.track_id,
            version: value.version,
            features: value.features.clone(),
            failed: value.failed,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationStatsDto {
    pub play_count: i32,
    pub skip_count: i32,
    pub last_played_at: i64,
    pub last_skipped_at: i64,
    pub completion_sum: f32,
    pub disliked: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationHistoryEntryDto {
    pub track_id: i64,
    pub stats: RecommendationStatsDto,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationTransitionDto {
    pub from_id: i64,
    pub to_id: i64,
    pub count: i32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RecommendationHistoryDto {
    pub entries: Vec<RecommendationHistoryEntryDto>,
    pub transitions: Vec<RecommendationTransitionDto>,
    pub banned_artists: Vec<String>,
    pub revision: i64,
}

impl From<RecommendationHistoryDto> for ListeningHistory {
    fn from(value: RecommendationHistoryDto) -> Self {
        let mut entries = IndexMap::new();
        for entry in value.entries {
            entries.insert(
                entry.track_id,
                TrackListeningStats {
                    play_count: entry.stats.play_count,
                    skip_count: entry.stats.skip_count,
                    last_played_at: entry.stats.last_played_at,
                    last_skipped_at: entry.stats.last_skipped_at,
                    completion_sum: entry.stats.completion_sum,
                    disliked: entry.stats.disliked,
                },
            );
        }
        let mut transitions: IndexMap<i64, IndexMap<i64, i32>> = IndexMap::new();
        for transition in value.transitions {
            *transitions
                .entry(transition.from_id)
                .or_default()
                .entry(transition.to_id)
                .or_insert(0) += transition.count;
        }
        Self {
            entries,
            transitions,
            banned_artists: value.banned_artists.into_iter().collect::<BTreeSet<_>>(),
            revision: value.revision,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationOptionsDto {
    pub use_mmr: bool,
    pub use_ucb: bool,
    pub use_learned_ranker: bool,
}

impl From<RecommendationOptionsDto> for RecommendationOptions {
    fn from(value: RecommendationOptionsDto) -> Self {
        Self {
            use_mmr: value.use_mmr,
            use_ucb: value.use_ucb,
            use_learned_ranker: value.use_learned_ranker,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationRequestDto {
    pub seed_id: i64,
    pub exclude_ids: Vec<i64>,
    pub count: usize,
    /// `EUCLIDEAN`, `COSINE`, `PCA`, `ARTIST_BLEND` or `MAHALANOBIS`.
    pub metric: String,
    pub history: RecommendationHistoryDto,
    pub now_ms: i64,
    pub use_negative_feedback: bool,
    pub options: RecommendationOptionsDto,
}

fn parse_metric(name: &str) -> Result<RecommendationMetric, String> {
    match name {
        "EUCLIDEAN" => Ok(RecommendationMetric::Euclidean),
        "COSINE" => Ok(RecommendationMetric::Cosine),
        "PCA" => Ok(RecommendationMetric::Pca),
        "ARTIST_BLEND" => Ok(RecommendationMetric::ArtistBlend),
        "MAHALANOBIS" => Ok(RecommendationMetric::Mahalanobis),
        other => Err(format!("unknown recommendation metric {other}")),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationSeedsRequestDto {
    pub seed_ids: Vec<i64>,
    pub count: usize,
    pub metric: String,
    pub max_tracks_per_artist: usize,
    pub history: RecommendationHistoryDto,
    pub now_ms: i64,
    pub use_negative_feedback: bool,
    pub options: RecommendationOptionsDto,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecommendationItemDto {
    pub track_id: i64,
    pub distance: f64,
    pub relevance: f64,
    pub is_seed: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoodClusterRequestDto {
    pub track_ids: Vec<i64>,
    pub cluster_count: usize,
    pub random_seed: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DailyMixSeedRequestDto {
    pub favorite_ids: Vec<i64>,
    pub history: RecommendationHistoryDto,
    pub now_ms: i64,
    pub epoch_day: i64,
    pub restock_token: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortableTrackRecommendationDto {
    pub title: String,
    pub artists: Vec<String>,
    pub album: Option<String>,
    pub duration_ms: i64,
    pub features: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortableRecommendationsDto {
    pub version: i32,
    pub tracks: Vec<PortableTrackRecommendationDto>,
}

impl From<PortableRecommendations> for PortableRecommendationsDto {
    fn from(value: PortableRecommendations) -> Self {
        Self {
            version: value.version,
            tracks: value
                .tracks
                .into_iter()
                .map(|track| PortableTrackRecommendationDto {
                    title: track.title,
                    artists: track.artists,
                    album: track.album,
                    duration_ms: track.duration_ms,
                    features: track.features,
                })
                .collect(),
        }
    }
}

impl From<PortableRecommendationsDto> for PortableRecommendations {
    fn from(value: PortableRecommendationsDto) -> Self {
        Self {
            version: value.version,
            tracks: value
                .tracks
                .into_iter()
                .map(|track| PortableTrackRecommendation {
                    title: track.title,
                    artists: track.artists,
                    album: track.album,
                    duration_ms: track.duration_ms,
                    features: track.features,
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortableIntegrationResultDto {
    pub analysis: Vec<RecommendationFeatureDto>,
    pub integrated: u32,
    pub skipped: u32,
}

/// A long-lived engine handle: build once, then query in batches.
#[flutter_rust_bridge::frb(opaque)]
pub struct RecommendationEngine {
    inner: Engine,
}

impl RecommendationEngine {
    pub fn new(
        library: Vec<RecommendationTrackDto>,
        analysis: Vec<RecommendationFeatureDto>,
        normalization_min_tracks: usize,
    ) -> Self {
        Self {
            inner: Engine::new(
                library.into_iter().map(Into::into).collect(),
                analysis.into_iter().map(Into::into).collect(),
                EngineConfig {
                    normalization_min_tracks,
                },
            ),
        }
    }

    pub fn recommend(
        &self,
        request: RecommendationRequestDto,
    ) -> Result<Vec<RecommendationItemDto>, String> {
        let metric = parse_metric(&request.metric)?;
        let result = self.inner.recommend(RecommendRequest {
            seed_id: request.seed_id,
            exclude_ids: request.exclude_ids,
            count: request.count,
            metric,
            history: request.history.into(),
            now_ms: request.now_ms,
            use_negative_feedback: request.use_negative_feedback,
            options: request.options.into(),
        });
        Ok(result
            .into_iter()
            .map(|item| RecommendationItemDto {
                track_id: item.track_id,
                distance: item.distance,
                relevance: item.relevance,
                is_seed: item.is_seed,
            })
            .collect())
    }

    pub fn recommend_from_seeds(
        &self,
        request: RecommendationSeedsRequestDto,
    ) -> Result<Vec<RecommendationItemDto>, String> {
        let metric = parse_metric(&request.metric)?;
        let result = self.inner.recommend_from_seeds(SeedsRequest {
            seed_ids: request.seed_ids,
            count: request.count,
            metric,
            max_tracks_per_artist: request.max_tracks_per_artist,
            history: request.history.into(),
            now_ms: request.now_ms,
            use_negative_feedback: request.use_negative_feedback,
            options: request.options.into(),
        });
        Ok(result
            .into_iter()
            .map(|item| RecommendationItemDto {
                track_id: item.track_id,
                distance: item.distance,
                relevance: item.relevance,
                is_seed: item.is_seed,
            })
            .collect())
    }

    pub fn cluster_tracks_by_mood(&self, request: MoodClusterRequestDto) -> Vec<Vec<i64>> {
        self.inner.cluster_tracks_by_mood(MoodClusterRequest {
            track_ids: request.track_ids,
            cluster_count: request.cluster_count,
            random_seed: request.random_seed,
        })
    }

    pub fn select_daily_mix_seeds(&self, request: DailyMixSeedRequestDto) -> Vec<i64> {
        self.inner.select_daily_mix_seeds(DailyMixSeedRequest {
            favorite_ids: request.favorite_ids,
            history: request.history.into(),
            now_ms: request.now_ms,
            epoch_day: request.epoch_day,
            restock_token: request.restock_token,
        })
    }

    pub fn export_portable(&self) -> PortableRecommendationsDto {
        self.inner.export_portable().into()
    }

    pub fn integrate_portable(
        &mut self,
        portable: PortableRecommendationsDto,
        library: Vec<RecommendationTrackDto>,
    ) -> PortableIntegrationResultDto {
        let library: Vec<TrackMeta> = library.into_iter().map(Into::into).collect();
        let result = self.inner.integrate_portable(&portable.into(), &library);
        PortableIntegrationResultDto {
            analysis: result.analysis.values().map(Into::into).collect(),
            integrated: result.integrated as u32,
            skipped: result.skipped as u32,
        }
    }
}

#[flutter_rust_bridge::frb(init)]
pub fn init_app() {
    flutter_rust_bridge::setup_default_user_utils();
}
