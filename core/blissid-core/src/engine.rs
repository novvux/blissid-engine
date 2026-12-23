// SPDX-License-Identifier: GPL-3.0-or-later
//! The immutable recommendation engine.

use std::collections::HashSet;

use indexmap::IndexMap;

use crate::clustering::cluster_tracks_by_mood as cluster_impl;
use crate::portable::{
    build_portable_recommendations, integrate_portable_recommendations, PortableIntegrationResult,
    PortableRecommendations,
};
use crate::ranking::{
    distance, id_set, is_recommendable, learn_ranking_weights, rank_score, ranking_features,
    rerank_by_relevance, rerank_diverse, transition_affinity_scores, ucb_exploration_bonus,
    ScoredTrack,
};
use crate::rng::XorWowRandom;
use crate::sampling::select_daily_mix_seeds as select_seeds_impl;
use crate::space::SpaceCache;
use crate::types::{
    DailyMixSeedRequest, EngineConfig, FeatureEntry, MoodClusterRequest, RecommendRequest,
    RecommendationItem, SeedsRequest, TrackMeta,
};

/// A recommendation engine over one immutable library + analysis snapshot.
///
/// The expensive normalization/PCA/Mahalanobis work is cached inside the
/// engine and computed lazily per metric. `Engine` contains no global state and
/// is `Send + Sync`.
#[derive(Debug)]
pub struct Engine {
    library: Vec<TrackMeta>,
    library_by_id: IndexMap<i64, usize>,
    analysis: IndexMap<i64, FeatureEntry>,
    config: EngineConfig,
    space: SpaceCache,
}

impl Engine {
    /// Builds an engine for a snapshot. Duplicate ids keep their first
    /// position and their last value, like Kotlin's `associateBy`.
    #[must_use]
    pub fn new(library: Vec<TrackMeta>, analysis: Vec<FeatureEntry>, config: EngineConfig) -> Self {
        // Kotlin's LibraryIndex stores a Map<Long, Track>: duplicates keep the
        // first position and the last value.
        let mut unique_library: IndexMap<i64, TrackMeta> = IndexMap::new();
        for track in library {
            unique_library.insert(track.id, track);
        }
        let library: Vec<TrackMeta> = unique_library.into_values().collect();
        let library_by_id: IndexMap<i64, usize> = library
            .iter()
            .enumerate()
            .map(|(index, track)| (track.id, index))
            .collect();
        let mut analysis_by_id = IndexMap::new();
        for entry in analysis {
            analysis_by_id.insert(entry.track_id, entry);
        }
        let library_ids: HashSet<i64> = library_by_id.keys().copied().collect();
        let space = SpaceCache::new(
            &analysis_by_id,
            &library_ids,
            config.normalization_min_tracks,
        );
        Self {
            library,
            library_by_id,
            analysis: analysis_by_id,
            config,
            space,
        }
    }

    /// Builds a new engine for a new snapshot. The old engine stays usable.
    #[must_use]
    pub fn replace_snapshot(
        &self,
        library: Vec<TrackMeta>,
        analysis: Vec<FeatureEntry>,
        config: EngineConfig,
    ) -> Self {
        Self::new(library, analysis, config)
    }

    /// The snapshot library, in host order.
    #[must_use]
    pub fn library(&self) -> &[TrackMeta] {
        &self.library
    }

    /// The snapshot analysis entries.
    #[must_use]
    pub fn analysis(&self) -> &IndexMap<i64, FeatureEntry> {
        &self.analysis
    }

    /// The engine configuration.
    #[must_use]
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Finds tracks similar to a seed. The seed itself is always first in the
    /// result (when it is analyzed and at least one candidate exists), followed
    /// by up to `count` candidates.
    #[must_use]
    pub fn recommend(&self, request: RecommendRequest) -> Vec<RecommendationItem> {
        let Some(seed) = self
            .library_by_id
            .get(&request.seed_id)
            .and_then(|index| self.library.get(*index))
        else {
            return Vec::new();
        };
        let Some(seed_features) = self
            .analysis
            .get(&seed.id)
            .and_then(|entry| entry.features.as_deref())
        else {
            return Vec::new();
        };
        let exclude = id_set(&request.exclude_ids);
        let candidates: Vec<&TrackMeta> = self
            .library
            .iter()
            .filter(|track| {
                track.id != seed.id
                    && !exclude.contains(&track.id)
                    && self
                        .analysis
                        .get(&track.id)
                        .is_some_and(|entry| entry.features.is_some())
                    && is_recommendable(track, &request.history, request.use_negative_feedback)
            })
            .collect();
        if candidates.is_empty() {
            return Vec::new();
        }
        let space = self.space.for_metric(request.metric);
        let seed_vector = space.vector_for(seed.id, seed_features);
        let ranking_weights = if request.options.use_learned_ranker {
            learn_ranking_weights(
                &request.history,
                &self.library,
                &self.library_by_id,
                &self.analysis,
                space,
                request.metric,
                request.use_negative_feedback,
            )
        } else {
            None
        };
        let total_attempts = request
            .history
            .entries
            .values()
            .map(|stats| i64::from(stats.play_count) + i64::from(stats.skip_count))
            .sum::<i64>()
            + 1;
        let transition_scores = transition_affinity_scores(&request.history, &[seed.id]);
        let scored: Vec<ScoredTrack> = candidates
            .iter()
            .filter_map(|track| {
                let features = self
                    .analysis
                    .get(&track.id)
                    .and_then(|entry| entry.features.as_deref())?;
                let candidate_vector = space.vector_for(track.id, features);
                let stats = request.history.entries.get(&track.id);
                let track_distance =
                    distance(request.metric, seed, track, &seed_vector, &candidate_vector);
                Some(ScoredTrack {
                    track_id: track.id,
                    artist_names: track.artists.clone(),
                    genre_names: track.genres.clone(),
                    distance: track_distance,
                    transition_score: transition_scores.get(&track.id).copied().unwrap_or(0.0),
                    learned_score: ranking_weights.as_ref().map_or(0.0, |weights| {
                        rank_score(
                            weights,
                            &ranking_features(seed, track, track_distance, stats),
                        )
                    }),
                    exploration_score: if request.options.use_ucb {
                        ucb_exploration_bonus(stats, total_attempts)
                    } else {
                        0.0
                    },
                    album_key: track.album_key(),
                    listening_stats: stats.cloned(),
                })
            })
            .collect();
        let context = [seed];
        let reranked = if request.options.use_mmr {
            rerank_diverse(
                &scored,
                request.count,
                None,
                &context,
                request.now_ms,
                request.use_negative_feedback,
            )
        } else {
            rerank_by_relevance(
                &scored,
                request.count,
                None,
                request.now_ms,
                request.use_negative_feedback,
            )
        };
        let mut result = vec![RecommendationItem {
            track_id: seed.id,
            distance: 0.0,
            // JSON has no infinity; use a finite sentinel for "always first".
            relevance: f64::MAX,
            is_seed: true,
        }];
        result.extend(reranked);
        result
    }

    /// Builds a "daily mix" out of several seeds. Each candidate is scored by
    /// its distance to the nearest seed and at most `max_tracks_per_artist`
    /// tracks per artist are kept.
    #[must_use]
    pub fn recommend_from_seeds(&self, request: SeedsRequest) -> Vec<RecommendationItem> {
        if request.seed_ids.is_empty() {
            return Vec::new();
        }
        let valid_seeds: Vec<&TrackMeta> = request
            .seed_ids
            .iter()
            .filter_map(|id| {
                self.library_by_id
                    .get(id)
                    .and_then(|index| self.library.get(*index))
            })
            .filter(|track| {
                self.analysis
                    .get(&track.id)
                    .is_some_and(|entry| entry.features.is_some())
            })
            .collect();
        if valid_seeds.is_empty() {
            return Vec::new();
        }
        let seed_ids: HashSet<i64> = valid_seeds.iter().map(|track| track.id).collect();
        let candidates: Vec<&TrackMeta> = self
            .library
            .iter()
            .filter(|track| {
                !seed_ids.contains(&track.id)
                    && self
                        .analysis
                        .get(&track.id)
                        .is_some_and(|entry| entry.features.is_some())
                    && is_recommendable(track, &request.history, request.use_negative_feedback)
            })
            .collect();
        if candidates.is_empty() {
            return Vec::new();
        }
        let space = self.space.for_metric(request.metric);
        let seed_vectors: Vec<_> = valid_seeds
            .iter()
            .filter_map(|seed| {
                let features = self
                    .analysis
                    .get(&seed.id)
                    .and_then(|entry| entry.features.as_deref())?;
                Some(space.vector_for(seed.id, features).into_owned())
            })
            .collect();
        let ranking_weights = if request.options.use_learned_ranker {
            learn_ranking_weights(
                &request.history,
                &self.library,
                &self.library_by_id,
                &self.analysis,
                space,
                request.metric,
                request.use_negative_feedback,
            )
        } else {
            None
        };
        let total_attempts = request
            .history
            .entries
            .values()
            .map(|stats| i64::from(stats.play_count) + i64::from(stats.skip_count))
            .sum::<i64>()
            + 1;
        let transition_scores = transition_affinity_scores(
            &request.history,
            &valid_seeds.iter().map(|track| track.id).collect::<Vec<_>>(),
        );
        let scored: Vec<ScoredTrack> = candidates
            .iter()
            .filter_map(|candidate| {
                let features = self
                    .analysis
                    .get(&candidate.id)
                    .and_then(|entry| entry.features.as_deref())?;
                let candidate_vector = space.vector_for(candidate.id, features);
                let stats = request.history.entries.get(&candidate.id);
                let mut best = f64::MAX;
                let mut best_seed: Option<&TrackMeta> = None;
                for (index, seed) in valid_seeds.iter().enumerate() {
                    let Some(seed_vector) = seed_vectors.get(index) else {
                        continue;
                    };
                    let d = distance(
                        request.metric,
                        seed,
                        candidate,
                        seed_vector,
                        &candidate_vector,
                    );
                    if d < best {
                        best = d;
                        best_seed = Some(seed);
                    }
                }
                let learned_score = match (ranking_weights.as_ref(), best_seed) {
                    (Some(weights), Some(best_seed)) => rank_score(
                        weights,
                        &ranking_features(best_seed, candidate, best, stats),
                    ),
                    _ => 0.0,
                };
                Some(ScoredTrack {
                    track_id: candidate.id,
                    artist_names: candidate.artists.clone(),
                    genre_names: candidate.genres.clone(),
                    distance: best,
                    transition_score: transition_scores.get(&candidate.id).copied().unwrap_or(0.0),
                    learned_score,
                    exploration_score: if request.options.use_ucb {
                        ucb_exploration_bonus(stats, total_attempts)
                    } else {
                        0.0
                    },
                    album_key: candidate.album_key(),
                    listening_stats: stats.cloned(),
                })
            })
            .collect();
        if request.options.use_mmr {
            rerank_diverse(
                &scored,
                request.count,
                Some(request.max_tracks_per_artist),
                &valid_seeds,
                request.now_ms,
                request.use_negative_feedback,
            )
        } else {
            rerank_by_relevance(
                &scored,
                request.count,
                Some(request.max_tracks_per_artist),
                request.now_ms,
                request.use_negative_feedback,
            )
        }
    }

    /// Groups tracks into mood clusters (k-means++, 15 iterations). Each list
    /// is ordered from the cluster centroid outwards; empty clusters are
    /// omitted.
    #[must_use]
    pub fn cluster_tracks_by_mood(&self, request: MoodClusterRequest) -> Vec<Vec<i64>> {
        let tracks: Vec<TrackMeta> = request
            .track_ids
            .iter()
            .filter_map(|id| {
                self.library_by_id
                    .get(id)
                    .and_then(|index| self.library.get(*index))
            })
            .cloned()
            .collect();
        let mut random = XorWowRandom::from_seed(request.random_seed);
        cluster_impl(&tracks, &self.analysis, request.cluster_count, &mut random)
    }

    /// Picks deterministic Daily mix seeds from favourites and recent history.
    #[must_use]
    pub fn select_daily_mix_seeds(&self, request: DailyMixSeedRequest) -> Vec<i64> {
        let favorites: Vec<TrackMeta> = request
            .favorite_ids
            .iter()
            .filter_map(|id| {
                self.library_by_id
                    .get(id)
                    .and_then(|index| self.library.get(*index))
            })
            .cloned()
            .collect();
        select_seeds_impl(
            &favorites,
            &self.library,
            &self.library_by_id,
            &request.history,
            request.now_ms,
            request.epoch_day,
            request.restock_token,
            &self.analysis,
        )
    }

    /// Exports every analyzed track as a portable document.
    #[must_use]
    pub fn export_portable(&self) -> PortableRecommendations {
        build_portable_recommendations(&self.analysis, &self.library)
    }

    /// Merges a portable document into the engine's analysis snapshot.
    ///
    /// Matching uses `library`, exactly like the Kotlin importer. Entries for
    /// tracks outside the engine's own snapshot are kept but ignored until the
    /// next [`Engine::replace_snapshot`].
    pub fn integrate_portable(
        &mut self,
        portable: &PortableRecommendations,
        library: &[TrackMeta],
    ) -> PortableIntegrationResult {
        let result = integrate_portable_recommendations(portable, &self.analysis, library);
        self.analysis = result.analysis.clone();
        let library_ids: HashSet<i64> = self.library_by_id.keys().copied().collect();
        self.space = SpaceCache::new(
            &self.analysis,
            &library_ids,
            self.config.normalization_min_tracks,
        );
        result
    }
}
