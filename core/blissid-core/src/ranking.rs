// SPDX-License-Identifier: GPL-3.0-or-later
//! Ranking pipeline: learned ranker, UCB, personalization, MMR and the
//! relevance-only control.

use std::collections::{HashMap, HashSet};

use indexmap::IndexMap;

use crate::constants::{
    ARTIST_BLEND_SHARED_ARTIST_WEIGHT, ARTIST_BLEND_SHARED_GENRE_WEIGHT, COMPLETION_HIGH_BONUS,
    COMPLETION_LOW_PENALTY, DISLIKE_PENALTY, EXPLORATION_SCORE_WEIGHT, LEARNED_SCORE_WEIGHT,
    MAX_RANKING_POSITIVES, MIN_RANKING_POSITIVES, MMR_ALBUM_WEIGHT, MMR_ARTIST_WEIGHT,
    MMR_GENRE_WEIGHT, MMR_LAMBDA, PLAY_COUNT_BONUS, RANKING_FEATURE_COUNT, RANKING_ITERATIONS,
    RANKING_L2, RANKING_LEARNING_RATE, RANKING_NEGATIVES_PER_POSITIVE, RECENT_PLAY_COOLDOWN_MILLIS,
    RECENT_PLAY_PENALTY, SKIP_RATE_PENALTY, TRANSITION_SCORE_WEIGHT,
};
use crate::math::{cosine_distance, euclidean_distance, RecommendationVector};
use crate::rng::XorWowRandom;
use crate::space::RecommendationSpace;
use crate::types::{
    AlbumKey, FeatureEntry, ListeningHistory, RecommendationItem, RecommendationMetric,
    TrackListeningStats, TrackMeta,
};

/// A candidate with every ranking term already computed.
#[derive(Debug, Clone)]
pub(crate) struct ScoredTrack {
    pub track_id: i64,
    pub artist_names: Vec<String>,
    pub genre_names: Vec<String>,
    pub distance: f64,
    pub transition_score: f64,
    pub learned_score: f64,
    pub exploration_score: f64,
    pub album_key: Option<AlbumKey>,
    pub listening_stats: Option<TrackListeningStats>,
}

/// Content distance for one (seed, candidate) pair.
pub(crate) fn distance(
    metric: RecommendationMetric,
    seed: &TrackMeta,
    candidate: &TrackMeta,
    seed_vector: &RecommendationVector,
    candidate_vector: &RecommendationVector,
) -> f64 {
    match metric {
        RecommendationMetric::Euclidean | RecommendationMetric::Pca => {
            euclidean_distance(&seed_vector.values, &candidate_vector.values)
        }
        RecommendationMetric::Cosine => cosine_distance(seed_vector, candidate_vector),
        RecommendationMetric::ArtistBlend => artist_blended_distance(
            seed,
            candidate,
            cosine_distance(seed_vector, candidate_vector),
        ),
        // The vectors are already whitened by the inverse covariance, so
        // Euclidean distance in that space is exactly the Mahalanobis distance.
        RecommendationMetric::Mahalanobis => {
            euclidean_distance(&seed_vector.values, &candidate_vector.values)
        }
    }
}

/// Nudges `base_distance`: shared genres pull together, shared artists push
/// apart so a radio session wanders across artists.
#[must_use]
pub fn artist_blended_distance(seed: &TrackMeta, candidate: &TrackMeta, base_distance: f64) -> f64 {
    let shared_artists = seed
        .artists
        .iter()
        .filter(|artist| candidate.artists.contains(artist))
        .count();
    let shared_genres = seed
        .genres
        .iter()
        .filter(|genre| candidate.genres.contains(genre))
        .count();
    base_distance + shared_artists as f64 * ARTIST_BLEND_SHARED_ARTIST_WEIGHT
        - shared_genres as f64 * ARTIST_BLEND_SHARED_GENRE_WEIGHT
}

/// Explicit feedback wins over similarity: never recommend disliked tracks or
/// banned artists.
#[must_use]
pub fn is_recommendable(
    track: &TrackMeta,
    history: &ListeningHistory,
    use_negative_feedback: bool,
) -> bool {
    if !use_negative_feedback {
        return true;
    }
    if history
        .entries
        .get(&track.id)
        .is_some_and(|stats| stats.disliked)
    {
        return false;
    }
    !track
        .artists
        .iter()
        .any(|artist| history.is_artist_banned(artist))
}

/// Cheap one-step transition affinity, normalized to 0..1 per seed.
#[must_use]
pub fn transition_affinity_scores(
    history: &ListeningHistory,
    seed_ids: &[i64],
) -> HashMap<i64, f64> {
    let mut scores: HashMap<i64, f64> = HashMap::new();
    for seed in seed_ids {
        let Some(outgoing) = history.transitions.get(seed) else {
            continue;
        };
        let max = outgoing.values().copied().max().unwrap_or(1).max(1);
        for (target, count) in outgoing {
            let score = f64::from(*count) / f64::from(max);
            let entry = scores.entry(*target).or_insert(0.0);
            if score > *entry {
                *entry = score;
            }
        }
    }
    scores
}

/// UCB multi-armed-bandit exploration bonus. Deterministic, so
/// recommendations stay reproducible.
#[must_use]
pub fn ucb_exploration_bonus(stats: Option<&TrackListeningStats>, total_attempts: i64) -> f64 {
    let attempts = stats.map_or(0, |s| s.play_count + s.skip_count);
    (2.0 * (total_attempts.max(1) as f64).ln() / (f64::from(attempts) + 1.0)).sqrt()
}

/// Feature vector for a (seed, candidate) pair consumed by the learned ranker.
#[must_use]
pub fn ranking_features(
    seed: &TrackMeta,
    candidate: &TrackMeta,
    distance: f64,
    stats: Option<&TrackListeningStats>,
) -> [f64; RANKING_FEATURE_COUNT] {
    let similarity = if distance.is_finite() {
        1.0 / (1.0 + distance)
    } else {
        0.0
    };
    let shared_artists = seed
        .artists
        .iter()
        .filter(|artist| candidate.artists.contains(artist))
        .count();
    let shared_genres = seed
        .genres
        .iter()
        .filter(|genre| candidate.genres.contains(genre))
        .count();
    let plays = stats.map_or(0, |s| s.play_count);
    let skips = stats.map_or(0, |s| s.skip_count);
    [
        1.0,
        similarity,
        if shared_artists > 0 { 1.0 } else { 0.0 },
        (shared_genres.min(3) as f64) / 3.0,
        f64::from(plays.min(10)) / 10.0,
        f64::from(skips) / f64::from(plays + skips + 1),
    ]
}

/// Dot product of weights and features over the common prefix.
#[must_use]
pub fn rank_score(weights: &[f64], features: &[f64]) -> f64 {
    let mut score = 0.0;
    for i in 0..weights.len().min(features.len()) {
        score += weights[i] * features[i];
    }
    score
}

/// Trains a tiny L2-regularized logistic model. Returns `None` for degenerate
/// samples or divergent weights.
#[must_use]
pub fn train_logistic_weights(samples: &[([f64; RANKING_FEATURE_COUNT], f64)]) -> Option<Vec<f64>> {
    if samples.len() < 2 {
        return None;
    }
    let mut weights = vec![0.0f64; RANKING_FEATURE_COUNT];
    for _ in 0..RANKING_ITERATIONS {
        let mut gradients = [0.0f64; RANKING_FEATURE_COUNT];
        for (features, label) in samples {
            let probability = 1.0 / (1.0 + (-rank_score(&weights, features)).exp());
            let error = label - probability;
            for i in 0..RANKING_FEATURE_COUNT {
                gradients[i] += error * features[i];
            }
        }
        for i in 0..RANKING_FEATURE_COUNT {
            weights[i] += RANKING_LEARNING_RATE
                * (gradients[i] / samples.len() as f64 - RANKING_L2 * weights[i]);
        }
    }
    if weights.iter().all(|w| w.is_finite() && w.abs() < 20.0) {
        Some(weights)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn learn_ranking_weights(
    history: &ListeningHistory,
    library: &[TrackMeta],
    library_by_id: &IndexMap<i64, usize>,
    analysis: &IndexMap<i64, FeatureEntry>,
    space: RecommendationSpace<'_>,
    metric: RecommendationMetric,
    use_negative_feedback: bool,
) -> Option<Vec<f64>> {
    let mut positives: Vec<(i64, i64)> = Vec::new();
    'outer: for (from, edges) in &history.transitions {
        if !library_by_id.contains_key(from) {
            continue;
        }
        for (to, count) in edges {
            if !library_by_id.contains_key(to) {
                continue;
            }
            for _ in 0..(*count).min(3) {
                positives.push((*from, *to));
            }
            if positives.len() >= MAX_RANKING_POSITIVES {
                break 'outer;
            }
        }
    }
    if positives.len() < MIN_RANKING_POSITIVES {
        return None;
    }

    let mut samples: Vec<([f64; RANKING_FEATURE_COUNT], f64)> =
        Vec::with_capacity(positives.len() * 3);
    for (from_id, to_id) in positives {
        let Some(from) = library_by_id
            .get(&from_id)
            .and_then(|index| library.get(*index))
        else {
            continue;
        };
        let Some(to) = library_by_id
            .get(&to_id)
            .and_then(|index| library.get(*index))
        else {
            continue;
        };
        let Some(from_features) = analysis.get(&from_id).and_then(|e| e.features.as_deref()) else {
            continue;
        };
        let Some(to_features) = analysis.get(&to_id).and_then(|e| e.features.as_deref()) else {
            continue;
        };
        let from_vector = space.vector_for(from_id, from_features);
        let to_vector = space.vector_for(to_id, to_features);
        samples.push((
            ranking_features(
                from,
                to,
                distance(metric, from, to, &from_vector, &to_vector),
                history.entries.get(&to_id),
            ),
            1.0,
        ));

        let outgoing = history.transitions.get(&from_id);
        let seed = from_id.wrapping_mul(31).wrapping_add(to_id) as i32;
        let mut random = XorWowRandom::from_seed(seed);
        let mut added = 0;
        let mut attempts = 0;
        while added < RANKING_NEGATIVES_PER_POSITIVE && attempts < 20 {
            attempts += 1;
            let index = random.next_int_bound(library.len() as i32) as usize;
            let Some(negative) = library.get(index) else {
                continue;
            };
            if negative.id == from_id
                || outgoing.is_some_and(|edges| edges.contains_key(&negative.id))
                || !is_recommendable(negative, history, use_negative_feedback)
            {
                continue;
            }
            let Some(negative_features) = analysis
                .get(&negative.id)
                .and_then(|e| e.features.as_deref())
            else {
                continue;
            };
            let negative_vector = space.vector_for(negative.id, negative_features);
            samples.push((
                ranking_features(
                    from,
                    negative,
                    distance(metric, from, negative, &from_vector, &negative_vector),
                    history.entries.get(&negative.id),
                ),
                0.0,
            ));
            added += 1;
        }
    }
    train_logistic_weights(&samples)
}

/// Shared relevance used by both rerankers.
#[must_use]
pub(crate) fn relevance_of(track: &ScoredTrack, now_ms: i64, use_negative_feedback: bool) -> f64 {
    -track.distance
        + TRANSITION_SCORE_WEIGHT * track.transition_score
        + LEARNED_SCORE_WEIGHT * track.learned_score
        + EXPLORATION_SCORE_WEIGHT * track.exploration_score
        - personalization_penalty(
            track.listening_stats.as_ref(),
            now_ms,
            use_negative_feedback,
        )
}

/// Relevance-only control: same artist cap, no MMR diversity penalty.
pub(crate) fn rerank_by_relevance(
    scored: &[ScoredTrack],
    count: usize,
    max_tracks_per_artist: Option<usize>,
    now_ms: i64,
    use_negative_feedback: bool,
) -> Vec<RecommendationItem> {
    let mut ordered: Vec<(usize, f64)> = scored
        .iter()
        .enumerate()
        .map(|(index, track)| (index, relevance_of(track, now_ms, use_negative_feedback)))
        .collect();
    // Stable descending sort: ties keep the candidate order, like Kotlin.
    ordered.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut artist_counts: HashMap<String, usize> = HashMap::new();
    let mut selected = Vec::with_capacity(count);
    for (index, relevance) in ordered {
        if selected.len() >= count {
            break;
        }
        let candidate = &scored[index];
        let artists = candidate.artist_names.as_slice();
        if let Some(max) = max_tracks_per_artist {
            if artists
                .iter()
                .any(|artist| artist_counts.get(artist).copied().unwrap_or(0) >= max)
            {
                continue;
            }
        }
        for artist in artists {
            *artist_counts.entry(artist.clone()).or_insert(0) += 1;
        }
        selected.push(RecommendationItem {
            track_id: candidate.track_id,
            distance: candidate.distance,
            relevance,
            is_seed: false,
        });
    }
    selected
}

/// Explicit MMR reranking.
pub(crate) fn rerank_diverse(
    scored: &[ScoredTrack],
    count: usize,
    max_tracks_per_artist: Option<usize>,
    context_tracks: &[&TrackMeta],
    now_ms: i64,
    use_negative_feedback: bool,
) -> Vec<RecommendationItem> {
    if count == 0 || scored.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<ScoredTrack> = scored.to_vec();
    sorted.sort_by(|a, b| {
        relevance_of(b, now_ms, use_negative_feedback)
            .partial_cmp(&relevance_of(a, now_ms, use_negative_feedback))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let relevances: Vec<f64> = sorted
        .iter()
        .map(|track| relevance_of(track, now_ms, use_negative_feedback))
        .collect();
    let min_relevance = relevances.iter().copied().fold(f64::INFINITY, f64::min);
    let max_relevance = relevances.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = {
        let span = max_relevance - min_relevance;
        if span > 0.0 && span.is_finite() {
            span
        } else {
            1.0
        }
    };
    let normalized_relevance: Vec<f64> = relevances
        .iter()
        .map(|relevance| (relevance - min_relevance) / span)
        .collect();

    // Resolve artist/album/genre strings to compact integer ids once.
    let mut artist_ids: HashMap<String, usize> = HashMap::new();
    let mut album_ids: HashMap<AlbumKey, usize> = HashMap::new();
    let mut genre_ids: HashMap<String, usize> = HashMap::new();

    let context_metadata: Vec<DiversityMetadata> = context_tracks
        .iter()
        .map(|track| DiversityMetadata {
            artist_ids: track
                .artists
                .iter()
                .map(|name| {
                    let next = artist_ids.len();
                    *artist_ids.entry(name.clone()).or_insert(next)
                })
                .collect(),
            album_id: track.album_key().map(|key| {
                let next = album_ids.len();
                *album_ids.entry(key).or_insert(next)
            }),
            genre_ids: track
                .genres
                .iter()
                .map(|name| {
                    let next = genre_ids.len();
                    *genre_ids.entry(name.clone()).or_insert(next)
                })
                .collect(),
        })
        .collect();

    let candidate_count = sorted.len();
    let mut candidate_artist_ids: Vec<Vec<usize>> = Vec::with_capacity(candidate_count);
    let mut candidate_genre_ids: Vec<Vec<usize>> = Vec::with_capacity(candidate_count);
    let mut candidate_album_ids: Vec<Option<usize>> = Vec::with_capacity(candidate_count);
    for candidate in &sorted {
        candidate_artist_ids.push(
            candidate
                .artist_names
                .iter()
                .map(|name| {
                    let next = artist_ids.len();
                    *artist_ids.entry(name.clone()).or_insert(next)
                })
                .collect(),
        );
        candidate_genre_ids.push(
            candidate
                .genre_names
                .iter()
                .map(|name| {
                    let next = genre_ids.len();
                    *genre_ids.entry(name.clone()).or_insert(next)
                })
                .collect(),
        );
        candidate_album_ids.push(candidate.album_key.as_ref().map(|key| {
            let next = album_ids.len();
            *album_ids.entry(key.clone()).or_insert(next)
        }));
    }

    let mut selected = vec![false; candidate_count];
    let mut selected_tracks = Vec::with_capacity(count);
    let mut selected_artist = vec![false; artist_ids.len()];
    let mut selected_album = vec![false; album_ids.len()];
    let mut selected_genre_counts = vec![0usize; genre_ids.len()];
    let mut artist_counts = vec![0usize; artist_ids.len()];

    let mut add_context_metadata = |metadata: &DiversityMetadata, count_artist: bool| {
        for id in &metadata.artist_ids {
            selected_artist[*id] = true;
            if count_artist {
                artist_counts[*id] += 1;
            }
        }
        if let Some(album) = metadata.album_id {
            selected_album[album] = true;
        }
        for id in &metadata.genre_ids {
            selected_genre_counts[*id] += 1;
        }
    };
    for metadata in &context_metadata {
        add_context_metadata(metadata, false);
    }
    drop(add_context_metadata);

    while selected_tracks.len() < count {
        let mut best_index: Option<usize> = None;
        let mut best_score = f64::NEG_INFINITY;
        for index in 0..candidate_count {
            if selected[index] {
                continue;
            }
            if let Some(max) = max_tracks_per_artist {
                if candidate_artist_ids[index]
                    .iter()
                    .any(|artist| artist_counts[*artist] >= max)
                {
                    continue;
                }
            }
            let mut similarity = 0.0;
            if candidate_artist_ids[index]
                .iter()
                .any(|artist| selected_artist[*artist])
            {
                similarity += MMR_ARTIST_WEIGHT;
            }
            if let Some(album) = candidate_album_ids[index] {
                if selected_album[album] {
                    similarity += MMR_ALBUM_WEIGHT;
                }
            }
            let genre_ids_for_candidate = &candidate_genre_ids[index];
            if !genre_ids_for_candidate.is_empty() {
                let shared = genre_ids_for_candidate
                    .iter()
                    .filter(|genre| selected_genre_counts[**genre] > 0)
                    .count();
                similarity +=
                    MMR_GENRE_WEIGHT * shared as f64 / genre_ids_for_candidate.len() as f64;
            }
            let score = MMR_LAMBDA * normalized_relevance[index] - (1.0 - MMR_LAMBDA) * similarity;
            if best_index.is_none() || score > best_score {
                best_index = Some(index);
                best_score = score;
            }
        }
        let Some(best_index) = best_index else {
            break;
        };
        selected[best_index] = true;
        let track = &sorted[best_index];
        selected_tracks.push(RecommendationItem {
            track_id: track.track_id,
            distance: track.distance,
            relevance: relevances[best_index],
            is_seed: false,
        });
        for id in &candidate_artist_ids[best_index] {
            selected_artist[*id] = true;
            artist_counts[*id] += 1;
        }
        if let Some(album) = candidate_album_ids[best_index] {
            selected_album[album] = true;
        }
        for id in &candidate_genre_ids[best_index] {
            selected_genre_counts[*id] += 1;
        }
    }
    selected_tracks
}

#[derive(Debug, Clone)]
struct DiversityMetadata {
    artist_ids: Vec<usize>,
    album_id: Option<usize>,
    genre_ids: Vec<usize>,
}

/// Personalization penalty applied to a candidate's relevance.
#[must_use]
pub fn personalization_penalty(
    stats: Option<&TrackListeningStats>,
    now_ms: i64,
    use_negative_feedback: bool,
) -> f64 {
    let Some(stats) = stats else {
        return 0.0;
    };
    let mut penalty = 0.0;
    if stats.last_played_at > 0
        && now_ms >= stats.last_played_at
        && now_ms - stats.last_played_at < RECENT_PLAY_COOLDOWN_MILLIS
    {
        penalty += RECENT_PLAY_PENALTY;
    }
    if stats.skip_count > 0 {
        let attempts = stats.play_count + stats.skip_count;
        penalty += f64::from(stats.skip_count) / f64::from(attempts.max(1)) * SKIP_RATE_PENALTY;
    }
    if stats.play_count > 0 {
        let completion = f64::from(stats.average_completion());
        if completion < 0.5 {
            penalty += (0.5 - completion) * COMPLETION_LOW_PENALTY;
        } else if completion > 0.8 {
            penalty -= (completion - 0.8) * COMPLETION_HIGH_BONUS;
        }
    }
    if use_negative_feedback && stats.disliked {
        penalty += DISLIKE_PENALTY;
    }
    penalty -= f64::from(stats.play_count.min(10)) * PLAY_COUNT_BONUS;
    penalty
}

/// Set of ids for O(1) exclusion.
pub(crate) fn id_set(ids: &[i64]) -> HashSet<i64> {
    ids.iter().copied().collect()
}
