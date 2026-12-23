// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of the Android unit tests to the host-agnostic core.

use blissid_core::ranking::{train_logistic_weights, ucb_exploration_bonus};
use blissid_core::{
    normalize_vectors, Engine, EngineConfig, FeatureEntry, ListeningHistory, MoodClusterRequest,
    RecommendRequest, RecommendationMetric, RecommendationOptions, SeedsRequest,
    TrackListeningStats, TrackMeta, XorWowRandom,
};

fn track(id: i64) -> TrackMeta {
    TrackMeta::new(id)
}

fn track_meta(id: i64, artists: &[&str], genres: &[&str]) -> TrackMeta {
    TrackMeta {
        artists: artists.iter().map(|s| (*s).to_owned()).collect(),
        genres: genres.iter().map(|s| (*s).to_owned()).collect(),
        ..TrackMeta::new(id)
    }
}

fn track_full(id: i64, artists: &[&str], genres: &[&str], album: Option<&str>) -> TrackMeta {
    TrackMeta {
        artists: artists.iter().map(|s| (*s).to_owned()).collect(),
        genres: genres.iter().map(|s| (*s).to_owned()).collect(),
        album: album.map(str::to_owned),
        ..TrackMeta::new(id)
    }
}

fn features(values: &[f64]) -> Vec<f32> {
    (0..20)
        .map(|i| values.get(i).copied().unwrap_or(0.0) as f32)
        .collect()
}

fn analyzed(id: i64, values: &[f64]) -> FeatureEntry {
    FeatureEntry::analyzed(id, features(values))
}

fn engine(tracks: &[TrackMeta], entries: &[FeatureEntry]) -> Engine {
    Engine::new(tracks.to_vec(), entries.to_vec(), EngineConfig::default())
}

fn ids(items: &[blissid_core::RecommendationItem]) -> Vec<i64> {
    items.iter().map(|item| item.track_id).collect()
}

#[test]
fn recommend_identical_features_recommended_first() {
    let tracks = [track(1), track(2), track(3)];
    let entries = [
        analyzed(1, &[1.0, 0.5, -1.0, 2.0]),
        analyzed(2, &[1.0, 0.5, -1.0, 2.0]),
        analyzed(3, &[9.0, 9.0, 9.0, 9.0]),
    ];
    let result = engine(&tracks, &entries).recommend(RecommendRequest::new(1));
    assert_eq!(ids(&result), vec![1, 2, 3]);
}

#[test]
fn recommend_orthogonal_features_ordered_by_distance() {
    let tracks = [track(1), track(2), track(3), track(4)];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[2.0]),
        analyzed(3, &[0.0, 1.0]),
        analyzed(4, &[0.0, 0.0, 3.0]),
    ];
    let result = engine(&tracks, &entries).recommend(RecommendRequest::new(1));
    assert_eq!(ids(&result), vec![1, 2, 3, 4]);
}

#[test]
fn recommend_exclusions_and_unanalyzed_are_skipped() {
    let tracks = [track(1), track(2), track(3), track(4)];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[2.0]),
        analyzed(4, &[3.0]),
    ];
    let mut request = RecommendRequest::new(1);
    request.exclude_ids = vec![2];
    let result = engine(&tracks, &entries).recommend(request);
    assert_eq!(ids(&result), vec![1, 4]);
}

#[test]
fn recommend_seed_without_analysis_returns_empty() {
    let tracks = [track(1), track(2)];
    let entries = [analyzed(2, &[1.0])];
    let result = engine(&tracks, &entries).recommend(RecommendRequest::new(1));
    assert!(result.is_empty());
}

#[test]
fn normalize_constant_feature_zeroed_out() {
    let entries: Vec<FeatureEntry> = (1..=12)
        .map(|id| analyzed(id, &[id as f64, 5.0, 100.0, -3.0]))
        .collect();
    let normalized = normalize_vectors(&entries);
    assert_eq!(normalized.len(), 12);
    for id in 1..=12 {
        let vector = normalized.get(&id).unwrap();
        assert_eq!(vector[1], 0.0);
        assert_eq!(vector[2], 0.0);
        assert_eq!(vector[3], 0.0);
    }
    let values: Vec<f64> = (1..=12)
        .map(|id| f64::from(normalized.get(&id).unwrap()[0]))
        .collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    assert!((mean - 0.0).abs() < 1e-9);
    let variance = values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64 - mean * mean;
    assert!((variance - 1.0).abs() < 1e-6);
}

#[test]
fn recommend_normalized_orders_by_zscored_distance() {
    let mut tracks = vec![track(1)];
    let candidates: Vec<TrackMeta> = (2..=11).map(track).collect();
    tracks.extend(candidates.iter().cloned());
    let mut entries = vec![analyzed(1, &[1.0])];
    for (i, candidate) in candidates.iter().enumerate() {
        entries.push(analyzed(candidate.id, &[(i + 1) as f64]));
    }
    let result = engine(&tracks, &entries).recommend(RecommendRequest::new(1));
    assert_eq!(result[0].track_id, 1);
    assert_eq!(result.len(), candidates.len() + 1);
}

#[test]
fn recommend_artist_blend_same_artist_pushed_down() {
    let tracks = [
        track_meta(1, &["A"], &["Rock"]),
        track_meta(2, &["A"], &["Rock"]),
        track_meta(3, &["B"], &["Rock"]),
    ];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[1.0]),
        analyzed(3, &[1.0, 1.0]),
    ];
    let mut request = RecommendRequest::new(1);
    request.metric = RecommendationMetric::ArtistBlend;
    let result = engine(&tracks, &entries).recommend(request);
    assert_eq!(ids(&result), vec![1, 3, 2]);
}

#[test]
fn recommend_pca_produces_full_result() {
    let mut tracks = vec![track(1)];
    let candidates: Vec<TrackMeta> = (2..=12).map(track).collect();
    tracks.extend(candidates.iter().cloned());
    let mut entries = vec![analyzed(1, &[1.0, 1.0, 1.0, 1.0, 1.0])];
    for candidate in &candidates {
        let id = candidate.id;
        entries.push(analyzed(
            id,
            &[
                id as f64,
                (id % 3) as f64,
                (id % 5) as f64,
                ((id * 7) % 11) as f64,
                0.5,
            ],
        ));
    }
    let mut request = RecommendRequest::new(1);
    request.count = 5;
    request.metric = RecommendationMetric::Pca;
    let result = engine(&tracks, &entries).recommend(request);
    assert_eq!(result.len(), 6);
    assert_eq!(result[0].track_id, 1);
    let result_ids: std::collections::HashSet<i64> =
        result[1..].iter().map(|i| i.track_id).collect();
    let candidate_ids: std::collections::HashSet<i64> = candidates.iter().map(|t| t.id).collect();
    assert!(result_ids.is_subset(&candidate_ids));
}

#[test]
fn recommend_from_seeds_respects_artist_cap() {
    let tracks = [
        track_meta(1, &["A"], &[]),
        track_meta(2, &["A"], &[]),
        track_meta(3, &["A"], &[]),
        track_meta(4, &["A"], &[]),
        track_meta(5, &["B"], &[]),
    ];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[1.0, 0.1]),
        analyzed(3, &[1.0, 0.2]),
        analyzed(4, &[1.0, 0.3]),
        analyzed(5, &[5.0]),
    ];
    let mut request = SeedsRequest::new(vec![1]);
    request.count = 10;
    request.max_tracks_per_artist = 2;
    let result = engine(&tracks, &entries).recommend_from_seeds(request);
    assert_eq!(ids(&result), vec![2, 3, 5]);
}

#[test]
fn recommend_diversity_prefers_different_artist_and_album() {
    let tracks = [
        track_full(1, &["A"], &["Rock"], Some("Album X")),
        track_full(2, &["A"], &["Rock"], Some("Album X")),
        track_full(3, &["B"], &["Rock"], Some("Album Y")),
    ];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[1.0]),
        analyzed(3, &[1.0]),
    ];
    let mut request = RecommendRequest::new(1);
    request.options = RecommendationOptions {
        use_mmr: true,
        ..RecommendationOptions::default()
    };
    let result = engine(&tracks, &entries).recommend(request);
    assert_eq!(ids(&result), vec![1, 3, 2]);
}

#[test]
fn recommend_history_penalizes_recently_played_and_skipped_tracks() {
    let tracks = [track(1), track(2), track(3), track(4)];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[1.0]),
        analyzed(3, &[1.0]),
        analyzed(4, &[1.0]),
    ];
    let now = 10_000_000;
    let mut history = ListeningHistory::new();
    history.entries.insert(
        2,
        TrackListeningStats {
            play_count: 1,
            last_played_at: now - 1_000,
            ..TrackListeningStats::default()
        },
    );
    history.entries.insert(
        3,
        TrackListeningStats {
            skip_count: 5,
            last_skipped_at: now - 100_000,
            ..TrackListeningStats::default()
        },
    );
    let mut request = RecommendRequest::new(1);
    request.history = history;
    request.now_ms = now;
    let result = engine(&tracks, &entries).recommend(request);
    assert_eq!(ids(&result), vec![1, 4, 3, 2]);
}

#[test]
fn recommend_disliked_tracks_and_banned_artists_are_excluded() {
    let tracks = [
        track(1),
        track(2),
        track_meta(3, &["Banned"], &[]),
        track(4),
    ];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[1.0]),
        analyzed(3, &[1.0]),
        analyzed(4, &[1.0]),
    ];
    let mut history = ListeningHistory::new();
    history.set_disliked(2, true);
    history.ban_artist("Banned");
    let mut request = RecommendRequest::new(1);
    request.history = history;
    request.use_negative_feedback = true;
    let result = engine(&tracks, &entries).recommend(request);
    assert_eq!(ids(&result), vec![1, 4]);
}

#[test]
fn recommend_negative_feedback_ignored_when_disabled() {
    let tracks = [track(1), track(2), track_meta(3, &["Banned"], &[])];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[1.0]),
        analyzed(3, &[1.0]),
    ];
    let mut history = ListeningHistory::new();
    history.set_disliked(2, true);
    history.ban_artist("Banned");
    let mut request = RecommendRequest::new(1);
    request.history = history;
    let result = engine(&tracks, &entries).recommend(request);
    let mut sorted = ids(&result);
    sorted.sort_unstable();
    assert_eq!(sorted, vec![1, 2, 3]);
}

#[test]
fn recommend_observed_transition_is_preferred() {
    let tracks = [track(1), track(2), track(3)];
    let entries = [
        analyzed(1, &[1.0]),
        analyzed(2, &[1.0]),
        analyzed(3, &[1.0]),
    ];
    let mut history = ListeningHistory::new();
    for _ in 0..3 {
        history.record_transition(1, 3);
    }
    let mut request = RecommendRequest::new(1);
    request.history = history;
    let result = engine(&tracks, &entries).recommend(request);
    assert_eq!(ids(&result), vec![1, 3, 2]);
}

#[test]
fn recommend_mahalanobis_accounts_for_correlated_features() {
    let mut tracks = vec![track(1)];
    let correlated: Vec<TrackMeta> = (2..=13).map(track).collect();
    tracks.extend(correlated.iter().cloned());
    tracks.push(track(20));
    tracks.push(track(21));
    let mut entries = vec![analyzed(1, &[0.0, 0.0])];
    for (i, item) in correlated.iter().enumerate() {
        let value = 10.0 + i as f64;
        entries.push(analyzed(item.id, &[value, value]));
    }
    entries.push(analyzed(20, &[1.5, 1.5]));
    entries.push(analyzed(21, &[1.0, 0.0]));

    let mut euclidean = RecommendRequest::new(1);
    euclidean.count = 2;
    euclidean.metric = RecommendationMetric::Euclidean;
    let mut mahalanobis = RecommendRequest::new(1);
    mahalanobis.count = 2;
    mahalanobis.metric = RecommendationMetric::Mahalanobis;
    let engine = engine(&tracks, &entries);
    let euclidean = engine.recommend(euclidean);
    let mahalanobis = engine.recommend(mahalanobis);
    assert_eq!(euclidean[1].track_id, 21);
    assert_eq!(mahalanobis[1].track_id, 20);
}

#[test]
fn cluster_tracks_by_mood_groups_separated_moods() {
    let tracks: Vec<TrackMeta> = (1..=30).map(track).collect();
    let centers = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)];
    let entries: Vec<FeatureEntry> = tracks
        .iter()
        .map(|t| {
            let cluster = ((t.id - 1) / 10) as usize;
            let (x, y) = centers[cluster];
            let offset = (t.id % 10) as f64 * 0.01;
            analyzed(t.id, &[x + offset, y + offset])
        })
        .collect();
    let engine = engine(&tracks, &entries);
    let moods = engine.cluster_tracks_by_mood(MoodClusterRequest {
        track_ids: tracks.iter().map(|t| t.id).collect(),
        cluster_count: 3,
        random_seed: 42,
    });
    assert_eq!(moods.len(), 3);
    assert!(moods.iter().all(|mood| mood.len() == 10));
    for mood in &moods {
        let clusters: std::collections::HashSet<i64> =
            mood.iter().map(|id| (id - 1) / 10).collect();
        assert_eq!(clusters.len(), 1);
    }
}

#[test]
fn ucb_exploration_bonus_prefers_underplayed_tracks() {
    let total_attempts = 100;
    let unseen = ucb_exploration_bonus(None, total_attempts);
    let skipped = ucb_exploration_bonus(
        Some(&TrackListeningStats {
            skip_count: 10,
            ..TrackListeningStats::default()
        }),
        total_attempts,
    );
    let played = ucb_exploration_bonus(
        Some(&TrackListeningStats {
            play_count: 50,
            skip_count: 10,
            ..TrackListeningStats::default()
        }),
        total_attempts,
    );
    assert!(unseen > skipped);
    assert!(skipped > played);
    assert_eq!(ucb_exploration_bonus(None, total_attempts), unseen);
}

#[test]
fn every_metric_is_deterministic_for_the_same_inputs() {
    let tracks: Vec<TrackMeta> = (1..=20)
        .map(|id| {
            track_meta(
                id,
                &[&format!("Artist {}", id % 4)],
                &[&format!("Genre {}", id % 3)],
            )
        })
        .collect();
    let entries: Vec<FeatureEntry> = tracks
        .iter()
        .map(|t| {
            analyzed(
                t.id,
                &[
                    (t.id % 5) as f64,
                    (t.id % 7) as f64 * 0.5,
                    t.id as f64 * 0.1,
                ],
            )
        })
        .collect();
    let mut history = ListeningHistory::new();
    history.record_transition(1, 2);
    history.record_transition(1, 3);
    history.record_transition(2, 4);
    history.record_play(5, 1_000, 1.0);
    history.record_skip(6, 2_000);
    let engine = engine(&tracks, &entries);
    for metric in RecommendationMetric::ALL {
        let mut request = RecommendRequest::new(1);
        request.count = 10;
        request.metric = metric;
        request.history = history.clone();
        request.now_ms = 50_000;
        let first = engine.recommend(request.clone());
        let second = engine.recommend(request);
        assert_eq!(ids(&second), ids(&first), "metric {metric:?}");
    }
}

#[test]
fn every_metric_returns_seed_first_and_no_duplicates() {
    let tracks: Vec<TrackMeta> = (1..=12).map(track).collect();
    let entries: Vec<FeatureEntry> = tracks
        .iter()
        .map(|t| analyzed(t.id, &[t.id as f64]))
        .collect();
    let engine = engine(&tracks, &entries);
    for metric in RecommendationMetric::ALL {
        let mut request = RecommendRequest::new(1);
        request.count = 50;
        request.metric = metric;
        let result = engine.recommend(request);
        assert_eq!(result[0].track_id, 1, "metric {metric:?}");
        let unique: std::collections::HashSet<i64> = ids(&result).into_iter().collect();
        assert_eq!(unique.len(), result.len(), "metric {metric:?}");
        assert_eq!(result.len(), tracks.len(), "metric {metric:?}");
    }
}

#[test]
fn every_metric_recovers_synthetic_mood_clusters() {
    let centers = [(0.0, 0.0), (8.0, 0.0), (0.0, 8.0)];
    let tracks: Vec<TrackMeta> = (0..30)
        .map(|i| {
            track_meta(
                1 + i,
                &[&format!("Artist {i}")],
                &[&format!("Genre {}", i / 10)],
            )
        })
        .collect();
    let entries: Vec<FeatureEntry> = tracks
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let (x, y) = centers[i / 10];
            let offset = (i % 10) as f64 * 0.05;
            analyzed(t.id, &[x + offset, y + offset])
        })
        .collect();
    let engine = engine(&tracks, &entries);
    for metric in RecommendationMetric::ALL {
        let mut request = RecommendRequest::new(1);
        request.count = 9;
        request.metric = metric;
        let result = engine.recommend(request);
        let same_cluster = result[1..]
            .iter()
            .filter(|item| item.track_id <= 10)
            .count();
        assert!(same_cluster >= 7, "metric {metric:?}: {same_cluster}");
    }
}

#[test]
fn cluster_tracks_by_mood_is_deterministic_for_the_same_random_seed() {
    let tracks: Vec<TrackMeta> = (1..=12).map(track).collect();
    let entries: Vec<FeatureEntry> = tracks
        .iter()
        .map(|t| analyzed(t.id, &[t.id as f64 / 3.0, (t.id % 3) as f64]))
        .collect();
    let engine = engine(&tracks, &entries);
    let request = MoodClusterRequest {
        track_ids: tracks.iter().map(|t| t.id).collect(),
        cluster_count: 4,
        random_seed: 7,
    };
    let first = engine.cluster_tracks_by_mood(request.clone());
    let second = engine.cluster_tracks_by_mood(request);
    assert_eq!(second, first);
}

#[test]
fn logistic_training_favors_the_predictive_feature() {
    let samples: Vec<([f64; 6], f64)> = (0..100)
        .map(|i| {
            let positive = i % 2 == 0;
            (
                [1.0, if positive { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0, 0.0],
                if positive { 1.0 } else { 0.0 },
            )
        })
        .collect();
    let weights = train_logistic_weights(&samples).unwrap();
    assert!(weights[1] > 0.0);
}

#[test]
fn xorwow_matches_kotlin() {
    let mut random = XorWowRandom::from_seed(42);
    let ints: Vec<i32> = (0..5).map(|_| random.next_int()).collect();
    assert_eq!(
        ints,
        vec![972016666, 1740578880, -408207414, -112774692, 1162768683]
    );
    let mut random = XorWowRandom::from_seed(42);
    let bounds: Vec<i32> = (0..5).map(|_| random.next_int_bound(30)).collect();
    assert_eq!(bounds, vec![23, 0, 11, 2, 1]);
    let mut random = XorWowRandom::from_seed(42);
    let doubles: Vec<f64> = (0..3).map(|_| random.next_double()).collect();
    assert_eq!(
        doubles,
        vec![0.22631526597231777, 0.9049568172356872, 0.27072817312675046]
    );
}

#[test]
fn engine_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Engine>();
}
