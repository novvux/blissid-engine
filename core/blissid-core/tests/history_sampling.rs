// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `ListeningHistoryTest` (host-independent parts) and
//! `AnalysisSamplingTest`.

use blissid_core::{
    compute_analysis_sampling_policy, daily_mix_seed, plan_analysis_windows, weighted_sample,
    AnalysisSamplingPolicy, Engine, EngineConfig, FeatureEntry, ListeningHistory, RecommendRequest,
    SeedCandidate, TrackMeta, XorWowRandom,
};

#[test]
fn record_play_and_skip_update_stats_and_revision() {
    let mut history = ListeningHistory::new();
    history.record_play(10, 1_000, 1.0);
    history.record_play(10, 2_000, 0.5);
    history.record_skip(20, 3_000);
    assert_eq!(history.revision, 3);
    let stats = &history.entries[&10];
    assert_eq!(stats.play_count, 2);
    assert_eq!(stats.last_played_at, 2_000);
    assert_eq!(stats.completion_sum, 1.5);
    assert_eq!(stats.average_completion(), 0.75);
    let skipped = &history.entries[&20];
    assert_eq!(skipped.skip_count, 1);
    assert_eq!(skipped.last_skipped_at, 3_000);
}

#[test]
fn transitions_ignore_self_loops_and_count_repeats() {
    let mut history = ListeningHistory::new();
    history.record_transition(1, 2);
    history.record_transition(1, 2);
    history.record_transition(2, 1);
    history.record_transition(3, 3);
    assert_eq!(history.transitions[&1][&2], 2);
    assert_eq!(history.transitions[&2][&1], 1);
    assert!(!history.transitions.contains_key(&3));
    assert_eq!(history.revision, 3);
}

#[test]
fn dislikes_and_artist_bans_are_recorded() {
    let mut history = ListeningHistory::new();
    history.set_disliked(7, true);
    history.ban_artist("Artist");
    history.ban_artist("Artist");
    history.unban_artist("Artist");
    assert!(history.entries[&7].disliked);
    assert!(history.banned_artists.is_empty());
    assert_eq!(history.revision, 3);
}

#[test]
fn policy_scales_with_worker_budget() {
    let low = compute_analysis_sampling_policy(1);
    let mid = compute_analysis_sampling_policy(3);
    let high = compute_analysis_sampling_policy(4);
    assert_eq!(
        low,
        AnalysisSamplingPolicy {
            moment_count: 4,
            moment_duration_ms: 10_000
        }
    );
    assert!(mid.total_duration_ms() > low.total_duration_ms());
    assert!(high.total_duration_ms() > mid.total_duration_ms());
    assert_eq!(low.total_duration_ms(), 40_000);
}

#[test]
fn short_track_is_analyzed_in_full() {
    let policy = AnalysisSamplingPolicy {
        moment_count: 4,
        moment_duration_ms: 10_000,
    };
    let windows = plan_analysis_windows(25_000, policy);
    assert_eq!(windows.len(), 1);
    assert_eq!(windows[0].start_ms, 0);
    assert_eq!(windows[0].duration_ms, 25_000);
}

#[test]
fn unknown_duration_falls_back_to_opening_moments() {
    let policy = AnalysisSamplingPolicy {
        moment_count: 4,
        moment_duration_ms: 10_000,
    };
    let windows = plan_analysis_windows(0, policy);
    assert_eq!(windows.len(), 1);
    assert_eq!(windows[0].start_ms, 0);
    assert_eq!(windows[0].duration_ms, 40_000);
}

#[test]
fn long_track_samples_distributed_non_overlapping_moments() {
    let policy = AnalysisSamplingPolicy {
        moment_count: 4,
        moment_duration_ms: 10_000,
    };
    let duration = 60 * 60 * 1000;
    let windows = plan_analysis_windows(duration, policy);
    assert_eq!(windows.len(), 4);
    assert!(windows.iter().all(|w| w.duration_ms == 10_000));
    assert!(windows[0].start_ms >= 0);
    assert!(windows[3].start_ms + windows[3].duration_ms <= duration);
    for i in 1..windows.len() {
        assert!(windows[i].start_ms >= windows[i - 1].start_ms + windows[i - 1].duration_ms);
    }
    assert!(windows[0].start_ms < 10 * 60 * 1000);
    assert!(windows[3].start_ms > 40 * 60 * 1000);
}

#[test]
fn multi_hour_track_still_uses_bounded_work() {
    let policy = AnalysisSamplingPolicy {
        moment_count: 5,
        moment_duration_ms: 15_000,
    };
    let duration = 600 * 60 * 1000;
    let windows = plan_analysis_windows(duration, policy);
    assert_eq!(windows.len(), 5);
    assert_eq!(
        windows.iter().map(|w| w.duration_ms).sum::<i64>(),
        policy.total_duration_ms()
    );
    assert!(windows[0].start_ms < 90 * 60 * 1000);
    assert!(windows[4].start_ms > 500 * 60 * 1000);
}

#[test]
fn weighted_sample_is_deterministic_and_unique() {
    let candidates: Vec<SeedCandidate> = (1..=6)
        .map(|id| SeedCandidate {
            track_id: id,
            weight: id as f64,
            features: None,
        })
        .collect();
    let first = weighted_sample(
        &candidates,
        4,
        &mut XorWowRandom::from_long_seed(daily_mix_seed(100, 3)),
    );
    let second = weighted_sample(
        &candidates,
        4,
        &mut XorWowRandom::from_long_seed(daily_mix_seed(100, 3)),
    );
    assert_eq!(first, second);
    let unique: std::collections::HashSet<i64> = first.iter().copied().collect();
    assert_eq!(unique.len(), 4);
}

#[test]
fn huge_history_is_bounded_and_usable() {
    let mut history = ListeningHistory::new();
    for i in 0..12_000i64 {
        history.record_play(i % 5_000, i, 0.5);
    }
    assert!(history.entries.len() <= 10_000);
    for i in 0..3_000i64 {
        history.record_transition(i % 2_500, (i + 1) % 2_500);
    }
    assert!(history.transitions.len() <= 2_000);
    let tracks: Vec<TrackMeta> = (0..20).map(TrackMeta::new).collect();
    let entries: Vec<FeatureEntry> = tracks
        .iter()
        .map(|track| FeatureEntry::analyzed(track.id, vec![track.id as f32, 1.0]))
        .collect();
    let engine = Engine::new(tracks, entries, EngineConfig::default());
    let mut request = RecommendRequest::new(0);
    request.history = history;
    request.now_ms = 20_000;
    let result = engine.recommend(request);
    assert_eq!(result.first().map(|item| item.track_id), Some(0));
}
