// SPDX-License-Identifier: GPL-3.0-or-later
//! Weighted sampling and Daily mix seed selection.

use indexmap::IndexMap;

use crate::constants::{DAILY_MIX_RECENT_WINDOW_MILLIS, DAILY_MIX_SEED_COUNT};
use crate::rng::XorWowRandom;
use crate::types::{FeatureEntry, ListeningHistory, TrackMeta};

/// A Daily mix seed candidate with its sampling weight and optional features.
#[derive(Debug, Clone, PartialEq)]
pub struct SeedCandidate {
    pub track_id: i64,
    pub weight: f64,
    pub features: Option<Vec<f32>>,
}

/// Weighted sampling without replacement.
#[must_use]
pub fn weighted_sample(
    candidates: &[SeedCandidate],
    count: usize,
    random: &mut XorWowRandom,
) -> Vec<i64> {
    let mut pool = candidates.to_vec();
    let mut result = Vec::new();
    for _ in 0..count.min(pool.len()) {
        let total: f64 = pool.iter().map(|candidate| candidate.weight).sum();
        let mut target = random.next_double() * total;
        let mut selected_index = pool.len() - 1;
        for (index, candidate) in pool.iter().enumerate() {
            target -= candidate.weight;
            if target <= 0.0 {
                selected_index = index;
                break;
            }
        }
        result.push(pool.remove(selected_index).track_id);
    }
    result
}

/// Deterministic Daily mix RNG seed (`epochDay * 31 + restockToken`).
#[must_use]
pub fn daily_mix_seed(epoch_day: i64, restock_token: i32) -> i64 {
    epoch_day * 31 + i64::from(restock_token)
}

/// Picks deterministic Daily mix seeds from favorites and recent listening
/// history. Favorites and heavily played tracks get more weight, skipped
/// tracks less. Returns track ids in sampling order.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn select_daily_mix_seeds(
    favorites: &[TrackMeta],
    library: &[TrackMeta],
    library_by_id: &IndexMap<i64, usize>,
    history: &ListeningHistory,
    now_ms: i64,
    epoch_day: i64,
    restock_token: i32,
    analysis: &IndexMap<i64, FeatureEntry>,
) -> Vec<i64> {
    let mut candidates: IndexMap<i64, &TrackMeta> = IndexMap::new();
    for track in favorites {
        candidates.insert(track.id, track);
    }
    let favorite_ids: std::collections::HashSet<i64> = favorites.iter().map(|t| t.id).collect();
    for (id, stats) in &history.entries {
        if stats.last_played_at > 0 && stats.play_count > 0 {
            if let Some(index) = library_by_id.get(id) {
                if let Some(track) = library.get(*index) {
                    candidates.entry(*id).or_insert(track);
                }
            }
        }
    }
    if candidates.is_empty() {
        return Vec::new();
    }

    let weighted: Vec<SeedCandidate> = candidates
        .values()
        .map(|track| {
            let stats = history.entries.get(&track.id);
            let mut weight = if favorite_ids.contains(&track.id) {
                2.0
            } else {
                0.5
            };
            if let Some(stats) = stats {
                weight += f64::from(stats.play_count.min(20)) * 0.25;
                weight -= f64::from(stats.skip_count.min(10)) * 0.2;
                if stats.last_played_at > 0
                    && now_ms >= stats.last_played_at
                    && now_ms - stats.last_played_at < DAILY_MIX_RECENT_WINDOW_MILLIS
                {
                    weight += 0.75;
                }
            }
            SeedCandidate {
                track_id: track.id,
                weight: weight.max(0.1),
                features: analysis
                    .get(&track.id)
                    .and_then(|entry| entry.features.clone()),
            }
        })
        .collect();

    let mut rng = XorWowRandom::from_long_seed(daily_mix_seed(epoch_day, restock_token));
    weighted_sample(&weighted, DAILY_MIX_SEED_COUNT, &mut rng)
}
