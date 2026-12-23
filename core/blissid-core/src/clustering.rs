// SPDX-License-Identifier: GPL-3.0-or-later
//! Mood clustering: k-means++ over normalized analysis features.
#![allow(clippy::needless_range_loop)] // The loops mirror the Kotlin indices on purpose.

use indexmap::IndexMap;

use crate::math::{normalize_vectors, squared_distance};
use crate::rng::XorWowRandom;
use crate::types::{FeatureEntry, TrackMeta};

/// Groups `tracks` into `cluster_count` mood clusters with k-means++.
///
/// Each returned list is ordered from the cluster centroid outwards, so the
/// beginning of a mood playlist is its most representative part. Empty
/// clusters are omitted. Results are track ids: hosts resolve them against
/// their own library.
#[must_use]
pub fn cluster_tracks_by_mood(
    tracks: &[TrackMeta],
    analysis: &IndexMap<i64, FeatureEntry>,
    cluster_count: usize,
    random: &mut XorWowRandom,
) -> Vec<Vec<i64>> {
    if cluster_count == 0 {
        return Vec::new();
    }
    let analyzed: Vec<&TrackMeta> = tracks
        .iter()
        .filter(|track| {
            analysis
                .get(&track.id)
                .is_some_and(|entry| entry.features.is_some())
        })
        .collect();
    if analyzed.is_empty() {
        return Vec::new();
    }
    let entries: Vec<FeatureEntry> = analyzed
        .iter()
        .map(|track| FeatureEntry {
            track_id: track.id,
            version: 0,
            features: analysis.get(&track.id).and_then(|e| e.features.clone()),
            failed: false,
        })
        .collect();
    let normalized = normalize_vectors(&entries);
    let tracks_by_id: IndexMap<i64, &TrackMeta> =
        analyzed.iter().map(|track| (track.id, *track)).collect();
    let points: Vec<(i64, Vec<f32>)> = analyzed
        .iter()
        .filter_map(|track| normalized.get(&track.id).map(|v| (track.id, v.clone())))
        .collect();
    if points.is_empty() {
        return Vec::new();
    }

    let k = cluster_count.min(points.len());
    let assignments = k_means_plus_plus(&points, k, random, 15);
    let dimension = points[0].1.len();
    let mut sums = vec![vec![0.0f64; dimension]; k];
    let mut counts = vec![0usize; k];
    let point_by_id: IndexMap<i64, Vec<f32>> = points.iter().cloned().collect();
    for (id, cluster) in &assignments {
        let Some(vector) = point_by_id.get(id) else {
            continue;
        };
        counts[*cluster] += 1;
        for index in 0..dimension.min(vector.len()) {
            sums[*cluster][index] += f64::from(vector[index]);
        }
    }
    let centroids: Vec<Vec<f32>> = (0..k)
        .map(|cluster| {
            (0..dimension)
                .map(|index| {
                    if counts[cluster] == 0 {
                        0.0
                    } else {
                        (sums[cluster][index] / counts[cluster] as f64) as f32
                    }
                })
                .collect()
        })
        .collect();

    (0..k)
        .filter_map(|cluster| {
            let mut members: Vec<i64> = assignments
                .iter()
                .filter(|(_, value)| **value == cluster)
                .map(|(id, _)| *id)
                .collect();
            if members.is_empty() {
                return None;
            }
            members.sort_by(|a, b| {
                let da = point_by_id
                    .get(a)
                    .map_or(f64::INFINITY, |v| squared_distance(v, &centroids[cluster]));
                let db = point_by_id
                    .get(b)
                    .map_or(f64::INFINITY, |v| squared_distance(v, &centroids[cluster]));
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            });
            Some(
                members
                    .into_iter()
                    .filter_map(|id| tracks_by_id.get(&id).map(|track| track.id))
                    .collect(),
            )
        })
        .collect()
}

/// k-means++ seeding followed by Lloyd iterations. Returns track id -> cluster.
fn k_means_plus_plus(
    points: &[(i64, Vec<f32>)],
    k: usize,
    random: &mut XorWowRandom,
    iterations: usize,
) -> IndexMap<i64, usize> {
    if points.is_empty() || k == 0 {
        return IndexMap::new();
    }
    let mut centroids: Vec<Vec<f32>> = Vec::new();
    centroids.push(
        points[random.next_int_bound(points.len() as i32) as usize]
            .1
            .clone(),
    );
    let mut nearest_distances = vec![f64::MAX; points.len()];
    while centroids.len() < k {
        let mut total = 0.0;
        for index in 0..points.len() {
            let distance = squared_distance(&points[index].1, centroids.last().unwrap());
            if distance < nearest_distances[index] {
                nearest_distances[index] = distance;
            }
            total += nearest_distances[index];
        }
        if total <= 0.0 {
            centroids.push(
                points[random.next_int_bound(points.len() as i32) as usize]
                    .1
                    .clone(),
            );
            continue;
        }
        let mut target = random.next_double() * total;
        let mut chosen = points.len() - 1;
        for (index, nearest) in nearest_distances.iter().enumerate() {
            target -= nearest;
            if target <= 0.0 {
                chosen = index;
                break;
            }
        }
        centroids.push(points[chosen].1.clone());
    }

    let mut assignments = vec![-1i32; points.len()];
    for _ in 0..iterations {
        let mut changed = false;
        for index in 0..points.len() {
            let mut best = 0;
            let mut best_distance = f64::MAX;
            for cluster in 0..centroids.len() {
                let distance = squared_distance(&points[index].1, &centroids[cluster]);
                if distance < best_distance {
                    best_distance = distance;
                    best = cluster;
                }
            }
            if assignments[index] != best as i32 {
                assignments[index] = best as i32;
                changed = true;
            }
        }
        // Kotlin `return@repeat`: skip the centroid update, continue iterating.
        if !changed {
            continue;
        }
        let mut sums = vec![vec![0.0f64; points[0].1.len()]; centroids.len()];
        let mut counts = vec![0usize; centroids.len()];
        for index in 0..points.len() {
            let cluster = assignments[index] as usize;
            counts[cluster] += 1;
            for dimension in 0..points[index].1.len().min(sums[cluster].len()) {
                sums[cluster][dimension] += f64::from(points[index].1[dimension]);
            }
        }
        for cluster in 0..centroids.len() {
            if counts[cluster] == 0 {
                centroids[cluster] = points[random.next_int_bound(points.len() as i32) as usize]
                    .1
                    .clone();
            } else {
                for dimension in 0..centroids[cluster].len() {
                    centroids[cluster][dimension] =
                        (sums[cluster][dimension] / counts[cluster] as f64) as f32;
                }
            }
        }
    }
    points
        .iter()
        .enumerate()
        .map(|(index, point)| (point.0, assignments[index] as usize))
        .collect()
}
