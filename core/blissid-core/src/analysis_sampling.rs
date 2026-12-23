// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure window planning shared by the Android analyzer and the companion.

use crate::constants::MAX_TRACK_DURATION_MS;

/// A slice of a track, relative to its start, that is decoded and analyzed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalysisWindow {
    pub start_ms: i64,
    pub duration_ms: i64,
}

/// How many moments are sampled from each track and how long each moment is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalysisSamplingPolicy {
    pub moment_count: usize,
    pub moment_duration_ms: i64,
}

impl AnalysisSamplingPolicy {
    /// Total audio budget per track.
    #[must_use]
    pub fn total_duration_ms(&self) -> i64 {
        self.moment_count as i64 * self.moment_duration_ms
    }
}

/// Sampling policy derived from the analysis worker budget.
#[must_use]
pub fn compute_analysis_sampling_policy(max_workers: usize) -> AnalysisSamplingPolicy {
    match max_workers {
        0 | 1 => AnalysisSamplingPolicy {
            moment_count: 4,
            moment_duration_ms: 10_000,
        },
        2 => AnalysisSamplingPolicy {
            moment_count: 4,
            moment_duration_ms: 12_000,
        },
        3 => AnalysisSamplingPolicy {
            moment_count: 4,
            moment_duration_ms: 15_000,
        },
        _ => AnalysisSamplingPolicy {
            moment_count: 5,
            moment_duration_ms: 15_000,
        },
    }
}

/// Builds the audio windows for a track. Short tracks are analyzed in full.
/// Longer tracks are sampled at evenly spaced moments across their duration so
/// the opening silence or intro does not dominate the feature vector.
#[must_use]
pub fn plan_analysis_windows(
    track_duration_ms: i64,
    policy: AnalysisSamplingPolicy,
) -> Vec<AnalysisWindow> {
    let total_ms = policy.total_duration_ms();
    if track_duration_ms <= 0 {
        // Duration is unknown: fall back to analyzing the opening moments.
        return vec![AnalysisWindow {
            start_ms: 0,
            duration_ms: total_ms,
        }];
    }
    if track_duration_ms as u64 > MAX_TRACK_DURATION_MS {
        return vec![AnalysisWindow {
            start_ms: 0,
            duration_ms: total_ms,
        }];
    }
    if track_duration_ms <= total_ms {
        return vec![AnalysisWindow {
            start_ms: 0,
            duration_ms: track_duration_ms,
        }];
    }
    let count = policy.moment_count as i64;
    let moment_ms = policy.moment_duration_ms;
    (0..count)
        .map(|index| {
            // Center each window in an equal-sized bin of the track.
            let bin_center_ms = track_duration_ms * (2 * index + 1) / (2 * count);
            let start_ms =
                (bin_center_ms - moment_ms / 2).clamp(0, (track_duration_ms - moment_ms).max(0));
            AnalysisWindow {
                start_ms,
                duration_ms: moment_ms,
            }
        })
        .collect()
}
