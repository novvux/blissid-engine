// SPDX-License-Identifier: GPL-3.0-or-later
package org.blissid.core

import kotlinx.serialization.Serializable

/** Plain metadata consumed by the recommendation engine (Rust `TrackMeta`). */
@Serializable
data class TrackMeta(
    val id: Long,
    val title: String? = null,
    val artists: List<String> = emptyList(),
    val album: String? = null,
    val albumArtists: List<String> = emptyList(),
    val genres: List<String> = emptyList(),
    val durationMs: Long = 0,
    val version: Long = 0,
    val path: String? = null,
)

/** One analyzed track (Rust `FeatureEntry`). */
@Serializable
data class FeatureEntry(
    val trackId: Long,
    val version: Long = 0,
    val features: List<Float>? = null,
    val failed: Boolean = false,
)

@Serializable
data class TrackListeningStats(
    val playCount: Int = 0,
    val skipCount: Int = 0,
    val lastPlayedAt: Long = 0,
    val lastSkippedAt: Long = 0,
    val completionSum: Float = 0f,
    val disliked: Boolean = false,
)

@Serializable
data class ListeningHistory(
    val entries: Map<Long, TrackListeningStats> = emptyMap(),
    val transitions: Map<Long, Map<Long, Int>> = emptyMap(),
    val bannedArtists: Set<String> = emptySet(),
    val revision: Long = 0,
)

@Serializable
data class RecommendationOptions(
    val useMmr: Boolean = false,
    val useUcb: Boolean = false,
    val useLearnedRanker: Boolean = true,
)

@Serializable
data class EngineConfig(val normalizationMinTracks: Int = 10)

@Serializable
data class RecommendRequest(
    val seedId: Long,
    val excludeIds: List<Long> = emptyList(),
    val count: Int = 50,
    /** EUCLIDEAN, COSINE, PCA, ARTIST_BLEND or MAHALANOBIS. */
    val metric: String = "EUCLIDEAN",
    val history: ListeningHistory = ListeningHistory(),
    val nowMs: Long = 0,
    val useNegativeFeedback: Boolean = false,
    val options: RecommendationOptions = RecommendationOptions(),
)

@Serializable
data class SeedsRequest(
    val seedIds: List<Long>,
    val count: Int = 50,
    val metric: String = "EUCLIDEAN",
    val maxTracksPerArtist: Int = 5,
    val history: ListeningHistory = ListeningHistory(),
    val nowMs: Long = 0,
    val useNegativeFeedback: Boolean = false,
    val options: RecommendationOptions = RecommendationOptions(),
)

@Serializable
data class RecommendationItem(
    val trackId: Long,
    val distance: Double,
    val relevance: Double,
    val isSeed: Boolean,
)

@Serializable
data class MoodClusterRequest(
    val trackIds: List<Long>,
    val clusterCount: Int,
    val randomSeed: Int = 0,
)

@Serializable
data class DailyMixSeedRequest(
    val favoriteIds: List<Long> = emptyList(),
    val history: ListeningHistory = ListeningHistory(),
    val nowMs: Long = 0,
    val epochDay: Long,
    val restockToken: Int = 0,
)

@Serializable
data class PortableTrackRecommendation(
    val title: String,
    val artists: List<String> = emptyList(),
    val album: String? = null,
    val durationMs: Long = 0,
    val features: List<Float>,
)

@Serializable
data class PortableRecommendations(
    val version: Int = 1,
    val tracks: List<PortableTrackRecommendation> = emptyList(),
)

@Serializable
data class PortableIntegrationResult(
    val analysis: List<FeatureEntry>,
    val integrated: Int,
    val skipped: Int,
)
