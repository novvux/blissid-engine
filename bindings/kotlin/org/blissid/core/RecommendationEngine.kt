// SPDX-License-Identifier: GPL-3.0-or-later
package org.blissid.core

import kotlinx.serialization.json.Json

/** Raw JNI entry points implemented by `libblissid_uniffi.so`. */
internal object NativeEngine {
    init {
        System.loadLibrary("blissid_uniffi")
    }

    external fun nativeCreate(
        libraryJson: String,
        analysisJson: String,
        configJson: String,
    ): Long

    external fun nativeDestroy(handle: Long)
    external fun nativeRecommend(handle: Long, requestJson: String): String?
    external fun nativeRecommendFromSeeds(handle: Long, requestJson: String): String?
    external fun nativeClusterTracksByMood(handle: Long, requestJson: String): String?
    external fun nativeSelectDailyMixSeeds(handle: Long, requestJson: String): String?
    external fun nativeExportPortable(handle: Long): String?
    external fun nativeIntegratePortable(
        handle: Long,
        portableJson: String,
        libraryJson: String,
    ): String?
}

/**
 * A long-lived recommendation engine. Build it once from an immutable library
 * and analysis snapshot, then query it in batches. Close it when the snapshot
 * is discarded.
 */
class RecommendationEngine(
    library: List<TrackMeta>,
    analysis: List<FeatureEntry>,
    config: EngineConfig = EngineConfig(),
) : AutoCloseable {
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    private var handle: Long =
        NativeEngine.nativeCreate(
            json.encodeToString(library),
            json.encodeToString(analysis),
            json.encodeToString(config),
        )

    init {
        check(handle != 0L) { "blissid: could not create recommendation engine" }
    }

    @Synchronized
    fun recommend(request: RecommendRequest): List<RecommendationItem> =
        decode(NativeEngine.nativeRecommend(requireHandle(), json.encodeToString(request)))

    @Synchronized
    fun recommendFromSeeds(request: SeedsRequest): List<RecommendationItem> =
        decode(NativeEngine.nativeRecommendFromSeeds(requireHandle(), json.encodeToString(request)))

    @Synchronized
    fun clusterTracksByMood(request: MoodClusterRequest): List<List<Long>> =
        decode(NativeEngine.nativeClusterTracksByMood(requireHandle(), json.encodeToString(request)))

    @Synchronized
    fun selectDailyMixSeeds(request: DailyMixSeedRequest): List<Long> =
        decode(NativeEngine.nativeSelectDailyMixSeeds(requireHandle(), json.encodeToString(request)))

    @Synchronized
    fun exportPortable(): PortableRecommendations =
        decode(NativeEngine.nativeExportPortable(requireHandle()))

    @Synchronized
    fun integratePortable(
        portable: PortableRecommendations,
        library: List<TrackMeta>,
    ): PortableIntegrationResult =
        decode(
            NativeEngine.nativeIntegratePortable(
                requireHandle(),
                json.encodeToString(portable),
                json.encodeToString(library),
            ),
        )

    @Synchronized
    override fun close() {
        if (handle != 0L) {
            NativeEngine.nativeDestroy(handle)
            handle = 0L
        }
    }

    private fun requireHandle(): Long {
        check(handle != 0L) { "blissid: recommendation engine is closed" }
        return handle
    }

    private inline fun <reified T> decode(value: String?): T {
        checkNotNull(value) { "blissid: native recommendation call failed" }
        return json.decodeFromString(value)
    }
}
