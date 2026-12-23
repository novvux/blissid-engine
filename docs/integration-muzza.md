<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Integrating blissid-core into a Muzza fork (Android / Kotlin)

This guide adds the Rust recommendation engine to a fork of
[Muzza](https://github.com/Maloy-Android/Muzza), a GPL-3.0 Material 3 YouTube
Music client. Muzza stays the owner of UI, playback, library scanning and
persistence; the engine only receives metadata, feature vectors and listening
history.

## 1. What you get

```
org.blissid.core.RecommendationEngine   // long-lived engine handle
org.blissid.core.TrackMeta             // id, title, artists, album, genres, ...
org.blissid.core.FeatureEntry          // trackId, version, 23 floats or null
org.blissid.core.ListeningHistory      // play/skip/transition stats
org.blissid.core.RecommendRequest      // metric, count, nowMs, options
org.blissid.core.RecommendationItem    // trackId, distance, relevance, isSeed
```

The engine is immutable per snapshot. Build it once when the library or
analysis changes, keep it in a repository/ViewModel, and query it for every
radio or Daily mix rebuild. Do not create one engine per track.

## 2. Module layout

Copy the binding sources and build the native libraries:

```
your-muzza-fork/
  blissid/
    build.gradle.kts
    src/main/AndroidManifest.xml
    src/main/java/org/blissid/core/Models.kt
    src/main/java/org/blissid/core/RecommendationEngine.kt
    src/main/jniLibs/
      arm64-v8a/libblissid_uniffi.so
      armeabi-v7a/libblissid_uniffi.so
      x86/libblissid_uniffi.so
      x86_64/libblissid_uniffi.so
```

`settings.gradle.kts`:

```kotlin
include(":app", ":blissid")
```

`blissid/build.gradle.kts`:

```kotlin
plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.serialization")
}

android {
    namespace = "org.blissid.core"
    compileSdk = 35
    defaultConfig { minSdk = 24 }
    sourceSets["main"].jniLibs.srcDir("src/main/jniLibs")
    packaging {
        // Keep the .so files uncompressed so the loader can map them directly.
        jniLibs.useLegacyPackaging = false
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
}
```

`app/build.gradle.kts` adds `implementation(project(":blissid"))`.

## 3. Building the native libraries

Prerequisites: Rust, `cargo-ndk`, the four Android targets and an NDK.

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi i686-linux-android x86_64-linux-android
export ANDROID_NDK_HOME=$ANDROID_HOME/ndk/28.2.13676358
cd core
cargo ndk -t arm64-v8a -t armeabi-v7a -t x86 -t x86_64 \
  build --release -p blissid-uniffi
```

Copy `target/<triple>/release/libblissid_uniffi.so` into
`blissid/src/main/jniLibs/<abi>/`. `core/.cargo/config.toml` already passes
`-Wl,-z,max-page-size=16384`; verify with:

```sh
llvm-readelf -l libblissid_uniffi.so | grep LOAD
# Align values should be 0x4000 (16384), not 0x1000.
```

That alignment is required for Android 15+ devices configured with 16 KB
pages. Keeping it for every ABI is harmless on 4 KB devices.

### Why JNI instead of UniFFI/JNA?

UniFFI's proc-macro crate was not available in this offline build environment.
JNA was evaluated and rejected for packaging: it adds a Java runtime dependency
and reflection on every call, while this shim is a single small `.so` per ABI
with no Java runtime dependency. The Kotlin wrapper in `Models.kt` /
`RecommendationEngine.kt` already provides the typed API UniFFI would have
generated. If you later add UniFFI online, keep the same DTO field names so the
JSON boundary stays compatible.

## 4. Adapting Muzza entities

Muzza's song entity names vary by fork. Map whatever fields you have; the only
required field is the stable `id`:

```kotlin
import org.blissid.core.TrackMeta

fun MuzzaSong.toTrackMeta(): TrackMeta = TrackMeta(
    id = this.id,                       // stable Long, ideally the remote/local song id
    title = this.title,
    artists = this.artists.map { it.name },
    album = this.album?.name,
    albumArtists = this.album?.artists?.map { it.name } ?: emptyList(),
    genres = this.genres.map { it.name },
    durationMs = this.durationMs,
    version = this.analysisVersion,      // bump when features are recomputed
    path = this.localPath,
)
```

Analysis entries:

```kotlin
import org.blissid.core.FeatureEntry

fun AnalysisEntity.toFeatureEntry(): FeatureEntry = FeatureEntry(
    trackId = songId,
    version = version,
    features = features?.toList(),
    failed = failed,
)
```

Listening history: Muzza may not have transitions. Feed what exists; the
engine degrades gracefully (learned ranker needs at least 15 positive
transitions, otherwise it is skipped):

```kotlin
import org.blissid.core.ListeningHistory
import org.blissid.core.TrackListeningStats

fun buildHistory(
    stats: List<PlayStatEntity>,
    transitions: List<TransitionEntity>,
    bannedArtists: Set<String>,
): ListeningHistory = ListeningHistory(
    entries = stats.associate { stat ->
        stat.songId to TrackListeningStats(
            playCount = stat.playCount,
            skipCount = stat.skipCount,
            lastPlayedAt = stat.lastPlayedAt,
            lastSkippedAt = stat.lastSkippedAt,
            completionSum = stat.completionSum,
            disliked = stat.disliked,
        )
    },
    transitions = transitions.groupBy { it.fromId }
        .mapValues { (_, edges) -> edges.groupingBy { it.toId }.eachCount() },
    bannedArtists = bannedArtists,
    revision = 0,
)
```

## 5. Where to persist features

Store the bliss features next to Muzza's own library metadata, not in the
engine:

- Add a Room table `song_analysis(songId PRIMARY KEY, version, features BLOB, failed)`.
- Serialize the 23 `Float`s as little-endian bytes (`ByteBuffer`) or a JSON
  array. Keep `version` so you can invalidate features after an analyzer or
  track change.
- Persist listening stats/transitions in Muzza's existing playback database.
- Never persist the `RecommendationEngine` handle. Rebuild it on process start
  from the database snapshot and close it when the library changes.
- PortableRecommendations is a user-facing export/import format; store it as a
  file only when the user explicitly exports or imports.

Rebuild policy:

```kotlin
class RecommendationRepository(private val db: MuzzaDatabase) {
    @Volatile private var engine: RecommendationEngine? = null

    fun snapshot(): RecommendationEngine {
        engine?.let { return it }
        val library = db.songs().map { it.toTrackMeta() }
        val analysis = db.analysis().map { it.toFeatureEntry() }
        return RecommendationEngine(library, analysis).also { engine = it }
    }

    fun invalidate() {
        engine?.close()
        engine = null
    }
}
```

Call `invalidate()` when songs are added/removed, features change, or metadata
changes. The engine caches normalization/PCA/Mahalanobis per snapshot, so
repeated radio clicks are cheap.

## 6. Example call

```kotlin
import org.blissid.core.RecommendRequest
import org.blissid.core.RecommendationEngine
import org.blissid.core.RecommendationOptions

fun radioFor(seed: MuzzaSong, history: ListeningHistory): List<MuzzaSong> {
    val engine = recommendationRepository.snapshot()
    val items = engine.recommend(
        RecommendRequest(
            seedId = seed.id,
            count = 50,
            metric = "EUCLIDEAN",
            history = history,
            nowMs = System.currentTimeMillis(),
            useNegativeFeedback = true,
            options = RecommendationOptions(useMmr = true),
        ),
    )
    return items.drop(1).mapNotNull { songById(it.trackId) } // item 0 is the seed
}
```

Multi-seed Daily mix:

```kotlin
val seeded = engine.recommendFromSeeds(
    SeedsRequest(
        seedIds = favoriteIds.take(5),
        count = 50,
        metric = "PCA",
        maxTracksPerArtist = 5,
        history = history,
        nowMs = System.currentTimeMillis(),
    ),
)
```

Mood playlists:

```kotlin
val moods: List<List<Long>> = engine.clusterTracksByMood(
    MoodClusterRequest(
        trackIds = library.map { it.id },
        clusterCount = 4,
        randomSeed = (epochDay * 31 + restockToken).toInt(),
    ),
)
```

Use `engine.close()` (or Kotlin `use`) when discarding the snapshot.

## 7. Threading and lifecycle

- `RecommendationEngine` methods are `@Synchronized`; the Rust handle is a
  `Mutex<Engine>`.
- Build and query off the main thread for large libraries
  (`Dispatchers.Default`).
- The engine is `Send + Sync` on the Rust side; the Kotlin wrapper is safe to
  share, but closing it while another thread queries will throw.
- Passing `nowMs` explicitly keeps recommendations reproducible and testable.
