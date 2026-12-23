<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Integrating blissid-core into the Flutter companion and desktop app

The companion's Rust crate (`companion/rust`) now depends on
`blissid-core` and exposes the engine through flutter_rust_bridge (FRB 2.13).
The same Dart surface works on Android, Linux, macOS and Windows because the
core has no platform dependencies (the optional audio analysis uses Symphonia,
and Opus on Android uses the vendored libopus).

## 1. Layout

```
companion/
  flutter_rust_bridge.yaml     # rust_input: crate::api, dart_output: lib/src/rust
  rust/                       # blissid_companion_core (cdylib/staticlib/rlib)
    src/api.rs                # FRB API, including RecommendationEngine
    src/analysis.rs           # thin wrapper over blissid_core::analysis
    src/frb_generated.rs      # generated
  rust_builder/               # cargokit builders for every platform
  lib/src/rust/               # generated Dart bindings
```

Regenerate after changing `api.rs`:

```sh
cd companion
flutter_rust_bridge_codegen generate
# or, to also refresh the native build:
flutter pub get
flutter build linux          # or: flutter build apk --debug
```

`flutter_rust_bridge.yaml` sets `type_64bit_int: true`, so Rust `i64` track ids
arrive as Dart `int` instead of `BigInt`.

## 2. Initialising

`RustLib.init()` must run once before any engine call (the generated
`init_app` hook sets up FRB's utilities):

```dart
import 'package:blissid_companion_core/src/rust/frb_generated.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await RustLib.init();
  runApp(const MyApp());
}
```

## 3. Dart model mapping

```dart
import 'package:blissid_companion_core/src/rust/api.dart';

RecommendationTrackDto toTrackDto(Song song) => RecommendationTrackDto(
      id: song.id,
      title: song.title,
      artists: song.artists.map((a) => a.name).toList(),
      album: song.album?.name,
      albumArtists: song.album?.artists.map((a) => a.name).toList() ?? const [],
      genres: song.genres.map((g) => g.name).toList(),
      durationMs: song.durationMs,
      version: song.analysisVersion,
      path: song.localPath,
    );

RecommendationFeatureDto toFeatureDto(AnalysisRow row) =>
    RecommendationFeatureDto(
      trackId: row.songId,
      version: row.version,
      features: row.features,
      failed: row.failed,
    );

RecommendationHistoryDto toHistoryDto(
  List<PlayStat> stats,
  List<Transition> transitions,
  Set<String> bannedArtists,
) =>
    RecommendationHistoryDto(
      entries: stats
          .map((s) => RecommendationHistoryEntryDto(
                trackId: s.songId,
                stats: RecommendationStatsDto(
                  playCount: s.playCount,
                  skipCount: s.skipCount,
                  lastPlayedAt: s.lastPlayedAt,
                  lastSkippedAt: s.lastSkippedAt,
                  completionSum: s.completionSum,
                  disliked: s.disliked,
                ),
              ))
          .toList(),
      transitions: transitions
          .map((t) => RecommendationTransitionDto(
                fromId: t.fromId,
                toId: t.toId,
                count: t.count,
              ))
          .toList(),
      bannedArtists: bannedArtists.toList(),
      revision: 0,
    );
```

## 4. Building the engine once

The engine is an opaque Rust object (`RecommendationEngine`). Keep it in a
repository/provider and rebuild it only when the library snapshot changes.

```dart
class RecommendationRepository {
  RecommendationEngine? _engine;

  Future<RecommendationEngine> snapshot({
    required List<Song> songs,
    required List<AnalysisRow> analysis,
  }) async {
    final existing = _engine;
    if (existing != null) return existing;
    return _engine = await RecommendationEngine.newInstance(
      library_: songs.map(toTrackDto).toList(),
      analysis: analysis.map(toFeatureDto).toList(),
      normalizationMinTracks: 10,
    );
  }

  Future<void> invalidate() async {
    // The opaque handle is released by FRB's RustAutoOpaque finalizer when
    // the Dart object becomes unreachable; dropping the reference is enough.
    _engine = null;
  }
}
```

## 5. Queries

```dart
Future<List<Song>> radio({
  required RecommendationEngine engine,
  required Song seed,
  required RecommendationHistoryDto history,
  required List<Song> library,
}) async {
  final items = await engine.recommend(
    request: RecommendationRequestDto(
      seedId: seed.id,
      excludeIds: const [],
      count: 50,
      metric: 'EUCLIDEAN',
      history: history,
      nowMs: DateTime.now().millisecondsSinceEpoch,
      useNegativeFeedback: true,
      options: const RecommendationOptionsDto(
        useMmr: true,
        useUcb: false,
        useLearnedRanker: true,
      ),
    ),
  );
  final byId = {for (final song in library) song.id: song};
  // items.first is the seed when the engine returned it.
  return items.skip(1).map((item) => byId[item.trackId]).whereType<Song>().toList();
}

Future<List<Song>> dailyMix({
  required RecommendationEngine engine,
  required List<Song> favourites,
  required RecommendationHistoryDto history,
  required List<Song> library,
}) async {
  final items = await engine.recommendFromSeeds(
    request: RecommendationSeedsRequestDto(
      seedIds: favourites.take(5).map((s) => s.id).toList(),
      count: 50,
      metric: 'PCA',
      maxTracksPerArtist: 5,
      history: history,
      nowMs: DateTime.now().millisecondsSinceEpoch,
      useNegativeFeedback: true,
      options: const RecommendationOptionsDto(
        useMmr: false,
        useUcb: false,
        useLearnedRanker: true,
      ),
    ),
  );
  final byId = {for (final song in library) song.id: song};
  return items.map((item) => byId[item.trackId]).whereType<Song>().toList();
}

Future<List<List<Song>>> moodPlaylists({
  required RecommendationEngine engine,
  required List<Song> library,
  required int epochDay,
  required int restockToken,
}) async {
  final clusters = await engine.clusterTracksByMood(
    request: MoodClusterRequestDto(
      trackIds: library.map((s) => s.id).toList(),
      clusterCount: 4,
      randomSeed: epochDay * 31 + restockToken,
    ),
  );
  final byId = {for (final song in library) song.id: song};
  return clusters
      .map((ids) => ids.map((id) => byId[id]).whereType<Song>().toList())
      .toList();
}
```

Daily mix seeds (weighted sampling with the ported Kotlin PRNG):

```dart
final seedIds = await engine.selectDailyMixSeeds(
  request: DailyMixSeedRequestDto(
    favoriteIds: favourites.map((s) => s.id).toList(),
    history: history,
    nowMs: DateTime.now().millisecondsSinceEpoch,
    epochDay: epochDay,
    restockToken: restockToken,
  ),
);
```

Portable export/import:

```dart
final portable = await engine.exportPortable();
final merged = await engine.integratePortable(
  portable: imported,
  library_: library.map(toTrackDto).toList(),
);
```

## 6. Extracting features

The companion keeps its audio API (`analyzeAudioFile`, `analyzeAudioSamples`,
`planAnalysisWindows`). Feed the resulting 23 floats into
`RecommendationFeatureDto`. On Android, the shared decoder handles Opus through
the vendored libopus; on desktop, the companion's ffmpeg fallback covers Opus
and other formats ffmpeg knows.

Persist features in the companion's local database (sqflite/drift/Isar) keyed by
song id with a version, exactly as in the Android guide. Do not persist engine
handles.

## 7. Desktop build

`companion/rust_builder` contains cargokit builders for Android, iOS, Linux,
macOS and Windows. For a new Flutter desktop app:

1. Add the companion's Rust crate and `rust_builder` as path dependencies.
2. Keep `flutter_rust_bridge.yaml` with `rust_input: crate::api` and a Dart
   output directory inside your app.
3. Run `flutter_rust_bridge_codegen generate`, then `flutter run -d linux`
   (or `-d macos`, `-d windows`).
4. The Linux builder invokes `cargo build --release` through cargokit; the
   resulting `libblissid_companion_core.so` is bundled automatically.

CI should run `cargo test` in `core/`, `cargo check` in `companion/rust`,
`flutter_rust_bridge_codegen generate --check` (or regenerate and diff), and a
Flutter build for each available platform. This environment has no Flutter SDK,
so the Dart side was generated but only the Rust side could be compiled
locally.

## 8. Licensing

Both apps are GPL-3.0-compatible (Muzza and the Blissid companion are
GPL-3.0). Keep the `core/NOTICE` attribution for bliss-rs, Symphonia, rubato,
Opus, flutter_rust_bridge and kotlinx.serialization in your about screen.
