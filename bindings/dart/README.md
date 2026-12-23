<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Dart bindings

flutter_rust_bridge 2.13 surface for `blissid-core`, generated from
`rust/src/api.rs`.

```
rust/                  # blissid_engine_dart crate (FRB input)
lib/src/rust/          # generated Dart
flutter_rust_bridge.yaml
```

Regenerate after changing the API:

```sh
cd bindings/dart
flutter_rust_bridge_codegen generate
```

Build the native library and point FRB at it:

```sh
cd rust
cargo build --release
```

```dart
import 'package:blissid_engine/src/rust/frb_generated.dart';

await RustLib.init(); // add externalLibrary: ExternalLibrary.open(...) if needed
```

See `docs/integration-flutter.md` for a full example.
