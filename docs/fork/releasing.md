# Releasing the iOS XCFramework

This fork publishes a prebuilt `llama.xcframework` so the iPhone app
([xiguichen/LlamaServer](https://github.com/xiguichen/LlamaServer)) can link the
engine without building llama.cpp on a Mac.

## Pipeline

One workflow, `.github/workflows/release.yml`, runs on a push to `master` or on a
manual dispatch. Jobs:

| Job | Runner | Does |
| --- | --- | --- |
| `check-release` | `ubuntu-slim` | decides whether to release, makes the tag, pushes it |
| `ios-xcframework` | `macos-26-intel` | builds the XCFramework, verifies it, smoke-builds `examples/llama.swiftui`, uploads the zip and checksum |
| `publish` | `ubuntu-latest` | downloads the artifact, verifies the checksum, attests it, creates or updates the GitHub release |

All other upstream workflows are renamed to `*.yml.disabled`.

A push is skipped when the head commit message contains `[no release]`. A manual
dispatch with `create_release = false` is skipped too (it builds nothing), and a
dispatch from any branch other than `master` is ignored.

## Tag name

`.github/actions/get-tag-name` derives the tag:

- `master` -> `b<commit count>` (for example `b13135`)
- any other branch -> `<branch>-b<commit count>-<short sha>`

`check-release` creates and pushes the tag. If a tag with that name already
exists, it must point to the same commit, otherwise the run fails instead of
publishing under the wrong tag. A re-run of the same commit reuses the tag and
updates the existing release.

## Build details

`build-xcframework.sh` is called as:

```sh
IOS_MIN_OS_VERSION=16.0 ./build-xcframework.sh ios-device ios-sim
```

This produces these slices:

| Slice | Used by |
| --- | --- |
| `ios-arm64` | device builds (unsigned IPA) |
| `ios-arm64_x86_64-simulator` | tests and simulator runs |

The minimum iOS version is 16.0, matching `project.yml` in LlamaServer. Do not
raise it without raising the app's deployment target first.

The `Verify XCFramework` step fails the build if:

- a slice is missing
- the device slice stops exporting `llama_set_embeddings_nextn`,
  `llama_get_embeddings_nextn`, `llama_get_embeddings_nextn_ith`,
  `llama_get_ctx_other`, or `llama_model_n_layer_nextn`
- `MinimumOSVersion` is not 16.0

The same job builds `examples/llama.swiftui` for device and simulator, so a
change that breaks linking an app against the framework fails before publishing.

## Release assets

| Asset | Content |
| --- | --- |
| `llama-<tag>-xcframework.zip` | `build-apple/llama.xcframework` |
| `llama-<tag>-xcframework.zip.sha256` | `sha256  llama-<tag>-xcframework.zip` |
| `VERSION` | the tag of this release, used to resolve `latest` |

The release is a normal release (not a prerelease), so
`https://github.com/xiguichen/llama.cpp/releases/latest/download/VERSION` works.

## Consumer contract

LlamaServer's `scripts/fetch-llama-xcframework.sh`:

1. Reads `VERSION` from the latest release when `LLAMA_TAG=latest` (the default).
2. Downloads the zip and its `.sha256`.
3. Verifies the checksum, unzips, and installs `vendor/llama.xcframework`.

If an asset name, the zip layout (`build-apple/llama.xcframework`), the slice
identifiers, or the exported MTP symbols change, update LlamaServer in the same
change window.

## Manual release

```sh
# after pushing to master
gh workflow run release.yml --repo xiguichen/llama.cpp --ref master

# or, in the UI:
# Actions -> Release -> Run workflow -> create_release = true
```

Push with `[no release]` in the commit message to skip a release (for example a
docs-only or CI-only change).

## Check a release

```sh
TAG=b13135

gh release view "$TAG" --repo xiguichen/llama.cpp
gh release download "$TAG" --repo xiguichen/llama.cpp --dir /tmp/llama-release
cd /tmp/llama-release
sha256sum -c ./*.sha256
unzip -l llama-*.zip | grep -E 'ios-arm64|simulator'
cat VERSION
```

Expected slices: `ios-arm64` and `ios-arm64_x86_64-simulator`.

## Repo settings

- Actions must be enabled for the repository.
- The `GITHUB_TOKEN` needs `contents: write` to push the tag and create the
  release. The jobs request it at job level; no deploy key is required.
- `attestations: write` and `id-token: write` are used only by the `publish` job.

## Failure handling

- If the build or verification fails, no release is published. Fix the commit
  and push again; the next commit gets a new tag.
- If only the publish job failed, re-run the whole workflow for the same commit.
  It rebuilds, then updates the existing release in place.
- The tag is created before the build, so a failed build can leave a tag without
  a release. That is harmless; the next commit gets a new tag.
- Do not delete and recreate tags that LlamaServer may have cached: its CI cache
  key includes the tag.
