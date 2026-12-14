# Fork notice

This repository is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

- Fork: `origin` = `git@github.com:xiguichen/llama.cpp.git`
- Upstream (original): `upstream` = `https://github.com/ggml-org/llama.cpp.git` (push disabled)
- Base commit when the fork was created: `32da68d07` (tests: make local consts static for MSVC, #33587)

Add the upstream remote once per clone:

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git
```

The upstream project changes often. This fork must pull the latest upstream changes on a regular basis, so that it stays close to the original code and merges stay small.

## Goal of this fork

Run the latest Qwen mixture-of-experts model (35B total parameters, about 3B active per token) on an iPhone. The iPhone has limited memory, so the model must not be loaded fully into memory. Weights are read and prefetched when they are needed.

Scope: only changes that affect iOS (Metal backend on Apple mobile devices, memory limits, file I/O, expert weight streaming). Changes that only help desktop, CUDA, Vulkan or server features are out of scope unless they are needed for iOS.

Design notes and the reference algorithms are in [docs/fork/ios-moe-prefetch.md](docs/fork/ios-moe-prefetch.md).

## Branches

| Branch | Purpose |
| --- | --- |
| `master` | Integration and release branch. Feature branches are merged here, and upstream is merged in. Every push to `master` builds and publishes a new iOS XCFramework release. |
| `fork/ios-moe-prefetch` | Old development branch, merged into `master`. Do not base new work on it. |

`master` is not a clean mirror of `upstream/master`: it contains the fork commits. Keep it green, because a push to it triggers a release.

Feature work goes on a topic branch, then is merged into `master` with a PR (or a merge commit). Do not rebase `master`.

## Regular sync with upstream

Run this at least once a week, and before starting new work:

```sh
git fetch upstream

git checkout master
git merge upstream/master

# resolve conflicts, then build/test the iOS path before pushing
git push origin master
```

Notes:

- Use `merge` (not `rebase`) on `master`. Merges keep the history of shared work intact.
- Upstream changes that touch the same files as fork changes (for example `src/llama-model-loader.cpp`, `src/llama-mmap.cpp`, `ggml/src/ggml-metal/`) need careful review after each merge. Build and test the iOS path again after each sync.
- Record each sync in the commit message, for example `Merge upstream/master at <short sha>`.
- A sync push also triggers a release. If a sync is not ready to ship, put `[no release]` in the merge commit message and it is skipped.

## Releases

Every push to `master` (except `[no release]` commits) builds the iOS XCFramework on GitHub Actions and publishes it as a release. The tag is `b<commit count>` (for example `b13135`), matching the existing releases. The pipeline, the assets, and the consumer contract are documented in [docs/fork/releasing.md](docs/fork/releasing.md).

Quick summary of what a release contains:

- `llama-<tag>-xcframework.zip`: iOS device (arm64) and simulator (arm64 + x86_64) slices, minimum iOS 16.0.
- `llama-<tag>-xcframework.zip.sha256`: checksum, verified by the consumer.
- `VERSION`: the tag of the newest release, so consumers can follow `latest` without the GitHub API.

## Rules for this fork

- `AGENTS.md` in this repository is the upstream file. Its contribution rules apply to `ggml-org/llama.cpp` only. Forks are exempt from them, but keep the code style of the upstream project so that changes can be sent upstream later.
- Keep fork-only changes small and isolated, so that they can be rebased or dropped when upstream changes.
- Keep the XCFramework contract stable: slice identifiers, minimum iOS version, asset names, and the MTP symbols listed in [docs/fork/releasing.md](docs/fork/releasing.md). The iPhone app links against them.

## Deployment target

The iPhone app is built from `git@github.com:xiguichen/LlamaServer.git`. It fetches the latest release of this fork (`scripts/fetch-llama-xcframework.sh`, `LLAMA_TAG=latest`) and links `llama.xcframework` in-process.
