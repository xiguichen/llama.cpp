# Fork notice

This repository is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

- Fork: `origin` = `git@github.com:xiguichen/llama.cpp.git`
- Upstream (original): `upstream` = `https://github.com/ggml-org/llama.cpp.git` (push disabled)
- Base commit when the fork was created: `32da68d07` (tests: make local consts static for MSVC, #33587)

The upstream project changes often. This fork must pull the latest upstream changes on a regular basis, so that it stays close to the original code and merges stay small.

## Goal of this fork

Run the latest Qwen mixture-of-experts model (35B total parameters, about 3B active per token) on an iPhone. The iPhone has limited memory, so the model must not be loaded fully into memory. Weights are read and prefetched when they are needed.

Scope: only changes that affect iOS (Metal backend on Apple mobile devices, memory limits, file I/O, expert weight streaming). Changes that only help desktop, CUDA, Vulkan or server features are out of scope unless they are needed for iOS.

Design notes and the reference algorithms are in [docs/fork/ios-moe-prefetch.md](docs/fork/ios-moe-prefetch.md).

## Branches

| Branch | Purpose |
| --- | --- |
| `master` | Mirror of `upstream/master`. Do not commit fork work here. |
| `fork/ios-moe-prefetch` | Development branch for iOS expert prefetch. |

## Regular sync with upstream

Run this at least once a week, and before starting new work:

```sh
git fetch upstream

# keep master as an exact mirror of upstream
git checkout master
git merge --ff-only upstream/master
git push origin master

# bring the development branch up to date
git checkout fork/ios-moe-prefetch
git merge upstream/master
```

Notes:

- Use `merge` (not `rebase`) on the development branch. Merges keep the history of shared work intact and are simpler to resolve when the branch was already pushed.
- If `merge --ff-only` fails on `master`, someone committed to `master` by mistake. Move those commits to a feature branch first, then reset `master` to `upstream/master`.
- Upstream changes that touch the same files as fork changes (for example `src/llama-model-loader.cpp`, `src/llama-mmap.cpp`, `ggml/src/ggml-metal/`) need careful review after each merge. Build and test the iOS path again after each sync.
- Record each sync in the commit message, for example `Merge upstream/master at <short sha>`.

## Rules for this fork

- `AGENTS.md` in this repository is the upstream file. Its contribution rules apply to `ggml-org/llama.cpp` only. Forks are exempt from them, but keep the code style of the upstream project so that changes can be sent upstream later.
- Do not switch the iPhone deployment repo (`git@github.com:xiguichen/LlamaServer.git`) to this fork until the iOS path is tested end to end. Until then it keeps using the official llama.cpp.
- Keep fork-only changes small and isolated, so that they can be rebased or dropped when upstream changes.

## Deployment target

The iPhone app is built from `git@github.com:xiguichen/LlamaServer.git`, which currently consumes official llama.cpp. After the iOS work is verified, that repo will switch to this fork.
