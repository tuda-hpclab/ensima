# Making a Release

This guide describes how to publish a release: push the feature branch, tag the release commit, merge it into `main` and create the GitHub release. The example uses release **0.1.0** from the branch `feature/generic-simulation`.

> The default branch of this repository is `main` (there is no `master`). Replace `main` below if your default branch has a different name.

---

## 1. Prepare the branch

1. Set the version in [`ensima/__init__.py`](../ensima/__init__.py); `pyproject.toml` reads it from there:

   ```python
   __version__ = "0.1.0"
   ```

2. Add an entry for the release to [`CHANGELOG.md`](../CHANGELOG.md).

3. Check style and run the tests:

   ```sh
   make check_style
   cd test && make && cd ..
   ```

4. Commit everything. `git status` must not list any change you want in the release:

   ```sh
   git add ensima/__init__.py CHANGELOG.md
   git commit -m "Release 0.1.0"
   ```

## 2. Make sure the branch is based on the latest `main`

The tag must point at the commit that ends up on `main`. That is guaranteed when `main` can be fast-forwarded to the branch:

```sh
git fetch origin
git log --oneline feature/generic-simulation..origin/main   # must print nothing
```

If it prints commits, `main` has moved on. Rebase the branch onto it, then run the tests again:

```sh
git rebase origin/main
```

## 3. Push the branch

```sh
git push -u origin feature/generic-simulation
```

Optionally open a pull request for review (`gh pr create --base main --fill`), but merge it as described below, or with **"Rebase and merge"** on GitHub, so the tagged commit is kept unchanged. "Squash and merge" or "Create a merge commit" put a different commit on `main` than the one that is tagged.

## 4. Tag the release

Create an annotated tag on the last commit of the branch:

```sh
git tag -a v0.1.0 feature/generic-simulation -m "ENSIMA 0.1.0"
git show v0.1.0 --stat        # check that the tag points at the right commit
```

A tag that has not been pushed yet can still be fixed with `git tag -d v0.1.0` and created again.

## 5. Merge into `main`

```sh
git checkout main
git pull --ff-only origin main
git merge --ff-only feature/generic-simulation
```

`--ff-only` refuses to merge if `main` and the branch have diverged; go back to step 2 in that case. After the merge, `main` points at the tagged commit:

```sh
git describe --tags           # prints v0.1.0
```

## 6. Push `main` and the tag

```sh
git push origin main
git push origin v0.1.0
```

Once pushed, do not move or delete the tag; publish a new version (e.g. `v0.1.1`) to fix a mistake.

## 7. Create the GitHub release

```sh
gh release create v0.1.0 --title "ENSIMA 0.1.0" --notes-file <(awk '/^## \[0.1.0\]/{f=1;next} /^## \[/{f=0} f' CHANGELOG.md)
```

or use **Releases → Draft a new release** on GitHub, select the tag `v0.1.0` and paste the changelog entry.

## 8. Clean up

```sh
git branch -d feature/generic-simulation                 # local branch
git push origin --delete feature/generic-simulation      # remote branch (optional)
```

---

## Quick reference

```sh
git fetch origin && git log --oneline feature/generic-simulation..origin/main   # empty?
git push -u origin feature/generic-simulation
git tag -a v0.1.0 feature/generic-simulation -m "ENSIMA 0.1.0"
git checkout main && git pull --ff-only origin main
git merge --ff-only feature/generic-simulation
git push origin main && git push origin v0.1.0
gh release create v0.1.0 --title "ENSIMA 0.1.0" --notes-file <(awk '/^## \[0.1.0\]/{f=1;next} /^## \[/{f=0} f' CHANGELOG.md)
```
