# Working on GLRMask

## Documentation

The shared text (introduction, usage, quickstarts, composing grammars, benchmarks) is written once, in `docs/content`. Everything else is a generated copy.

1. Edit the file in `docs/content`. Python symbol docs are in `docs/content/python-api.json`.
2. Run both sync scripts, and commit what they change:

   ```sh
   python scripts/sync-guide.py
   python scripts/sync-native-guides.py
   ```

3. Check that nothing is stale. CI runs the same check.

   ```sh
   python scripts/sync-guide.py --check
   ```

Never edit a generated copy, because the next sync overwrites it:

- `README.md`, `README.rust.md` and `GUIDE.md`
- `python/README.md` and `python/PYTHON.md`
- `bindings/cpp/README.md` and `bindings/node/README.md`
- `docs/website-content.json` and `docs/language-docs.json`
- the module docs at the top of `src/lib.rs`, `python/python/glrmask/__init__.py` and `__init__.pyi`

The wording in `docs/content` also appears on glrmask.com, which imports `docs/website-content.json` and `docs/language-docs.json` from a pinned commit. A docs change reaches the website only when that pin moves and the site is deployed.

## Release checklist

1. `python scripts/sync-guide.py --check` passes.
2. `python scripts/check-release-version.py --tag vX.Y.Z --skip-ancestry` passes.
3. After the release, move the website's pinned docs to it and deploy the website.
4. After the release, and again after any website deploy, run the published docs check (`glrmask_docs_check.py`, kept with the maintainer's tools). It compares glrmask.com, PyPI, npm, docs.rs and GitHub with `docs/content` and lists every sentence that differs.
