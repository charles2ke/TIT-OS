# Contributing

## Set up and check changes

TitoOS supports Python 3.11 and later. From the repository root, install the
test and quality tools, then run the same checks used in CI:

```bash
python -m pip install -e ".[test,lint,security,build]"
ruff check titoos tests
pip-audit --skip-editable
python -m pytest -q -W error::DeprecationWarning
```

The test, lint and security tool versions are pinned in `pyproject.toml`.
CI also constrains setuptools using `.github/build-constraints.txt`, including
in isolated builds. Published build requirements retain a compatible minimum.
To build the distribution locally:

```bash
python -m build
```

Real-GPU tests are marked `gpu` and need PyTorch or CuPy plus a CUDA device.
They skip when that hardware is unavailable; set `TITOOS_REQUIRE_GPU=torch`,
`cupy`, or `torch,cupy` on a GPU runner to require the corresponding test.

Please include focused tests for behavior changes, keep the full suite passing,
and do not include credentials, tokens or generated build artifacts. Report
security issues privately as described in [SECURITY.md](SECURITY.md), not in a
public issue.

## Release checklist

1. Update `titoos.__version__` in `titoos/__init__.py`.
2. Move the release notes in `CHANGELOG.md` from unreleased to the release
   version and date; follow its Semantic Versioning notes.
3. Confirm CI passes and review its `dist` artifact for the sdist and wheel.
4. Create the version tag and publish the reviewed artifacts through the
   maintainer-controlled release process.
