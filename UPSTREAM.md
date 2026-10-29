# Upstream

`train.py`, `prepare.py`, `pyproject.toml`, `uv.lock` and `.python-version` were
copied from [karpathy/autoresearch](https://github.com/karpathy/autoresearch)
on 2026-10-28.

- Commit: `228791fb499afffb54b46200aca536f79142f117` (2026-03-25, "Merge pull request #342")
- License: MIT, per the upstream README.
- `train.py` sha256 at copy time: `2954175f4ac42ad65164aef40910ef953789abcd05a5cc886ac9ba5a00814414`
- `prepare.py` sha256 at copy time: `4f2ba9cbb8ba8c4a3d35be405a913e2f3be3af9aea103ed52ef7b2a662058150`

The only edit to `pyproject.toml` was the project name and description.

Not copied: `program.md` (agent instructions for the autoresearch loop),
`analysis.ipynb`, `progress.png`. This repo does not run the autonomous loop.

To see what has changed from upstream:

```bash
git diff 228791f -- train.py   # after adding upstream as a remote, see below
```

```bash
git remote add upstream https://github.com/karpathy/autoresearch.git
git fetch upstream
git diff upstream/master -- train.py prepare.py
```
