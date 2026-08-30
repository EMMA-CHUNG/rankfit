# Releasing RankFit 0.1.0

This bundle contains GitHub-ready source code and prebuilt PyPI distribution
files. Version 0.1.0 includes action-region metrics and batch model comparison
for screening large candidate sets at a predeclared operational capacity.

## Upload the source to GitHub

1. Create or open the `rankfit` repository on GitHub.
2. Copy everything from the `rankfit-0.1.0` folder into the repository root.
3. Commit and push the files.
4. Confirm that the `CI / Publish` workflow passes.

Command-line example:

```bash
git init
git add .
git commit -m "Release RankFit 0.1.0"
git branch -M main
git remote add origin https://github.com/EMMA-CHUNG/rankfit.git
git push -u origin main
```

If the repository already exists, do not run `git init` or add the remote again.

## Upload version 0.1.0 to PyPI manually

PyPI accepts the wheel and source archive inside `dist/`; it does not accept the
outer release ZIP.

```bash
python -m pip install --upgrade twine
python -m twine check dist/*
python -m twine upload dist/*
```

PyPI will request an API token unless trusted publishing is configured.

## Publish automatically from GitHub

The included workflow supports PyPI trusted publishing. Configure the GitHub
repository and `pypi` environment as a trusted publisher in PyPI, then create a
GitHub release tagged `v0.1.0`. Publishing the GitHub release triggers the PyPI
job after the test matrix passes.

Do not upload version 0.1.0 more than once. PyPI release files are immutable; a
later correction requires another version number such as 0.1.1.
