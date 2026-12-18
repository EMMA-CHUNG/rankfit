# Release 0.5.0

Confirm PyPI project ownership, version availability, public author details
and repository links. Use a clean source checkout with an empty dist folder.

```sh
python -m pip install --upgrade build twine
python -m build
python -m twine check dist/*
python -m twine upload dist/rankfit-0.5.0*
```

If using the supplied wheel and source distribution, place both in dist
and skip the build command. Keep credentials outside the repository.
