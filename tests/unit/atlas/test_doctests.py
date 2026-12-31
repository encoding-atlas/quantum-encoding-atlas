"""The atlas's and the guide's docstring examples show what the package returns.

Their examples quote published results, which change whenever the atlas is
regenerated. A quoted value nobody runs goes stale without notice.
"""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import pytest

import encoding_atlas.atlas
import encoding_atlas.guide

MODULES = sorted(
    name
    for package in (encoding_atlas.atlas, encoding_atlas.guide)
    for name in [
        package.__name__,
        *(
            m.name
            for m in pkgutil.iter_modules(package.__path__, package.__name__ + ".")
        ),
    ]
)


@pytest.mark.parametrize("name", MODULES)
def test_examples_match(name: str) -> None:
    result = doctest.testmod(
        importlib.import_module(name),
        optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS,
    )
    assert result.failed == 0


def test_there_are_examples_to_run() -> None:
    finder = doctest.DocTestFinder(exclude_empty=True)
    examples = sum(
        len(test.examples)
        for name in MODULES
        for test in finder.find(importlib.import_module(name))
    )
    assert examples > 10
