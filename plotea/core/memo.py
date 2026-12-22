"""Results already computed, found again by what they were computed from.

A plot is drawn again at every touch - a colour, a width - and its
statistics came with it, though nothing they depend on had moved: Tukey's
integrals alone took most of the time, a second and more on a slow machine.

A result is kept under a digest of everything given to the computation,
every value of every sample included. The same digest is the same question;
one value changed by its last bit is another. Nothing has to be told that
the data changed, so nothing can forget to say it.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
from collections import OrderedDict

import numpy as np

from ..i18n import language

#: Results kept, the least recently used leaving first: a few plots' worth.
SIZE = 256

_kept: OrderedDict = OrderedDict()


class _Unknown(TypeError):
    """An argument whose content cannot be told for sure."""


def _add(digest, value):
    """Everything that distinguishes `value`, its type and layout included,
    so that no two different arguments read the same."""
    kind = type(value)
    digest.update(f"<{kind.__name__}".encode())
    if value is None or kind in (bool, int, float, complex, str, bytes):
        text = repr(value).encode()
        digest.update(b"%d:" % len(text) + text)
    elif isinstance(value, np.generic):
        digest.update(value.dtype.str.encode() + value.tobytes())
    elif kind is np.ndarray and value.dtype != object:
        digest.update(f"{value.dtype.str}{value.shape}".encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    elif kind in (list, tuple):
        digest.update(b"%d:" % len(value))
        for item in value:
            _add(digest, item)
    elif kind is dict:
        # in order: the groups' order is the order of the comparisons
        digest.update(b"%d:" % len(value))
        for key, item in value.items():
            _add(digest, key)
            _add(digest, item)
    elif dataclasses.is_dataclass(value):
        for item in dataclasses.fields(value):
            _add(digest, item.name)
            _add(digest, getattr(value, item.name))
    else:
        raise _Unknown(kind.__name__)
    digest.update(b">")


def recall(func, *args, **options):
    """`func(*args, **options)`, computed only the first time.

    The result is a copy: what the caller does to it - a table gets a
    column, a comparison its corrected p - stays with the caller.
    """
    digest = hashlib.blake2b(digest_size=20)
    try:
        # some results carry sentences, written in the interface's language
        _add(digest, (func.__module__, func.__qualname__, language()))
        _add(digest, args)
        _add(digest, options)
    except _Unknown:
        return func(*args, **options)
    key = digest.digest()
    if key in _kept:
        _kept.move_to_end(key)
        return copy.deepcopy(_kept[key])
    result = func(*args, **options)
    _kept[key] = copy.deepcopy(result)
    while len(_kept) > SIZE:
        _kept.popitem(last=False)
    return result


def forget():
    _kept.clear()
