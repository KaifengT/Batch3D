"""Compile the filename filter shared by local and remote file lists."""

import fnmatch
import re
from typing import Callable


def compile_filename_filter(pattern: str) -> Callable[[str], bool]:
    """Return a case-insensitive predicate for displayed filenames.

    Surrounding whitespace is ignored and an empty pattern accepts every name.
    Ordinary text matches anywhere in the name.  A pattern containing ``*``,
    ``?``, or ``[`` instead matches the complete name with standard fnmatch
    syntax: ``*`` matches any string, ``?`` one character, ``[abc]`` a character
    class, and ``[!abc]`` a negated class.  Unclosed brackets are literal, as in
    fnmatch.  Only filenames are examined; directory paths are not added here.
    """
    pattern = pattern.strip().casefold()
    if not pattern:
        return lambda filename: True
    if not any(character in pattern for character in '*?['):
        return lambda filename: pattern in str(filename).casefold()

    expression = re.compile(fnmatch.translate(pattern))
    return lambda filename: expression.match(str(filename).casefold()) is not None
