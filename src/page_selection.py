"""Explicit page selection for revision workers. Normal runs use the whole contract."""

import json
import os


def selected_pages(count):
    raw = os.getenv("JT_REVISION_PAGES")
    if raw is None:
        return range(count)
    pages = json.loads(raw)
    if (
        not isinstance(pages, list)
        or any(type(i) != int or not 0 <= i < count for i in pages)
        or pages != sorted(set(pages))
    ):
        raise ValueError("Invalid revision page selection")
    return pages
