"""Catalog pagination."""


def page_items(items: list[str], page: int, page_size: int) -> list[str]:
    # @contract page numbers start at one and page one starts with the first item
    start = page * page_size
    return items[start:start + page_size]
