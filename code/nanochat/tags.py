"""
n1650: document tags (decade, genre, source) written in front of every training piece.

Order on a piece: decade, genre, form (prose/verse), place of printing (when known), source.
Each tag is a special token "<name>" in the tokenizer, like the old per-source labels. The shards carry them
per document in a "tags" column (space-separated names, e.g. "d1690 g_trial s_eebo"); the token cache stores
their ids; the loader writes <|bos|> + tags in front of every piece it cuts, so every window is tagged, and
drops each tag independently with probability tag_drop (default 0.15) so the model also works without one.
Tag positions are never trained as targets (MeCo, Gao et al. 2025, masks metadata out of the loss the same way).

Keep GENRES in step with train/tcp/genre.py LABELS (tests/test_tags.py checks it).
"""

DECADES = ["dpre1560"] + [f"d{y}" for y in range(1560, 1701, 10)]   # d1560 ... d1700 (1700 alone)
GENRES = ["g_" + g for g in ("sermon", "divinity", "letter", "dialogue", "play_prose", "play_verse", "verse",
                             "trial", "news", "practical", "law", "history", "other")]
FORMS = ["f_prose", "f_verse"]
PLACES = ["p_" + p for p in ("london", "oxford", "cambridge", "scotland", "ireland", "provinces", "abroad")]
SOURCES = ["s_eebo", "s_scan", "s_record"]
TAG_LABELS = DECADES + GENRES + FORMS + PLACES + SOURCES
MAX_TAGS = 6                 # tags per document the cache can hold (decade, genre, form, place, source, one spare)

# weighting buckets: the loader's "sources" (each has its own share of tokens read), not written as tokens
# when a document has tags
BUCKETS = ["eebo", "eebo_rel", "early", "incun", "chat", "chat_heldout"]


def decade_tag(year):
    year = int(year)
    if year < 1560:
        return "dpre1560"
    return f"d{min(1700, (year // 10) * 10)}"


def doc_tags(year, genre, source="s_eebo"):
    return f"{decade_tag(year)} g_{genre} {source}"
