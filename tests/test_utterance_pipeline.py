import pyarrow as pa
import pytest

from voxtream.utils.dataset.pipeline import utterance_pipeline as up
from voxtream.utils.dataset.pipeline.alignment_store import ALIGNMENT_COLUMNS


def test_the_longest_word_that_is_kept_fits_its_column():
    # an utterance with a longer word is dropped by the loader as `long_word`; without
    # that, one such word fails the table of its whole shard
    dtype = dict(ALIGNMENT_COLUMNS)["word_nph"]
    pa.array([[up.MAX_WORD_PHONES]], type=dtype)
    with pytest.raises(pa.ArrowInvalid):
        pa.array([[up.MAX_WORD_PHONES + 1]], type=dtype)
