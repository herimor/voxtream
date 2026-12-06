import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import worldspeech as ws
from voxtream.utils.text.languages import LANGUAGES

OGG = b"OggS-audio"
# GiB of train shards, as in the repository
GIB = {
    "af": 0.48,
    "am": 1.09,
    "az": 7.35,
    "cmn": 35.52,
    "el": 9.57,
    "fa": 0.71,
    "gu": 0.77,
    "he": 0.99,
    "hi": 56.96,
    "hy": 27.55,
    "id": 12.43,
    "kk": 4.22,
    "kn": 0.89,
    "mi": 0.04,
    "ml": 1.66,
    "mn": 4.35,
    "mr": 3.32,
    "ms": 9.92,
    "om": 0.47,
    "pl": 68.57,
    "pt": 39.57,
    "ro": 41.13,
    "sq": 9.64,
    "ti": 0.39,
    "tn": 1.18,
    "tr": 22.79,
}


def shard_row(text, cer=0.05, snr=20.0, dnsmos=3.0, duration=36.0, audio=OGG):
    return {
        "audio": {"bytes": audio, "path": "../../somewhere/else.ogg"},
        "human_transcript": text,
        "asr_transcript": "what the recognizer heard",
        "cer": cer,
        "snr": snr,
        "dnsmos_sig": 3.0,
        "dnsmos_bak": 3.0,
        "dnsmos_ovr": dnsmos,
        "dnsmos_p808": 3.0,
        "duration": duration,
        "source": "voa_az_silver",
        "source_url": "https://example.org/a.mp3",
        "segment_id": "az_000001",
        "language": "az",
        "country": "az",
    }


def prepare(out_dir, lang, shards):
    """The shards as `fetch` leaves them: {name: rows} -> raw files and their rows."""
    out = []
    for name, rows in shards.items():
        archive = out_dir / "raw" / name
        archive.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), archive)
        shard = ws.Shard(name, archive.stat().st_size)
        marker = ws.marker_path(out_dir, shard)
        marker.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(ws.shard_rows(archive), schema=ws.ROW_SCHEMA)
        pq.write_table(table, marker)
        out.append(shard)
    return out


def test_only_the_train_shards_of_the_language_are_taken():
    assert ws.is_train_shard("data/az_az/train-00000.parquet", "az")
    assert ws.is_train_shard("data/hi_in/in_hi_rj-train-00012.parquet", "hi")
    assert ws.is_train_shard("data/pl_pl/train-c3-00012.parquet", "pl")
    assert ws.is_train_shard("data/el_gr/train-00001.parquet", "el")
    for name in (
        "data/az_az/test-00000.parquet",
        "data/hi_in/in_hi_rj-test-00012.parquet",
        "data/az_az/../hi_in/train-00000.parquet",
        "data/hi_in/train-00000.parquet",
        "data/ar_eg/train-00000.parquet",
        "README.md",
    ):
        assert not ws.is_train_shard(name, "az")


def test_clip_row_does_not_trust_the_shard():
    row = ws.clip_row(
        7,
        {
            "human_transcript": " من\nخلال  إنشاء ",
            "cer": "low",
            "snr": float("nan"),
            "dnsmos_ovr": True,
            "duration": 4000.0,
            "source": 5,
            "segment_id": "a\nb",
        },
    )
    assert row["row"] == 7 and row["text"] == "من خلال إنشاء"
    assert row["cer"] is None and row["snr"] is None and row["dnsmos_ovr"] is None
    assert row["source_duration"] is None
    assert row["source"] == "" and row["segment_id"] == "a b"
    assert ws.clip_row(0, {"human_transcript": None})["text"] == ""


def test_a_transcript_in_another_language_is_not_in_the_language():
    english = "and the many needs of a social protection nature, which extend to health"
    assert not ws.in_language(english, "tn")
    assert not ws.in_language(english, "af") and not ws.in_language(english, "mi")
    assert ws.in_language("Rona le ditsala tsa rona tse di kgonang di boelwe.", "tn")
    # a word of English in a sentence of the language stays, and so does a short clip
    assert ws.in_language("ke ne ke re o tlhalose thatathata ya fencing gore", "tn")
    assert ws.in_language("the expenditure", "tn")
    # the rule is for the parliaments that work in English
    assert ws.in_language(english, "pl")

    assert ws.in_language("Бұл мәселе бойынша қандай шешім қабылданды", "kk")
    assert not ws.in_language("как будет разграничиваться применение статьи", "kk")
    assert ws.in_language("care respectă legislația Republicii Moldova", "ro")
    assert not ws.in_language("care respectă партизанский отряд", "ro")


def test_a_zero_inside_a_kannada_word_is_the_anusvara():
    assert ws.repair("ತಿ0ಗಳಿನಿ೦ದ ಹಿ೦ದೂಸ್ಥಾನಿ ಎ೦", "kn") == "ತಿಂಗಳಿನಿಂದ ಹಿಂದೂಸ್ಥಾನಿ ಎಂ"
    # a number stays a number, in either kind of digits
    assert ws.repair("ಪುಟ 10 ಮತ್ತು ೨೦೨೫ ರಲ್ಲಿ 0", "kn") == "ಪುಟ 10 ಮತ್ತು ೨೦೨೫ ರಲ್ಲಿ 0"
    assert ws.repair("ತಿ0ಗಳಿನಿ೦ದ", "hi") == "ತಿ0ಗಳಿನಿ೦ದ"


def test_the_candidates_have_the_repaired_text(tmp_path):
    name = "data/kn_in/train-00000.parquet"
    shards = prepare(tmp_path, "kn", {name: [shard_row("ಬೆ೦ಗಳೂರು ಸ೦ಪರ್ಕ")]})
    ws.candidates("kn", tmp_path, shards)
    table = pq.read_table(tmp_path / "candidates.parquet")
    assert table.column("text").to_pylist() == ["ಬೆಂಗಳೂರು ಸಂಪರ್ಕ"]


def run_filter(tmp_path, lang, name, rows, hours=0.02):
    shards = prepare(tmp_path, lang, {name: rows})
    ws.candidates(lang, tmp_path, shards)
    ws.filter_clips(lang, tmp_path, hours, ws.MAX_CER)
    protocol = pq.read_table(tmp_path / "protocol.parquet")
    report = json.loads((tmp_path / "filter.json").read_text())
    return shards, protocol, report


def test_filter_keeps_the_best_hours_of_the_clips_with_a_low_cer(tmp_path):
    rows = [
        shard_row("bir", cer=0.05, snr=30.0, dnsmos=3.4),  # the best on both
        shard_row("iki", cer=0.20, snr=40.0, dnsmos=3.9),  # too high a cer
        shard_row("üç", cer=0.15, snr=25.0, dnsmos=3.3),  # second on both
        shard_row("dörd", cer=0.00, snr=35.0, dnsmos=2.0),  # a poor DNSMOS
        shard_row("", cer=-1.0, snr=45.0, dnsmos=3.9),  # no transcript
        shard_row("beş", cer=-1.0, snr=45.0, dnsmos=3.9),  # a cer of no transcript
        shard_row("altı", cer=0.05, snr=None, dnsmos=3.9),  # no SNR
        shard_row("yeddi", cer=0.10, snr=10.0, dnsmos=3.2),
    ]
    _, protocol, report = run_filter(
        tmp_path, "az", "data/az_az/train-00000.parquet", rows
    )

    assert protocol.schema.names == ws.PROTOCOL_SCHEMA.names
    assert protocol.column("path").to_pylist() == [
        "az_az/train-00000/000000",
        "az_az/train-00000/000002",
    ]
    assert protocol.column("text").to_pylist() == ["bir", "üç"]
    assert set(protocol.column("lang").to_pylist()) == {"az"}
    assert set(protocol.column("config").to_pylist()) == {"az_az"}
    # the pipeline adds its own `duration`; the dataset's has another name
    assert "duration" not in protocol.schema.names

    assert report["candidates"] == {"clips": 7, "hours": 0.07}
    assert report["with_all_measures"]["clips"] == 6
    assert report["within_max_cer"]["clips"] == 4
    assert report["kept"] == {"clips": 2, "hours": 0.02}
    assert report["limits"] == {"snr": 25.0, "dnsmos_ovr": pytest.approx(3.3)}
    assert report["kept_by_config"] == {"az_az": {"clips": 2, "hours": 0.02}}


def test_a_language_with_fewer_hours_keeps_all_that_pass(tmp_path):
    rows = [shard_row("bir", cer=0.05), shard_row("iki", cer=0.5), shard_row("üç")]
    name = "data/az_az/train-00000.parquet"
    _, protocol, report = run_filter(tmp_path, "az", name, rows, hours=100.0)
    assert protocol.column("text").to_pylist() == ["bir", "üç"]
    assert report["kept"]["hours"] == 0.02 and report["hours_asked"] == 100.0


def test_filter_leaves_out_the_clips_in_another_language(tmp_path):
    rows = [
        shard_row("and the many needs of a social protection nature", snr=40.0),
        shard_row("Rona le ditsala tsa rona tse di kgonang di boelwe.", snr=10.0),
    ]
    name = "data/tn_bw/train-00000.parquet"
    _, protocol, report = run_filter(tmp_path, "tn", name, rows)
    assert protocol.column("path").to_pylist() == ["tn_bw/train-00000/000001"]
    assert report["within_max_cer"]["clips"] == 2
    assert report["in_the_language"]["clips"] == 1


def test_filter_fails_when_no_clip_passes(tmp_path):
    shards = prepare(
        tmp_path, "az", {"data/az_az/train-00000.parquet": [shard_row("bir", cer=0.9)]}
    )
    ws.candidates("az", tmp_path, shards)
    with pytest.raises(SystemExit):
        ws.filter_clips("az", tmp_path, 100.0, ws.MAX_CER)
    assert not (tmp_path / "protocol.parquet").exists()


def test_unpack_writes_the_audio_of_the_kept_clips_and_deletes_the_shards(tmp_path):
    first = [
        shard_row("bir", snr=30.0, dnsmos=3.4, audio=b"OggS-0"),
        shard_row("iki", snr=10.0, dnsmos=2.0, audio=b"OggS-1"),
        shard_row("üç", snr=29.0, dnsmos=3.3, audio=b"RIFF-not-ogg"),
    ]
    second = [
        shard_row("bir", snr=5.0, dnsmos=2.0, audio=b"OggS-2"),
        shard_row("iki", snr=28.0, dnsmos=3.2, audio=b"OggS-3"),
    ]
    shards = prepare(
        tmp_path,
        "el",
        {
            "data/el_cy/train-00000.parquet": first,
            "data/el_gr/train-00007.parquet": second,
        },
    )
    ws.candidates("el", tmp_path, shards)
    ws.filter_clips("el", tmp_path, 0.03, ws.MAX_CER)

    ws.unpack(tmp_path, shards, jobs=2)

    audio = sorted(
        str(p.relative_to(tmp_path / "audio"))
        for p in (tmp_path / "audio").rglob("*.ogg")
    )
    assert audio == ["el_cy/train-00000/000000.ogg", "el_gr/train-00007/000001.ogg"]
    assert (tmp_path / "audio/el_cy/train-00000/000000.ogg").read_bytes() == b"OggS-0"
    assert (tmp_path / "audio/el_gr/train-00007/000001.ogg").read_bytes() == b"OggS-3"
    # the clip whose audio is not Ogg has left the protocol
    protocol = pq.read_table(tmp_path / "protocol.parquet")
    assert protocol.column("path").to_pylist() == [
        "el_cy/train-00000/000000",
        "el_gr/train-00007/000001",
    ]
    assert json.loads((tmp_path / "unpack.json").read_text()) == {
        "clips": 2,
        "without_audio": 1,
    }
    assert not (tmp_path / "raw").exists()


def test_unpack_needs_the_shards(tmp_path):
    name = "data/az_az/train-00000.parquet"
    shards = prepare(tmp_path, "az", {name: [shard_row("bir")]})
    ws.candidates("az", tmp_path, shards)
    ws.filter_clips("az", tmp_path, 100.0, ws.MAX_CER)
    (tmp_path / "raw" / name).unlink()
    with pytest.raises(SystemExit):
        ws.unpack(tmp_path, shards, jobs=1)


def test_the_shards_and_the_revision_are_read_back_from_the_listing(tmp_path):
    listing = {
        "repo": ws.REPO,
        "revision": "b76b8539",
        "lang": "el",
        "shards": [{"name": "data/el_gr/train-00003.parquet", "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    revision, (shard,) = ws.language_shards("el", tmp_path)
    assert revision == "b76b8539" and shard.key == "el_gr/train-00003"

    listing["shards"][0]["name"] = "data/el_gr/test-00000.parquet"
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    with pytest.raises(SystemExit):
        ws.language_shards("el", tmp_path)


def test_what_the_user_asked_for_is_the_default():
    assert ws.MAX_CER == 0.15 and ws.HOURS == 100.0
    assert ws.CRITERIA == ("snr", "dnsmos_ovr")
    assert sorted(ws.CONFIGS) == sorted(GIB)
    for code in ws.CONFIGS:
        assert code in LANGUAGES
    # no audio, or transcripts that cannot be phonemized
    assert not {"my", "vi", "ar", "ga", "lb", "pa"} & set(ws.CONFIGS)
    configs = [c for names in ws.CONFIGS.values() for c in names]
    assert len(configs) == len(set(configs)) and "ar_eg" not in configs
