"""
FLEURS-R (`google/fleurs-r`) as a protocol for `utterance_pipeline.py`.

The repository holds, per language config, a TSV per split and a `tar.gz` of 24 kHz wav
files: `data/{config}/{split}.tsv` and `data/{config}/audio/{split}.tar.gz`, the archive
unpacking to `{split}/{name}.wav`. Two steps turn a download of it into pipeline input:

    # 1. unpack the archives: {audio_dir}/{config}/{split}/{name}.wav
    python -m voxtream.utils.dataset.corpora.fleurs_r extract -r fleurs-r/raw -a fleurs-r/audio -j 8
    # 2. the protocol: one row per transcribed recording
    python -m voxtream.utils.dataset.corpora.fleurs_r protocol -r fleurs-r/raw -a fleurs-r/audio \
        -o fleurs-r/protocol.parquet

A TSV row is `id, file name, raw transcription, normalized transcription, characters,
number of samples, gender`. The protocol takes the raw transcription - it has the
punctuation, the casing and the digits the normalized one lost - and keeps the split, the
sentence id and the gender as columns. Archives hold recordings the TSV does not list
(more than half of the Afrikaans dev set); those have no transcript and are left out.

Only the languages of the data plan are taken, under the plan's codes (`LANGUAGES`).
English is not among them: its data comes from elsewhere.
"""

import argparse
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

SPLITS = ("train", "dev", "test")

# FLEURS config -> language code of `voxtream.utils.text.languages`
LANGUAGES = {
    "af_za": "af",
    "am_et": "am",
    "ar_eg": "ar",
    "as_in": "as",
    "az_az": "az",
    "be_by": "be",
    "bg_bg": "bg",
    "bn_in": "bn",
    "bs_ba": "bs",
    "ca_es": "ca",
    "cmn_hans_cn": "cmn",
    "cs_cz": "cs",
    "cy_gb": "cy",
    "da_dk": "da",
    "de_de": "de",
    "el_gr": "el",
    "es_419": "es",
    "et_ee": "et",
    "fa_ir": "fa",
    "fi_fi": "fi",
    "fr_fr": "fr",
    "ga_ie": "ga",
    "gu_in": "gu",
    "he_il": "he",
    "hi_in": "hi",
    "hr_hr": "hr",
    "hu_hu": "hu",
    "hy_am": "hy",
    "id_id": "id",
    "is_is": "is",
    "it_it": "it",
    "ja_jp": "ja",
    "ka_ge": "ka",
    "kk_kz": "kk",
    "kn_in": "kn",
    "ko_kr": "ko",
    "ky_kg": "ky",
    "lb_lu": "lb",
    "lt_lt": "lt",
    "lv_lv": "lv",
    "mi_nz": "mi",
    "mk_mk": "mk",
    "ml_in": "ml",
    "mn_mn": "mn",
    "mr_in": "mr",
    "ms_my": "ms",
    "mt_mt": "mt",
    "my_mm": "my",
    "nb_no": "nb",
    "ne_np": "ne",
    "nl_nl": "nl",
    "om_et": "om",
    "or_in": "or",
    "pa_in": "pa",
    "pl_pl": "pl",
    "pt_br": "pt",
    "ro_ro": "ro",
    "ru_ru": "ru",
    "sd_in": "sd",
    "sk_sk": "sk",
    "sl_si": "sl",
    "sr_rs": "sr",
    "sv_se": "sv",
    "sw_ke": "sw",
    "ta_in": "ta",
    "te_in": "te",
    "th_th": "th",
    "tr_tr": "tr",
    "uk_ua": "uk",
    "ur_pk": "ur",
    "uz_uz": "uz",
    "vi_vn": "vi",
    "yue_hant_hk": "yue",
}


def extract_one(job: Tuple[str, str]) -> Tuple[str, int]:
    """Unpack one archive. The archive is downloaded data: members are filtered."""
    archive, target = job
    Path(target).mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            # refuses absolute paths, links and anything that leaves `target`
            tar.extract(member, target, filter="data")
            count += 1
    return archive, count


def extract(raw_dir: Path, audio_dir: Path, jobs: int, configs: List[str]) -> None:
    work = []
    for config in configs:
        for split in SPLITS:
            archive = raw_dir / "data" / config / "audio" / f"{split}.tar.gz"
            done = audio_dir / config / f".{split}.done"
            if archive.exists() and not done.exists():
                work.append((str(archive), str(audio_dir / config)))
    print(f"{len(work)} archives to unpack with {jobs} processes", flush=True)
    with ProcessPoolExecutor(jobs) as pool:
        for n, (archive, count) in enumerate(pool.map(extract_one, work), 1):
            path = Path(archive)
            config, split = path.parent.parent.name, path.name.split(".")[0]
            (audio_dir / config / f".{split}.done").touch()
            print(f"[{n}/{len(work)}] {config}/{split}: {count} files", flush=True)


def protocol(
    raw_dir: Path, audio_dir: Path, out_path: Path, configs: List[str]
) -> None:
    columns = {
        k: [] for k in ("path", "lang", "split", "sentence_id", "gender", "text")
    }
    untranscribed = missing = 0
    for config in sorted(configs, key=lambda c: (LANGUAGES[c], c)):
        for split in SPLITS:
            tsv = raw_dir / "data" / config / f"{split}.tsv"
            if not tsv.exists():
                continue
            on_disk = {p.stem for p in (audio_dir / config / split).glob("*.wav")}
            listed = set()
            with open(tsv, encoding="utf8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 7:
                        continue
                    stem = parts[1].rsplit(".", 1)[0]
                    if stem in listed:
                        continue
                    listed.add(stem)
                    if stem not in on_disk:
                        missing += 1
                        continue
                    columns["path"].append(f"{config}/{split}/{stem}")
                    columns["lang"].append(LANGUAGES[config])
                    columns["split"].append(split)
                    columns["sentence_id"].append(int(parts[0]))
                    columns["gender"].append(parts[6].strip().lower())
                    columns["text"].append(parts[2])
            untranscribed += len(on_disk - listed)
    table = pa.table(
        {
            "path": pa.array(columns["path"], pa.string()),
            "lang": pa.array(columns["lang"], pa.string()),
            "split": pa.array(columns["split"], pa.string()),
            "sentence_id": pa.array(columns["sentence_id"], pa.int32()),
            "gender": pa.array(columns["gender"], pa.string()),
            "text": pa.array(columns["text"], pa.string()),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")
    print(
        f"{table.num_rows:,} rows, {len(set(columns['lang']))} languages -> {out_path}\n"
        f"{untranscribed:,} recordings without a transcript row and {missing:,} rows "
        "without a recording were left out"
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=["extract", "protocol"])
    p.add_argument("-r", "--raw-dir", required=True, help="download of google/fleurs-r")
    p.add_argument("-a", "--audio-dir", required=True, help="where the wav files go")
    p.add_argument("-o", "--out-path", help="protocol parquet to write")
    p.add_argument("-j", "--jobs", type=int, default=8)
    p.add_argument("--configs", default=None, help="comma-separated FLEURS configs")
    args = p.parse_args()

    raw_dir, audio_dir = Path(args.raw_dir), Path(args.audio_dir)
    configs = args.configs.split(",") if args.configs else sorted(LANGUAGES)
    configs = [c for c in configs if (raw_dir / "data" / c).is_dir()]
    if args.command == "extract":
        extract(raw_dir, audio_dir, args.jobs, configs)
    else:
        if not args.out_path:
            raise SystemExit("protocol needs -o/--out-path")
        protocol(raw_dir, audio_dir, Path(args.out_path), configs)


if __name__ == "__main__":
    main()
