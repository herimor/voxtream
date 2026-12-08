# VoXtream2.5 training data

VoXtream2.5 trains on word-aligned stores (`dataset.name: aligned`, `configs/train.yaml`)
built from two datasets:

| store | source | entries |
| --- | --- | --- |
| `emilia` | English part of [Emilia](https://huggingface.co/datasets/amphion/Emilia-Dataset) | 1,913,215 |
| `hifitts2` | [HiFiTTS-2](https://huggingface.co/datasets/nvidia/hifitts-2), 15.6k h subset | 693,420 |

Every entry is 80 s of one speaker: utterances of a speaker cluster laid end to end, ended
at a word boundary and padded with silence.

Two datasets are published:

- [herimor/voxtream2.5-train](https://huggingface.co/datasets/herimor/voxtream2.5-train):
  the stores, ready for training.
- [herimor/voxtream2.5-metadata](https://huggingface.co/datasets/herimor/voxtream2.5-metadata):
  everything needed to rebuild the stores from the original audio.

## Train on the published stores

```bash
hf download herimor/voxtream2.5-train --repo-type dataset --local-dir /data/voxtream2.5-train
python voxtream/train.py dataset_base_dir=/data/voxtream2.5-train \
    dataset.datasets.emilia=emilia dataset.datasets.hifitts2=hifitts2
```

Download into a writable directory rather than the Hugging Face cache: on its first run
the dataloader writes a `.crop_index_*.npy` cache next to each store. The phoneme
vocabulary of the stores is `phoneme_vocab.json` of the
[model](https://huggingface.co/herimor/voxtream2.5).

## Paths

Every stage reads one protocol per dataset, `metadata.parquet`: one row per utterance with
`path`, `duration` and `text`. The `path` is relative to the dataset root and has no
extension (`EN-B000000/EN_B00000_S00000_W000000`, `100/2315/100_2315_sea_fairies_..._17`);
the stages take the roots as arguments (`paths.py`):

| file | location | argument |
| --- | --- | --- |
| audio | `{audio_dir}/{path}.mp3` | `-a/--audio-dir` |
| phoneme alignment | `{alignment_dir}/{parent}/{name}.json` | `-d/--data-dir` |
| word alignment | `{alignment_dir}/{parent}/{name}.seamless.json` | `-d/--data-dir` |

`{parent}` is the last directory of the path: the batch for Emilia, the session for
HiFiTTS-2. All audio is 24 kHz mp3 in one directory per dataset. Every row index a stage
writes points into the protocol, so a protocol must never be reordered or filtered;
filters are boolean row masks.

## Rebuild the stores from the original audio

The metadata holds the protocols and the outputs of every stage that filters, clusters or
plans, so a rebuild runs only the last three stages:

```
valid_phoneme_vocab.json     phoneme roots of the vocabulary (-v)
{emilia,hifitts2}/
  metadata.parquet           protocol
  alignment.tar.gz           {parent}/{name}.json and {parent}/{name}.seamless.json
  spk_emb.npy                speaker embeddings, float16 [rows, 192]
  alignment_filter.npy       keep mask of the transcript and alignment filters, bool [rows]
  crop_plan/                 utterances of every entry, their order and the sample range
                             taken from each
```

Emilia (HiFiTTS-2 is the same with its own files and audio directory):

```bash
hf download herimor/voxtream2.5-metadata --repo-type dataset --local-dir /data/voxtream2.5-metadata
META=/data/voxtream2.5-metadata
mkdir -p /data/alignment && tar xzf $META/emilia/alignment.tar.gz -C /data/alignment

python -m voxtream.utils.dataset.emilia_train_arrays \
    -m $META/emilia/metadata.parquet -p $META/emilia/crop_plan \
    -e $META/emilia/spk_emb.npy -v $META/valid_phoneme_vocab.json \
    -d /data/alignment/emilia -o /data/stores/emilia -nj 32
python -m voxtream.utils.dataset.emilia_mimi_codes \
    -m $META/emilia/metadata.parquet -p $META/emilia/crop_plan -a /data/emilia \
    -o /data/stores/emilia -cb 32 -g 0,1,2,3
python -m voxtream.utils.dataset.silence_tokens -d /data/stores/emilia -g 0
```

The array builder is deterministic, so the rebuilt stores hold the published entries in the
published order. The published HiFiTTS-2 store encoded 40% of its utterances from the
22.05 kHz flac release, so its Mimi codes rebuilt from 24 kHz mp3 differ slightly on those
utterances; the phonemes, alignments and plan are the same.

## Build from scratch

For entries of another length, other clusters or another protocol, run every stage. Work
in a copy of the metadata layout (`META`), not in the downloaded metadata. Use
`valid_phoneme_vocab.json` of the metadata as the vocabulary: it is the one VoXtream2.5
was trained with. The transcript filter that `--mask sentence_filter.npy` refers to is
made outside this repository and is not published (`alignment_filter.npy` already
includes it); without it, leave `--mask` out.

### Emilia

```bash
E=$META/emilia
ALIGN=/data/alignment/emilia
STORE=/data/stores/emilia

# 1. word alignment with the Seamless aligner: {batch}/{name}.seamless.json
python -m voxtream.utils.dataset.emilia_seamless_align \
    -m $E/metadata.parquet -a /data/emilia -o $ALIGN \
    --aligner-root /path/to/forced-aligners-bench --gpus 0,1,2,3 --procs-per-gpu 2

# 2. phoneme alignment with Clap-IPA from the word alignments: {batch}/{name}.json
python -m voxtream.utils.dataset.phoneme_align \
    -m $E/metadata.parquet -a /data/emilia -d $ALIGN --gpus 0,1,2,3 -nw 8

# 3. speaker embeddings (ReDimNet2-B3, first 3 s of every file): $E/spk_emb.npy
python -m voxtream.utils.dataset.emilia_speaker_encoder \
    -m $E/metadata.parquet -a /data/emilia -o $E --gpus 0,1,2,3

# 4. phoneme duration model and alignment filter: $E/alignment_filter.npy
python -m voxtream.utils.dataset.parse_phoneme_alignment \
    -m $E/metadata.parquet --mask $E/sentence_filter.npy \
    -d $ALIGN -o $E/phoneme_stats.json -nj 32
python -m voxtream.utils.dataset.emilia_alignment_filter \
    -m $E/metadata.parquet --mask $E/sentence_filter.npy \
    -s $E/phoneme_stats.npz -d $ALIGN -o $E -nj 32

# 5. single-speaker clusters of --target-duration seconds
python -m voxtream.utils.dataset.emilia_speaker_clusters \
    -m $E/metadata.parquet -e $E/spk_emb.npy --mask $E/alignment_filter.npy \
    --target-duration 80 -o $E/clusters -j 40

# 6. crop plan: the 80 s entries, without touching audio
python -m voxtream.utils.dataset.emilia_crop_plan \
    -m $E/metadata.parquet -c $E/clusters -d $ALIGN -o $E/crop_plan -nj 32

# 7-9. training arrays, Mimi codes and silence tokens, as in the rebuild
python -m voxtream.utils.dataset.emilia_train_arrays \
    -m $E/metadata.parquet -p $E/crop_plan -e $E/spk_emb.npy \
    -v $META/valid_phoneme_vocab.json -d $ALIGN -o $STORE -nj 32
python -m voxtream.utils.dataset.emilia_mimi_codes \
    -m $E/metadata.parquet -p $E/crop_plan -a /data/emilia \
    -o $STORE -cb 32 -g 0,1,2,3 -bs 16 -w 10
python -m voxtream.utils.dataset.silence_tokens -d $STORE -g 0
```

Notes:

- The cluster target runs ahead of the entry length: an entry stops at the last word
  boundary that fits, so 80 s clusters give 80 s entries with ~74 s of speech.
- `emilia_alignment_filter.py --from-scores --drop <share>` rebuilds the mask for another
  drop share in seconds.
- Extract all the codebooks you need in one Mimi pass (`-cb`); `num_codebooks` in
  `train.yaml` then picks how many the dataloader reads. A later run with a larger `-cb`
  re-encodes all of them.
- Re-run `silence_tokens.py` whenever the Mimi codes are rebuilt; the dataloader refuses
  a store without it.
- `emilia_mimi_codes.py` fills the store in place and can be restarted.
- Copy the store's `phoneme_vocab.json` next to the weights of a model trained on it; the
  inference frontend loads it as `phoneme_vocab_name`.

### HiFiTTS-2

HiFiTTS-2 has real speaker labels (`{speaker}/{session}/{name}`), so
`hifitts2_speaker_groups.py` groups entries by `(speaker, session)` in recording order
instead of clustering embeddings. Stages 1-3 run as for Emilia, pointed at the HiFiTTS-2
protocol and audio; the duration model and the filter are fitted to its own alignments
and drop 1% instead of 2%, since its alignments are much cleaner:

```bash
H=$META/hifitts2
ALIGN=/data/alignment/hifitts2
STORE=/data/stores/hifitts2

python -m voxtream.utils.dataset.parse_phoneme_alignment \
    -m $H/metadata.parquet --mask $H/sentence_filter.npy \
    -d $ALIGN -o $H/phoneme_stats.json -nj 16
python -m voxtream.utils.dataset.emilia_alignment_filter \
    -m $H/metadata.parquet --mask $H/sentence_filter.npy \
    -s $H/phoneme_stats.npz -d $ALIGN -o $H --drop 0.01 -nj 16
python -m voxtream.utils.dataset.hifitts2_speaker_groups \
    -m $H/metadata.parquet --mask $H/alignment_filter.npy \
    -e $H/spk_emb.npy --target-duration 80 -o $H/clusters
python -m voxtream.utils.dataset.emilia_crop_plan \
    -m $H/metadata.parquet -c $H/clusters -d $ALIGN -o $H/crop_plan -nj 16
python -m voxtream.utils.dataset.emilia_train_arrays \
    -m $H/metadata.parquet -p $H/crop_plan -e $H/spk_emb.npy \
    -v $META/valid_phoneme_vocab.json -d $ALIGN -o $STORE -nj 16
python -m voxtream.utils.dataset.emilia_mimi_codes \
    -m $H/metadata.parquet -p $H/crop_plan -a /data/hifitts2 \
    -o $STORE -cb 32 -g 0 -bs 8 -w 4
python -m voxtream.utils.dataset.silence_tokens -d $STORE -g 0
```

The two stores share `num_frames`, the phoneme vocabulary and the speaker embedding size,
so training reads them side by side (`dataset.datasets` of `train.yaml`).

## Multilingual data

The code of this part is in three subpackages of `voxtream/utils/dataset`: `pipeline/`
(the pass over the utterances, its check, and the steps on its output: Sidon, DNSMOS,
Russian stress), `corpora/` (a driver per corpus, from its download to a pipeline
output) and `multilingual/` (the filters and the training stores).

The stages above walk a dataset once per stage and keep its audio between them. The
multilingual data does not stay on disk, so it goes through one pass that reads every
utterance once and keeps only what training needs (`utterance_pipeline.py`):

| step | where | what |
| --- | --- | --- |
| 1 | CPU | decode, mono, 24 kHz |
| 2 | CPU | cut long silences with Silero VAD (`vad.py`); no speech: dropped |
| 3 | CPU | loudness to -23 LUFS, as the stores and the prompt frontend |
| 4 | CPU | normalize and phonemize the transcript (`voxtream/utils/text`) |
| 5 | GPU | word alignment: Seamless, or the MMS aligner (`voxtream/utils/aligner/mms.py`) |
| 6 | GPU | phoneme alignment with Clap-IPA inside the word spans |
| 7 | GPU | speaker embedding of the first 3 s (ReDimNet2-B3) |
| 8 | GPU | Mimi codes of the utterance, 32 codebooks |

Silence (step 2): silence before and after the speech is cut to 0.2 s, a pause inside the
utterance is kept as it is up to 1.0 s and shortened to 1.0 s beyond that. Every
timestamp and the codes are on the timeline of the audio after this step.

Word aligner (step 5): `languages.py` names the aligner of each language, Seamless for
the 38 languages it was trained on and MMS for the rest. A transcript with a number in
digits goes to MMS in any language: MMS has a wildcard for a word that is not spelled
out, while Seamless gives the digits the time of a few characters. After Clap-IPA the two
paths give the same word boundaries: on German and Bulgarian, where both work, they
differ by 0 ms in the median and 10-20 ms on average.

### Input

A protocol parquet with `path` (relative to the audio root, no extension), `lang` (a code
of `voxtream/utils/text/languages.py`) and `text`; any other column is carried through.
`fleurs_r.py` builds one from a download of `google/fleurs-r`:

```bash
D=/data/fleurs-r
hf download google/fleurs-r --repo-type dataset --local-dir $D/raw
python -m voxtream.utils.dataset.corpora.fleurs_r extract -r $D/raw -a $D/audio -j 8
python -m voxtream.utils.dataset.corpora.fleurs_r protocol -r $D/raw -a $D/audio -o $D/protocol.parquet
```

### Run

The pipeline needs these packages on top of `requirements.txt`:

- `espeakng-loader`: espeak-ng 1.52 (the 1.50 of Ubuntu 22.04 has no Ukrainian or
  Belarusian),
- `uroman` for the MMS aligner; `resampy loguru overrides sentencepiece` for the Seamless
  aligner of `forced-aligners-bench`,
- for the languages espeak-ng cannot read (`voxtream/utils/text/g2p_frontends.py`):
  `pypinyin jieba` (Mandarin), `pyopenjtalk-plus` (Japanese), `ToJyutping pycantonese`
  (Cantonese), `pythainlp` (Thai), `renikud-onnx` (Hebrew), `catt-tashkeel-cpu`
  (Arabic), `epitran` (Maltese, Mongolian, Burmese); `requirements.txt` has them.
  `catt-tashkeel-cpu` is `catt-tashkeel` 1.0.2 with `onnxruntime` in place of
  `onnxruntime-gpu`, which would replace the `onnxruntime` already there.

```bash
python -m voxtream.utils.dataset.pipeline.utterance_pipeline \
    -m $D/protocol.parquet -a $D/audio --audio-suffix .wav -o $D \
    --aligner-root /path/to/forced-aligners-bench --gpus 0,1,2,3 --procs-per-gpu 2 -nw 4
python -m voxtream.utils.dataset.pipeline.utterance_pipeline -m $D/protocol.parquet -o $D --merge
```

The protocol is cut into shards of `--shard-size` rows of one language, written under
`$D/parts`; a rerun skips the shards that are there, and `--langs` limits a run to some
languages. One RTX 3090 process does about 90x real time on a Seamless language and 400x
on an MMS language; a loader worker does 65x, almost all of it the VAD.

### Output

```
metadata.parquet     one row per utterance kept, in protocol order: the protocol columns,
                     durations before and after trimming, what was cut, loudness, the
                     aligner, word and phoneme counts, `num_frames` and `code_start`
alignment.parquet    words, phonemes and punctuation of the same rows (`alignment_store.py`)
spk_emb.npy          float16 [rows, 192], L2-normalized
mimi_codes.npy       uint16 [total frames, 32]; utterance i is
                     `codes[code_start[i] : code_start[i] + num_frames[i]]`
dropped.parquet      the protocol rows that were left out, with the reason
meta.json            settings and totals
```

`alignment.parquet` replaces the two JSON files per utterance of the English pipeline.
One row holds the words (with the span and confidence the word aligner gave them), the
phonemes with their Clap-IPA times and the punctuation, timestamps in integer
milliseconds. It takes about 0.6 kB per utterance where the JSON pair takes 5.3 kB before
the block overhead of two small files. `AlignmentStore` reads it by row;
`to_legacy(row)` returns the dictionary the `{name}.json` held.

`metadata.parquet` is what to filter on before building stores: `n_words_text - n_words`
is the number of words an aligner lost, `foreign` the words espeak read with the rules
of another language, `unread` the tokens no reader had phonemes for, `score_mean` the
mean word confidence (comparable within one `aligner` only), and `n_phones / duration`
catches the recordings that do not hold their transcript.

The Mimi codes are encoded in float32 with the TF32 convolutions of cuDNN switched off,
which is what makes the codes of an utterance the same whatever it is batched with
(99.99% of them; 96.6% with TF32, the PyTorch default, which is how the FLEURS-R store
was made). Lower precision is faster and not reproducible: against float32, float16
keeps 99.7% of codebook 0 and 64% of codebooks 16-31, bfloat16 97% and 7%, and both
change with the shape of the batch. `--mimi-half` switches to float16, which the English
stores used.

### Check

`utterance_check.py` checks a merged output and writes `verify.json` and `summary.json`
(hours, losses and quality counters, in total and per language and split):

```bash
python -m voxtream.utils.dataset.pipeline.utterance_check -m $D/protocol.parquet -o $D \
    -a $D/audio --audio-suffix .wav --gpu 0
```

It tests that every protocol row is kept or dropped exactly once, that the arrays have
the rows and frames the metadata says, that every alignment is consistent, and - with
`-a`, while the audio is there - that 100 random utterances give the stored text, codes
and speaker embedding when they are processed again. It exits with 1 if anything fails;
delete the audio only after it has passed.

### Common Voice, one language at a time

`common_voice.py` runs all of the above for one language of Common Voice 22 restored
with Sidon (`sarulab-speech/commonvoice22_sidon`, gated: accept its terms and log in
with `hf auth login`):

```bash
python -m voxtream.utils.dataset.corpora.common_voice ca -o /data/commonvoice22-sidon \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

It downloads and unpacks the `train` and `other` shards of the language (a shard is
deleted as soon as it is unpacked), writes the protocol, runs the pipeline on the one
GPU, merges, checks, and deletes the audio once the check has passed. What stays in
`/data/commonvoice22-sidon/ca` is the output described above, `protocol.parquet`,
`summary.json`, `verify.json` and `listing.json` (the shards it was made from). The
protocol keeps the Common Voice columns: `client_id` (the speaker), `up_votes`,
`down_votes`, `age`, `gender`, `accent`, `variant`, the `split` and the name of the
original `clip`.

- A run that stopped continues when the same command is run again: unpacked shards and
  finished pipeline shards are skipped.
- `--list` shows the 75 languages with the size of their download and their state.
- `--threads` (10) bounds the CPU use: at most that many download processes, then
  `--procs` (2) pipeline processes with `threads / procs - 1` loader workers each, all
  single-threaded.
- `--steps fetch,protocol` stops before the GPU is needed; `--keep-audio` leaves the
  audio in place.

### Emilia, one language at a time

`emilia.py` is the same driver for the `Emilia` part of `amphion/Emilia-Dataset` (gated,
CC BY-NC; `cmn`, `de`, `en`, `fr`, `ja`, `ko`):

```bash
python -m voxtream.utils.dataset.corpora.emilia ko -o /data/emilia \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

It takes the shards of `Emilia/KO` (40 shards, 4.7 GiB, about 200 hours of 24 kHz mp3)
through the same steps and leaves the same files in `/data/emilia/ko`. The protocol
path of a clip is `{shard}/{id}`, as `KO-B000000/KO_B00000_S00000_W000000`, and the
protocol keeps what Emilia says about a clip: `speaker`, `dnsmos`, and its duration as
`source_duration`. The transcripts are automatic. The options are those of
`common_voice.py`, without `--list`.

### Emilia, a large language shard by shard

Mandarin is 920 shards and 1,178 GiB, about 50,000 hours: its audio cannot be on the
disk at once, and one GPU would take months. `emilia_stream.py` does a language one
shard at a time, with as many jobs as there are GPUs:

```bash
# one job on a GPU, 5 CPU threads; one job per GPU
python -m voxtream.utils.dataset.corpora.emilia_stream cmn -o /data/emilia \
    --aligner-root /path/to/forced-aligners-bench --gpu 0 --threads 5
python -m voxtream.utils.dataset.corpora.emilia_stream cmn -o /data/emilia --status  # where the work is
python -m voxtream.utils.dataset.corpora.emilia_stream cmn -o /data/emilia --merge   # when the shards are done
```

A job takes a shard that no job has, downloads it, unpacks it, runs the pipeline, the
merge and the check on it (20 utterances re-encoded), deletes the shard and its audio,
and takes the next one. The jobs share the work through `cmn/claims/`, one file per
shard that a job holds locked while it works; the lock goes with the process, so a job
can be stopped (Ctrl-C, or `kill` of the pid it prints) and started again at any time
and on any GPU, and a shard that was in work is continued by the next job that looks.
A shard whose check fails keeps its audio and is reported by `status`; a job stops
after three shards in a row have failed. A job needs room for one shard and its audio,
10 GiB at most.

A shard leaves the output of `emilia.py` for itself in `cmn/shards/{shard}`. `merge`
joins the shards, in their order, into the usual files in `cmn`, runs the check on the
whole (its accounting and structure; the re-encoding was done shard by shard) and
deletes `shards/`. `PARTIAL=1` merges the shards that are done and keeps `shards/`, so
the rest can be done and everything merged again. The merged codes of Mandarin are
about 145 GiB, and the merge needs that much room on top of the shards.

Emilia's `dnsmos` of a clip is kept in the protocol; no clip is left out by it.

### Webinars

`webinars.py` is the same driver for `TeraTTS/webinars` (public, MIT): Russian
educational webinars, 315,085 segments of 20-30 s, 2,065 hours, 256 GiB of FLAC inside
965 Parquet shards.

```bash
python -m voxtream.utils.dataset.corpora.webinars -o /data/webinars \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The output goes to `/data/webinars/ru`. The repository is read without a token, at the
revision it had when the run began. There are no speaker labels: the protocol keeps
`recording_id` (the webinar), `start_seconds` and `end_seconds` in it,
`removed_pause_seconds`, `sample_rate`, and the dataset's duration as
`source_duration`.

The transcripts are automatic and full of numbers in digits (more than half of the
segments have one) and of Latin words. The driver has a step of its own for that,
`normalize`, between `protocol` and `process`: it spells the transcripts out with
[RUNorm](https://github.com/Den4ikAI/runorm) (`voxtream/utils/text/ru/runorm.py`,
`pip install --no-deps runorm razdel`), "139 задач" as "сто тридцать девять задач". The
protocol then has the spelled-out text as `text` and the transcript as `source_text`.
RUNorm inflects a number from its context, and is sometimes wrong; a reading that is
another number than the one written is refused and the plain cardinal kept. The step
takes about four hours for the whole dataset (ten processes on the GPU). Without it
(`--steps fetch,protocol,process,merge,verify,clean`) espeak-ng reads the digits and
most of the dataset is aligned by MMS.

### CML-TTS

`cml_tts.py` is the same driver for `ylacombe/cml-tts` (public, CC BY 4.0): read speech
from LibriVox audiobooks in Dutch, French, German, Italian, Polish, Portuguese and
Spanish, 24 kHz WAV inside Parquet shards. It takes the `train` split of one language:

```bash
python -m voxtream.utils.dataset.corpora.cml_tts pl -o /data/cml-tts \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The output goes to `/data/cml-tts/pl`. The repository is read without a token, at the
revision it had when the run of the language began. The protocol path of a clip is
`{shard}/{name}`, the name being that of its file in the dataset,
`{speaker}_{book}_{passage}-{segment}`, and the protocol keeps `speaker`, `num_words`
and `levenshtein` - the similarity, from 0 to 1, of the text and of what a wav2vec
recognizer heard, computed by the authors of the dataset; nothing is filtered on it.
`source_duration` is the length of the file: the `duration` column of the dataset is
8.8 % longer than the audio. The texts are passages of the books, with punctuation and
without digits.

The driver refuses a Python that lacks the packages of the pipeline, in which every
utterance would be dropped.

### IndicVoices-R

`indicvoices_r.py` is the same driver for `ai4bharat/indicvoices_r` (gated, CC BY 4.0):
restored, mostly extempore speech in the 22 scheduled languages of India, 48 kHz stereo
WAV inside Parquet shards. It takes the `train` split of one language:

```bash
python -m voxtream.utils.dataset.corpora.indicvoices_r gu -o /data/indicvoices-r \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The output goes to `/data/indicvoices-r/gu`. Accept the terms of the repository on its
Hugging Face page and log in first. Thirteen languages are taken, 642 GiB of shards and
415,000 clips: `as bn gu hi kn ml mr ne or pa ta te ur`. The other nine cannot be
phonemized: espeak-ng has no voice for Bodo, Dogri, Kashmiri, Maithili, Manipuri,
Sanskrit and Santali, and it reads Konkani and Sindhi (in Devanagari here) letter by
letter, by the names of the letters. All 22 could be aligned, by MMS on romanized text.

The transcripts are normalized: no digits, no Latin letters, and no punctuation either.
In Odia and Urdu a few letters that espeak-ng does not know (the Odia `wa`, the Arabic
`kaf` and `yeh`) are replaced with the ones it reads the same sound from; the protocol
keeps the text of the dataset as `source_text`. It also keeps `speaker`, `gender`,
`age_group`, `scenario` (`Extempore` or `Read`), `state`, and the `snr`, `c50` and `cer`
of the dataset; nothing is filtered on them.

### Nord-Parl-TTS

`nord_parl_tts.py` is the driver for `Aalto-Speech-Synthesis/Nord-Parl-TTS` (gated,
CC BY-NC-ND 4.0): Finnish and Swedish speech from the parliaments, 900 and 5,090 hours
of 24 kHz mp3 (32 kbit/s) in WebDataset shards, 13.7 and 72.1 GiB. It takes the best
part of the `train` split of one language:

```bash
python -m voxtream.utils.dataset.corpora.nord_parl_tts fi -o /data/nord-parl-tts \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

It has a step of its own, `filter`, between `protocol` and `process`. `protocol` writes
every clip with a text and a file to `candidates.parquet`; `filter` puts the best hours
in `protocol.parquet` and deletes the audio of the others, before the pipeline runs:

- Finnish: 500 hours, the clips with the highest `dnsmos`;
- Swedish: 2,500 hours, by `wer` (of a Swedish Whisper against the transcript) and
  `dnsmos` together. A clip is as good as the worse of its two ranks, so what is kept is
  the clips under a `wer` and over a `dnsmos`, the two limits cutting the same share of
  the hours each.

The hours are those of the clips as the dataset gives them (the pipeline trims a few
percent off). `--hours` sets another amount, `--hours 0` keeps everything.
`filter.json` has the limits the selection came to; `candidates.parquet` keeps every
clip with its `dnsmos` and `wer`, kept or not. There are no speaker labels. The Finnish
text has no punctuation; the Swedish one has it, and numbers in digits in a fifth of
the clips.

### WorldSpeech

`worldspeech.py` is the driver for `disco-eth/WorldSpeech` (public, CC BY-NC 4.0):
65,000 hours of transcribed speech from parliaments, broadcasters and audiobooks in 127
language-region configs, 24 kHz Ogg Opus inside Parquet shards, each clip with a
`human_transcript`, the character error rate of a recognizer against it (`cer`), an
SNR estimate (`snr`) and DNSMOS scores (`dnsmos_ovr`). It takes the best hours of the
`train` split of one language, which may be several configs (`el`: `el_cy`, `el_gr`):

```bash
python -m voxtream.utils.dataset.corpora.worldspeech az -o /data/worldspeech \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The steps differ from the other drivers: the shards are downloaded and kept (`fetch`),
every clip with a transcript goes to `candidates.parquet` (`protocol`), the clips to
keep are chosen (`filter`), only their audio is written and the shards are deleted
(`unpack`), then the pipeline runs as usual. `filter` keeps a clip with a `cer` of at
most 0.15 (`--max-cer`) and a transcript in the language, and of those the best 100
hours (`--hours`) by `snr` and `dnsmos_ovr` together, the way Nord-Parl-TTS ranks by
two measures; a language with fewer hours keeps them all. `filter.json` has the amounts
at each stage and the limits the selection came to.

"In the language": the parliaments of South Africa, Botswana and New Zealand work in
English as well, and English passes the `cer` limit more easily - most of what passes
it in Setswana is English. A clip of `af`, `mi` or `tn` is left out when a quarter of
its words are English function words, a clip of `kk` when it has no letter that only
Kazakh has (the parliament speaks Russian as well), a clip of `ro` when it has Cyrillic
letters. Words of another language inside a sentence stay.

The driver knows the 25 languages of the data plan that had less than 100 hours and
have audio and usable transcripts here: `af am az cmn el fa gu he hi hy id kk kn mi ml
mn mr ms om pl ro sq ti tn tr`. Left out: Burmese and Vietnamese (no audio in the
dataset), Irish (hardly any clip has a transcript, and none of those passes), Arabic (transcripts damaged by PDF extraction or spelled without ta marbuta
and hamza, and recitation of the Quran), Luxembourgish (1 % of the clips pass the `cer`
limit, mostly quotations in other languages) and Punjabi (4 hours with broken vowel
signs). The transcripts are cut out of longer documents: in 5 to 25 percent of the
clips, depending on the config, the first or the last word is cut short. Half of the
Kannada clips have a zero written for the anusvara inside a word; the driver puts the
anusvara back. There are no speaker labels.

The driver also takes Portuguese (`pt`: `pt_br`, 1,764 hours of the card), asked for
later although it had more than 100 hours. Little of it passes: the transcripts of the
Brazilian parliament are shifted against the audio by a few words, their `cer` has a
median of 0.23, and about 9 hours are within 0.15.

### KazakhTTS2

`kazakh_tts.py` is the driver for `issai/KazakhTTS` (public): five professional
narrators reading news, books and Wikipedia in Kazakh, 272 hours of 22.05 kHz audio
(36, 26, 48, 103 and 58 hours for `F1`, `F2`, `F3`, `M1`, `M2`), in one archive split
into six parts (33 GiB). It takes a sample of every speaker:

```bash
python -m voxtream.utils.dataset.corpora.kazakh_tts -o /data/kazakh-tts \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The output goes to `/data/kazakh-tts/kk`. The parts are downloaded and kept (`fetch`),
the archive is read through once for the transcript, the speaker and the length of
every clip (`protocol`, `candidates.parquet`), up to 10 hours (`--hours`) of every
speaker are drawn at random with `--seed` (`sample`, `protocol.parquet`,
`sample.json`), the archive is read through again for the audio of those clips and the
parts are deleted (`unpack`), then the pipeline runs as usual. The sample is random
because the clips have no measure of quality to rank them by. The protocol path of a
clip is `{speaker}/{id}`, and the protocol keeps `speaker`. The first corpus of the
repository, `ISSAI_KazakhTTS.tar.gz`, is not read.

More of every speaker is taken by a second run into a folder of its own:

```bash
python -m voxtream.utils.dataset.corpora.kazakh_tts -o /data/kazakh-tts --hours 10 \
    --after-hours 10 --name kk-2 --aligner-root /path/to/forced-aligners-bench --gpu 0
```

`--after-hours 10` leaves out the clips that a run of 10 hours with the same seed took
- the order of the clips of a speaker depends on the seed alone, and this draw starts
where that one stopped - so `/data/kazakh-tts/kk-2` shares no clip with
`/data/kazakh-tts/kk`. The two are parts of one language for the stages that follow.

### EuroSpeech

`eurospeech.py` is the driver for `disco-eth/EuroSpeech-24kHz` (public, MIT):
parliamentary speech of 20 European countries, 50,000 hours with a character error rate
under 20 %, clips of 10 to 20 s as Ogg Opus inside Parquet shards, each with a
`human_transcript` (the official record, not always what was said) and the `cer` and
`wer` of a recognizer against it. It takes the best hours of the `train` split of one
language, in two rounds:

```bash
python -m voxtream.utils.dataset.corpora.eurospeech bs -o /data/eurospeech \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

1. `index`, `protocol`, `filter`: what the shards say of their clips is read without
   their audio - by byte ranges, a megabyte of a shard of 600 - and the best 200 hours
   (`--hours`) by `cer` and `wer` together are shortlisted, the way Nord-Parl-TTS ranks
   by two measures (`shortlist.parquet`, `filter.json`).
2. `unpack`: the shards are downloaded, the clips of the shortlist are decoded and each
   shard is deleted when it is done. Every shard has such clips, so the whole language
   is downloaded, but it is never on the disk at once.
3. `dnsmos`, `select`: the shortlist is trimmed by the voice activity detector and set
   to -23 LUFS, as the pipeline does, DNSMOS P.835 is computed on that (`dnsmos.py`,
   `dnsmos.parquet`), and the half (`--keep`) of the trimmed hours with the best overall
   score goes to `protocol.parquet` (`select.json`); the other audio is deleted.
4. `process`, `merge`, `verify`, `clean`, as usual.

The clips start with up to a second of audio from before their own start, which a
player skips by the timestamps of the stream and libsndfile refuses to open. `unpack`
decodes a clip with `ffmpeg`, keeps its last `duration_seconds` and writes FLAC at
24 kHz; `ffmpeg` has to be on the PATH.

`dnsmos.py` is a step of its own, usable on any protocol with its audio. The DNSMOS
model is a small convolutional network that onnxruntime runs at a window a second on a
CPU thread; here its weights are read out of the ONNX file of the challenge and the
same network runs in PyTorch on the GPU, some hundreds of windows a second, with the
scores of the original to four decimals.

The driver knows the 13 languages of the data plan that had less than 100 hours and
are in the dataset: `bg bs da et hr is lt lv mt nb sk sl sr` (1,525 GiB of shards).
Maltese clips in English are left out, as in WorldSpeech. There are no speaker labels;
the protocol keeps `video_id`, the session.

The driver also takes Portuguese (`pt`: `portugal`, 163 GiB, 3,294 hours), asked for
later although it had more than 100 hours. It is the Portuguese of Portugal, phonemized
with the Brazilian voice of the data plan.

Ukrainian (`uk`) is not in the 24 kHz repository: it is read from the first
release, `disco-eth/EuroSpeech` (`ukraine`, 539 train shards, 225.8 GiB, 16 kHz stereo
WAV), with the same columns and the same two rounds. A clip in Russian is left out - a
transcript with a letter that only Russian has, or of four words and more with no
letter that only Ukrainian has. Because the audio is 16 kHz, the clips that the second
round keeps are restored with Sidon before the pipeline (`enhance`, see below);
DNSMOS has ranked them as they came. `--no-sidon` leaves the step out.

### Sidon for 16 kHz audio

`sidon_restore.py` restores the audio of a protocol with Sidon v0.1
(`sarulab-speech/sidon-v0.1`), the model that restores a prompt in the generator, and
writes it as 48 kHz FLAC next to the original:

```bash
python -m voxtream.utils.dataset.pipeline.sidon_restore -m /data/x/protocol.parquet \
    -a /data/x/audio --audio-suffix .wav -o /data/x/audio_sidon --gpu 0
```

It is the `enhance` step of the drivers whose audio is 16 kHz: the Ukrainian of
EuroSpeech and `amharic-tts-clean` (`--below 24000` restores the clips under 24 kHz
alone and writes the others as they are, for a corpus that mixes the two). The pipeline
then reads `audio_sidon/`, so the silence trimming, the loudness (-23 LUFS), the
alignment, the speaker embedding and the Mimi codes are those of the restored audio.
An RTX 3090 restores about 65 hours of audio in an hour. The faster port of the model,
Sidon-Triton, does not load on that GPU: its decoder kernels are sized for the shared
memory of an H100.

### More corpora from the Hub

`hf_corpora.py` is one driver for the smaller corpora, a row of its `CORPORA` each:
where the train files are, which column has the audio, the text and the speaker.

```bash
python -m voxtream.utils.dataset.corpora.hf_corpora --list
python -m voxtream.utils.dataset.corpora.hf_corpora rasa gu -o /data \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The output goes to `/data/{folder}/{lang}`, `/data/rasa/gu` here. Only the `train`
split of a corpus is taken.

| name | repository | languages | what is taken |
| --- | --- | --- | --- |
| `rasa` | `ai4bharat/Rasa` (gated) | gu pa kn sd | two speakers a language, 51 to 56 hours, 48 kHz; `style` is kept |
| `amharic-tts-clean` | `hayuLabs/amharic-tts-clean` | am | the `core` config, 65 hours, 16 kHz: restored with Sidon |
| `akylai` | `the-cramer-project/Akylai_voice_dataset_mk4_Base` | ky | one speaker, 13 hours, 44.1 kHz |
| `clartts` | `MBZUAI/ClArTTS` | ar | one speaker, 12 hours of Classical Arabic with its vowels written |
| `openslr-32` | `voice-biomarkers/openslr-32-hq-SA-languages-Afrikaans` | af | 9 speakers, 3 hours, 48 kHz |
| `coral-tts` | `CoRal-project/coral-tts` | da | two speakers, 44.1 kHz |
| `waxal` | `google/WaxalNLP`, the ASR part | om ti am | about 190 hours a language, 48 kHz MP3, many speakers |
| `mana-tts` | `MahtaFetrat/Mana-TTS` | fa | one speaker; the best 50 of 114 hours by the `CER` the corpus gives |
| `tatar-tts` | `issai/TatarTTS` | tt | two speakers, 70 hours; a zip inside a split zip, read in place |
| `dialogs-ru` | `langswap/dialogs-ru-emotional-conversations` | ru | three actors in dialogs, 12 styles; `emotion` and `accent_text` are kept |
| `bu-tts` | `techiaith/bu-tts-cy-en` (gated) | cy | the Welsh of a Welsh and English corpus |
| `feruza-speech` | `k2speech/FeruzaSpeech` (gated) | uz | one speaker, 52 hours of a novel and of news, 16 kHz: restored with Sidon |

The protocol path of a clip is `{file}/{row}`, its place in a file of the corpus, and
the protocol keeps `speaker`, `source_duration`, `source_rate` and the columns the
corpus names. `--shards N` takes the first N files alone, for a trial; `--hours` sets
the hours of a corpus that chooses its best ones.

- The Amharic of `amharic-tts-clean` and of `waxal` is the same recordings, at 16 kHz
  in the first and at 48 kHz in the second. `waxal am` leaves out the recordings that
  the `core` train split of the first has, by their ids.
- The Sindhi of Rasa is written in Devanagari and the Sindhi of Common Voice in Arabic
  letters. The voice of espeak-ng reads both, but for the dot under a Devanagari letter,
  which `g2p.py` takes off the text and puts back on the phoneme (`sindhi_dotted`).
- ClArTTS has the short vowels of every word written. The Arabic front end reads a
  word that has them as it is written and asks CATT for the others.
- `MBZUAI/ArVoice` is left out: what its repository holds is 20,056 clips made with
  commercial synthesizers and 2.4 hours read by one person (the six voice artists of
  the paper are given on request).
- A fifth of the clips of `dialogs-ru` that its `train.csv` names have no file in the
  repository and are left out. Its ten thousand loose files are more requests than the
  Hub answers without a login (HTTP 429 after some hundreds), so it is read with the
  token of the login although it is public, and the fetch waits and goes on when the
  Hub slows it down.
- FeruzaSpeech has every text in Cyrillic and in Latin letters. The Latin one is taken:
  the voice of espeak-ng reads it as Common Voice Uzbek is read and spells out some
  Cyrillic letters. Its terms allow research and the release of model weights, not
  commercial use.
- `bu-tts`: its columns are found by their names, and a run that finds no text or no
  audio stops and names them.

### YO-CPT-ru

`yo_cpt.py` is the driver for `NCSpeech/YO-CPT-ru` (public): Russian speech from
YouTube, about 5,200 hours in clips of up to 30 s, 24 kHz, each with a quality score
(`mos_score`), in 379 Parquet shards (940 GiB). It takes the best hours:

```bash
python -m voxtream.utils.dataset.corpora.yo_cpt -o /data/yo-cpt-ru \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The output goes to `/data/yo-cpt-ru/ru`. `index` reads what the shards say of their
clips by byte ranges, without the audio; `filter` keeps the best 500 hours (`--hours`)
by `mos_score` and length - a clip is as good as the worse of its two ranks, as in
Nord-Parl-TTS, so the clips over a limit of score and over a limit of length are kept
(`filter.json` has the two limits); `unpack` fetches the audio of those clips a row
group at a time, and no row group without one. `text` is the punctuated transcript of
the dataset without its stress marks, `text_stress` keeps them ("прив+ет"); `speaker`
is the speaker across recordings where the dataset has one, else the speaker of the
recording.

The stress marks of the dataset are taken for what RUAccent gives the other Russian
sets (`stress`, the step after `verify`): `ru_stress.py --column text_stress` writes
them as `stress.parquet` and `stress.json`, and `ru_stress.py --place` puts the
Russian stress mark on the phonemes from them. RUAccent is not run on this dataset.

### viVoice

`vivoice.py` is the same driver for `capleaf/viVoice` (gated, CC BY-NC-SA 4.0): 1,017
hours of Vietnamese from 186 YouTube channels, made for speech synthesis - 24 kHz WAV
cleaned of noise and music, a sentence per clip with capitals and punctuation, and the
channel of every clip, in 354 Parquet shards (157 GiB). It takes all of it:

```bash
python -m voxtream.utils.dataset.corpora.vivoice -o /data/vivoice \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The output goes to `/data/vivoice/vi`. Ask for access on the Hugging Face page of the
repository and log in first. The protocol path of a clip is `{shard}/{row}`, its place
in the shard, and the protocol keeps `channel` - not a speaker: there are no speaker
labels - and the length of the file as `source_duration`. The audio takes about 160 GiB
until the run is over.

### SASPEECH

`saspeech.py` is the driver for OpenSLR 134 (non-commercial): 30 hours of Hebrew by one
speaker, recorded in a studio for a podcast, 44.1 kHz. It is downloaded from a mirror
of OpenSLR, not from the Hub:

```bash
python -m voxtream.utils.dataset.corpora.saspeech -o /data/saspeech \
    --aligner-root /path/to/forced-aligners-bench --gpu 0
```

The output goes to `/data/saspeech/he`. The corpus has 4 hours of utterances with
hand-corrected transcripts (`gold`) and 26 hours of recordings cut at silences, a
second to six minutes long, with the transcript of a recognizer (`auto`). The times of
that transcript are whole seconds laid end to end, of no use for cutting, and half of
the hours are in recordings of over 40 s. So `protocol` makes the clips itself: a
recording of up to 20 s (`--clip-seconds`) is a clip, a longer one is aligned to its
transcript with the MMS forced aligner and cut at pauses - a tenth of a second between
two words that is 25 dB under the level of the recording - into clips of up to 20 s,
at the end of a sentence where there is one. `segment.json` says how many recordings
were cut and what was left out.

The transcripts carry vowel marks added by a program. The Hebrew phonemizer reads text
without them, so the protocol has the unmarked text as `text` and the original as
`source_text`. Numbers from 10 up are in digits, which that phonemizer leaves unread.
The protocol also keeps `speaker` (one), `subset`, `session` and `align_score`.

`--hours` takes a part of the corpus, the hand-corrected part first.

### Filters and training stores

Every processed dataset from the outputs above is taken to training stores, without
the audio and without writing into the outputs, by these steps in this order:

| step | module | what |
| --- | --- | --- |
| `stats` `thresholds` `transcript` | `transcript_filter.py` | transcripts that cannot be what the audio says |
| `durations` `score` `filter` | `multilingual_alignment_filter.py` | failed and suspicious alignments |
| `overlap` | `eval_overlap.py` | utterances that overlap with the evaluation sets (runs before `filter`) |
| `entries` | `multilingual_entries.py` | utterances of one voice grouped into entries of ~80 s |
| `stores` | `multilingual_stores.py` | one store per dataset and language |
| `silence` | `silence_tokens.py` | the silence tokens of every store, on a GPU |

A module reads the processed datasets (`-d`) and keeps the tables of its steps in a
work folder (`-w`); `multilingual_stores.py` writes the stores (`-o`), and
`silence_tokens.py` runs on one store (`-d STORE`). `-j` processes run a step. A step
skips what is there, so a stopped run goes on; `--force` redoes it. A *part* is one
output folder of the pipeline (`multilingual_corpus.py`); every table of a step is row-aligned with the
`metadata.parquet` of its part and lives under `WORK/parts/{part}/`.

**Transcript filter.** Four tests per language, the utterances of all its datasets
together:

| test | value | what it catches |
| --- | --- | --- |
| rate | characters per second | a transcript shorter or longer than the speech |
| words | unique words per second | a recognizer that loops, a text too long for its audio |
| word length | the longest word, characters | glued text, spelled-out codes, nothing but one-letter words |
| script | letters of another writing system or alphabet | words the phonemizer reads by the wrong rules |

The characters are the letters, marks and digits of `text_norm`; the words are those
of the alignment, so Mandarin, Japanese or Thai are counted in the words their
phonemizer cut them into. The first three tests are cut where the tails of their
histograms begin: on a log scale the body of a histogram is close to a normal curve,
skewed, so each side gets its own width (median to the 16th or 84th percentile) and
the limit is 3.5 widths out - or the valley before a second hump, if one comes first.
A clean language loses a few utterances in ten thousand, a language with a tail of
errors loses the tail. `WORK/histograms/{lang}.png` shows every histogram with its
limits and `WORK/transcript_thresholds.json` holds them; to set a limit by hand, edit
it there, add `"fixed": true` to the language and run the steps from `transcript` on.

The script test takes the writing systems of a language from a table in
`transcript_filter.py` and its alphabet from the data: a letter is in it if 0.05 % of
the utterances of the language have it, so German has "é" and not "ø". Han, Hangul
and kana are taken whole. Latin words in Japanese stay when the Japanese front end
read them by its own rules ("NPO" as "enupiio") and go when espeak-ng read them as
English; no other front end transliterates, so elsewhere an utterance with a word in
another script is left out. `WORK/transcript_filter.csv` has what every test drops
per language and dataset.

**Alignment filter.** `emilia_alignment_filter.py` for this corpus: a duration model
per language and phoneme (`WORK/duration_model.json`), the same four features per
utterance - `stretch`, `squash`, `rate`, and `aligner_off`, the share of words that
Clap-IPA put more than 0.2 s from where Seamless or MMS had them - combined the same
way, and the `DROP` share (2 %) of every language with the worst score left out.
Before that an utterance is left out as a failed alignment if the text had a word the
phonemizer could not read or the aligner lost: its audio holds speech no phoneme
stands for. A single phoneme that is far too long (more than 5 spreads over the tempo
of its utterance: 0.3 to 1 s in the middle of a word) does not cost the utterance; it
is written as the unknown token in the store, as a phoneme outside the vocabulary is.
`WORK/parts/{part}/filter.parquet` is the verdict of both filters (`keep`, `reason`,
`score`, `outliers`), `WORK/filter.csv` the hours per reason, language and dataset.
`MIN_HOURS` (10) leaves out a language that has less than that left after both
filters: no entry and no store is made of it.

**Evaluation overlap.** FLEURS-R and Common Voice are also what test sets are made
of: FLEURS-Multilingual-102 draws on the dev and test splits of FLEURS, the MiniMax
set and Seed-TTS test-en take their prompts from Common Voice, and CV3-Eval has
sentences of Common Voice. `eval_overlap.py` reads the evaluation sets under
`DATASETS` (CV3-Eval, Seed-TTS, MiniMax) and the list of
FLEURS-Multilingual-102 in the Hugging Face cache, and marks an utterance of the two
sources if it is of a split that is not for training (`split`: the dev and test splits
of FLEURS-R, which the pipeline also processes), if its recording is the prompt of a
test item (`audio`), or if its transcript is the text of a test item or of a prompt,
whoever reads it (`text`; texts are compared by their letters and digits alone). The
`filter` step gives such an utterance the reason `evaluation`, after the cut of its
language was made, so nothing changes for the utterances that stay.
A text of one or two words is no overlap by itself ("no", "Firefox": Common Voice has
thousands of recordings of such a word). An utterance of Common Voice also goes if it
is of the speaker of a test prompt (`speaker`): the `overlap` step embeds the prompts
of the MiniMax set and of CV3-Eval with the speaker encoder of the pipeline (on the
GPU, the files prepared by `-j` processes) and holds them against `spk_emb.npy` of
the same language. The speaker label of a prompt recording that is in the data goes
whole. For the two prompts a language of the MiniMax set, so does a label whose
utterances are at 0.55 or more to a prompt on average and any utterance at 0.70 or
more; a prompt of CV3-Eval, of which there are hundreds a language, names a speaker
only where its own recording is found (its transcript, at 0.70 or more).
`WORK/eval_overlap.csv` has what every reason takes per store.
A new evaluation set is one more reader in `eval_overlap.py`.

**Entries.** An entry is ~80 s (68 to 92) of one voice, of one language and one
dataset, as in the English stores. Where a dataset names its speakers (Common Voice,
CML-TTS, IndicVoices-R, KazakhTTS2, SASPEECH, Emilia), the utterances of a label are
clustered by their speaker embeddings (cosine similarity 0.5, as for the English
Emilia) and every cluster is cut into entries in the order of the dataset; an entry
never crosses a label. Where it does not (FLEURS-R, Webinars, Nord-Parl-TTS,
WorldSpeech, EuroSpeech, viVoice), the utterances of the language are cut into
buckets of similar embeddings and clustered there, with the stricter 0.6. Emilia's
labels are the turns of a diarizer in one recording - a speaker has many, most of
them too short for an entry - so what its labels cannot place is pooled over the
labels and grouped as an unlabelled dataset is, which is what the English pipeline
does. What is still left makes shorter entries, of 30 s or more, inside a label
where there are labels: a crop of the dataloader needs about 25 s, and many speakers
of Common Voice recorded less than a minute. `--min-short 0` of
`multilingual_entries.py` turns that off, `--pool-leftovers` names the datasets
treated as Emilia. `WORK/entries.csv` has the hours per stage.

**Stores.** `STORES/{dataset}/{lang}` is a store as the dataloader reads it
(`store.py`), with the phonemes split by the vocabulary of many languages (`VOCAB`,
`ATTRIBUTES`; seven streams). There is no audio to encode, so an entry is laid out in
whole frames: its utterances one after the other, each with the Mimi codes the
pipeline stored for it, the last one cut at a word followed by a pause, and the codes
of digital silence up to 80 s. The first frames after a join were encoded without
the utterance before them; they are the 0.2 s of silence an utterance starts with.
The phoneme arrays are made by the code of the English builder
(`emilia_train_arrays.assemble_entry`). `entries.parquet` of a store says which
utterances every entry holds and where; `STORES/stores.csv` lists the stores and
`STORES/stores.yaml` is the `dataset.datasets` block for a training config - whose
model then needs the sizes of the vocabulary:

```yaml
dataset_base_dir: /path/to/multilingual-stores
model:
  phone_root_vocab_size: 162
  phone_attr_vocab_sizes: [4, 2, 5, 2, 18, 17]
```

A crop that teaches the model to stop needs a word followed by ".", "?" or "!" and by
silence (`dataset/aligned.py`). IndicVoices-R has no punctuation at all, and few
transcripts of Thai (4 %), Finnish (6 %) or CML-TTS (34 %) end in a mark: the stores
of such data give almost only open-ended crops.

### Training on all languages

`configs/train_multilingual.yaml` trains one model of 80 languages from scratch, on
every multilingual store and on
the English stores of `configs/train.yaml`:

```bash
python voxtream/train.py --config-name train_multilingual \
    dataset_base_dir=STORES english_base_dir=/path/to/english/stores
```

Nothing is loaded and nothing is frozen (`model_weight_path: null`, `freeze: []`), and
the learning rate and the epochs are those of `configs/train.yaml`. An epoch is 5.0
million entries, 2.6 of them English. `dataset.datasets` is `STORES/stores.yaml` and
the two English stores; after a store of a new source
or language was built, its line goes there and its language into `model.languages`. The first
start checks every entry against the crop settings once (`.crop_index_*.npy` beside
each store). The dataset holds 13 mapped files a store open, about 3,000 for these 230
stores, and raises the limit of open files of its process to what the system allows
(`store.raise_file_limit`; a shell gives 1,024 by default).

- **Vocabulary.** The English stores have the vocabulary of English (62 root tokens,
  five streams), the multilingual stores the extended one. The English stores are not
  rebuilt: `dataset.phoneme_vocab` names the vocabulary of the model, and the dataloader
  rewrites the tokens of a store built with another one as it reads them
  (`vocab_convert.TokenRemap`).
- **Language.** `model.languages` lists the language codes. Each has an embedding that
  is added to every phoneme embedding on the input of the phoneme transformer; token 0
  is the unknown language. A store is of the language of its `meta.json`, or of the
  `lang` given with its path in `dataset.datasets` (the English stores). A share of
  the samples (`dataset.cfg_prob`) trains under the unknown language, which is what
  the unconditional row of classifier-free guidance speaks under:
  `SpeechGenerator.generate_stream(..., language="de")` sets the language of the
  conditional row. The training run leaves `config.json` (with the languages) and
  `phoneme_vocab.json` in its folder for the generator config
  (`configs/generator.json` for VoXtream3; "Other languages" in the README of the
  repository).
- **Latent input.** The temporal transformer reads the 28 codebooks of the MoG step as
  the projection of their latent in every frame (`mog_input_codebooks: 28`,
  `mog_input_prob: 1.0`), the acoustic prompt included (`mog_input_prompt: true`; the
  release reads the embeddings of all codebooks there). Those codebooks then have no
  embeddings in the model, 58.8 M parameters less; their padding and unknown tokens
  have one vector each (`mog_input_special`). The checkpoints of the run hold the
  projection, so their generator config names no projection file
  (`mog_input_proj_name: null`).
- **From scratch.** The language embeddings, the tone and mark embeddings, the latent
  input and the projections of the MoG step start at zero and the rest as `Model`
  makes it.

**Fine-tuning a checkpoint instead** (the VoXtream2.5 release, five epochs at half the
learning rate). The release has the vocabulary of English, embeds every codebook and keeps its
latent projection in a file of its own; `vocab_convert.py` lays it out for this model:

```bash
python -m voxtream.utils.dataset.vocab_convert \
    --weights model.safetensors --mog-input-proj mog_input_proj.safetensors \
    --source-vocab phoneme_vocab.json \
    --target-vocab STORES/cml-tts/de/phoneme_vocab.json \
    --model-config configs/train_multilingual.yaml -o model_multilingual.safetensors
python voxtream/train.py --config-name train_multilingual \
    dataset_base_dir=STORES english_base_dir=/path/to/english/stores \
    model_weight_path=model_multilingual.safetensors lr=0.0001 max_epochs=5 \
    'freeze=[audio_embeddings,spk_emb_proj,dep_former,mog_head,mog_ar_head,mog_step_embedding,mog_prefix_proj,mog_temp_proj]'
```

Every phoneme the checkpoint knows is embedded as in it, new roots start around the
known ones, tones, marks and languages at zero, and the special tokens of the latent
input from the sums of the embeddings they had, so the converted model speaks English
as the checkpoint does. `freeze` kept the acoustic side as loaded (audio embeddings,
speaker projection, depth transformer, MoG head). Measured on 192 crops of HiFiTTS-2
with the converted release, before any training: the semantic loss of the frames after
the prompt is 1.748 with the prompt read from embeddings and 1.761 with it read
through the projection, the loss of the MoG step 0.685 and 0.720.

### Fine-tuning VoXtream3 on one language

For one of the languages of the model (`voxtream --list-languages`) and a dataset of
your own, audio files with their transcripts. The steps are those of the sections
above, on one folder.

**1. Process the audio.** Write a protocol parquet with `path`, `lang` and `text`
("Input") and run the pipeline ("Run") into `DATASETS/my-data/{lang}`:

```bash
D=/data/datasets; W=/data/work; STORES=/data/stores; L=de
P=voxtream.utils.dataset.pipeline.utterance_pipeline
python -m $P -m protocol.parquet -a /data/audio --audio-suffix .wav -o $D/my-data/$L \
    --aligner-root /path/to/forced-aligners-bench --gpus 0
python -m $P -m protocol.parquet -o $D/my-data/$L --merge
```

**2. Filter and build the store.** A folder named with `--sources` that is not one of
the corpora above is taken as a dataset without speaker labels: its utterances are
grouped into entries by their speaker embeddings.

```bash
M=voxtream.utils.dataset.multilingual
for step in stats thresholds apply; do
    python -m $M.transcript_filter $step -d $D -w $W --sources my-data
done
for step in durations score apply; do
    python -m $M.multilingual_alignment_filter $step -d $D -w $W --sources my-data
done
python -m $M.multilingual_entries -d $D -w $W --sources my-data
python -m $M.multilingual_stores -d $D -w $W -o $STORES --sources my-data \
    -v $(hf download herimor/voxtream3 phoneme_vocab.json)
python -m voxtream.utils.dataset.silence_tokens -d $STORES/my-data/$L
```

Both filters set their limits from the data they are given; `$W/transcript_filter.csv`
and `$W/filter.csv` say what they dropped. The store is built with the vocabulary of
the model (`-v`), so a phoneme the model does not have becomes the unknown token
(`unknown_phonemes` of `$STORES/stores.csv`).

**3. Train** from the weights of the release, with the store in place of the stores of
`configs/train_multilingual.yaml`:

```bash
python voxtream/train.py --config-name train_multilingual \
    dataset_base_dir=$STORES english_base_dir=null \
    '~dataset.datasets' "+dataset.datasets={my_data: my-data/$L}" \
    dataset.phoneme_vocab=my-data/$L/phoneme_vocab.json \
    model_weight_path=$(hf download herimor/voxtream3 model.safetensors) \
    lr=0.00005 max_epochs=20 batch_size=64 gpus=1 strategy=auto \
    'freeze=[audio_embeddings,spk_emb_proj,dep_former,mog_head,mog_ar_head,mog_step_embedding,mog_prefix_proj,mog_temp_proj]'
```

These settings are a starting point: the commands were run end to end on a 3-hour set,
but no fine-tuned model has been evaluated.

- `freeze` keeps the acoustic side as loaded (audio embeddings, speaker projection,
  depth transformer, MoG head), as the training of the release did: 286 M of the 456 M
  parameters are trained.
- `lr` is half the 1e-4 of the release. It rises from `initial_lr` over the first
  `warmup_epochs` (one) of the `max_epochs` and falls linearly after that.
- Count the length in steps: an epoch is `entries / (batch_size x GPUs)` steps, about
  70 for 100 hours (4,500 entries) at batch 64. Set `max_epochs` for a few thousand
  steps, keep the checkpoints (one an epoch, or `checkpoint_every_n_steps`) and choose
  among them on sentences that are not in the data. Batch 64 was tested on an H200; 12
  fits an RTX 3090.
- Nothing holds the other languages in place: expect them, and cloning a voice across
  languages, to get worse the longer the run.

**4. Export** a checkpoint with `voxtream.utils.export_model` ("Inference with a
trained model" in the README of the repository), giving it `config.json` and
`phoneme_vocab.json` of the run folder.

A language the model does not have needs more than this: a front end and an aligner
in `voxtream/utils/text/languages.py`, and a new row of the language embedding.

### Phoneme vocabulary of many languages

`phoneme_stats.py` counts the phonemes of every processed dataset and writes the
vocabulary (`valid_phoneme_vocab.json`, `valid_phoneme_attributes.json`); see its
docstring for the tables and the cutoff. `phoneme_vocab.py` reads the two files:

```python
vocab = PhonemeVocab.from_counts(vocab_path, attributes=attributes_path)
```

is a vocabulary of the extended split. A phoneme is a root and what is written on it,
each a stream of its own: the stress (`prefix`), the length (`suffix`), the tone and
the marks (palatalized, aspirated, nasalized, ...; one token for the marks of a
phoneme together). With the punctuation and the end of the word that is seven streams,
the first five the same as in a vocabulary of English alone, which is what
`from_counts` gives without `attributes` and what a vocabulary file without them reads
as. `vocab.row(phoneme)` is the tokens of a phoneme on every stream, `vocab.num_streams`
and `vocab.vocab_sizes` say how many there are - the model takes them as
`phone_root_vocab_size` and `phone_attr_vocab_sizes`, however many. The inference text
path (`text_to_phone_tokens`), the training crops (`dataset/aligned.py`) and the
English array builder (`emilia_train_arrays.py --attributes-path`) follow the
vocabulary.

### Russian word stress

espeak-ng guesses the stress of a Russian word from its own dictionary and cannot tell
"з+амок" from "зам+ок". `ru_stress.py` places the stress of every Russian utterance
of a processed dataset with [RUAccent](https://github.com/Den4ikAI/ruaccent) and
writes it next to the output, which it does not touch:

```bash
python -m voxtream.utils.dataset.pipeline.ru_stress DATASET_DIR --gpu 0
```

The folder gets

| File | Content |
| --- | --- |
| `stress.parquet` | `path`, `text_stressed` (the `text_norm` of the utterance as RUAccent returns it), `word_stressed` |
| `stress.json` | the model, the versions and the counts of the run |

A dataset that marks its stresses itself needs no RUAccent: `python -m
voxtream.utils.dataset.pipeline.ru_stress DIR --column NAME` writes the same two files from the
column `NAME` of `metadata.parquet`, the text with a `+` before every stressed vowel
(`text_stress` of YO-CPT-ru, whose driver runs it). The numbers are in words before
anything is stressed, and that text writes them in digits: RUAccent reads the
normalized text of such an utterance and its forms are taken for the words the text of
the dataset does not have, those alone (`stress.json` counts them as `absent_words`).
Without the `ruaccent` package they get the empty form and keep the stress of
espeak-ng. `dialogs-ru` has such a column too (`accent_text`) and is stressed by
RUAccent like the sets without one.

`word_stressed` has one form per word of the `word` column of `alignment.parquet`, in
the same order: the word with a `+` before its stressed vowel and its `ё` restored
("все" -> "вс+ё"). Words RUAccent leaves unstressed (prepositions, particles, Latin
words) come back as they are; a compound or a word unknown to the dictionary can have
two marks.

RUAccent is set up in `voxtream/utils/text/ru/stress.py`, which is meant for
inference too (`load()`, then `stress(accent, text, words)`): the `turbo3` homograph
model, the full dictionary, and two repairs. RUAccent does not send a capitalised word
to the model that chooses between two readings, so the first word of a sentence got a
fixed and often rare one ("После обеда" as "посл+е"); and "такая" and "какая" have a
second listed reading that text does not use. On 3,000 utterances of the three sets
the homograph models differ on 0.05-0.4 % of the words; of the 135 disputed words
checked by hand `turbo3` had 73 % right, `turbo3.1` 61 %, `tiny2.1` 45 %, and the
default `turbo2` and `big_poetry` were clearly worse on prose.

The stress goes onto the phonemes as a mark of its own, "ˊ" (`RU_STRESS`), which only
Russian has: espeak-ng guesses the stress of a Russian word, so its "ˈ" and "ˌ" are
not kept. `ru.stress.mark_stress(phones, forms)` puts the mark on the vowel RUAccent
stressed and takes the marks of espeak-ng off; a word RUAccent left unstressed has
none. A word RUAccent has no reading for (no Cyrillic vowel, or vowels that cannot be
counted off against its phonemes) keeps the place of espeak-ng's primary stress, with
the Russian mark - and so does every word when no stressed forms are given, which is
what inference does without RUAccent (`text_to_phone_tokens(..., language="ru")`, with
or without `stress_words`). Only the marks move: the phonemes, and the vowel reduction
espeak-ng chose for its own stress, stay.

```bash
python -m voxtream.utils.dataset.pipeline.ru_stress DATASET_DIR --place
```

rewrites the stress marks of the stored Russian phonemes from `stress.parquet` (the
first `alignment.parquet` is kept as `alignment.before-stress.parquet`, and
`stress.json` records the run under `placed`). In the
vocabulary the mark is a prefix token of its own: `PhonemeVocab(...,
stress=MULTILINGUAL_STRESS_TOKENS)` has it, a vocabulary of English alone does not,
and a vocabulary file says which marks it was built with.

On a GPU RUAccent needs `onnxruntime-gpu`, which replaces the `onnxruntime` package
the Hebrew phonemizer uses, so the step runs in a small environment on top of the
pipeline one:

```bash
python -m venv --system-site-packages ~/venvs/ruaccent-gpu     # python of the pipeline
~/venvs/ruaccent-gpu/bin/pip install --no-deps \
    onnxruntime-gpu==1.22.0 python-crfsuite ruaccent==1.5.8.3  # CUDA 12 build
```

On a CPU (inference) the `ruaccent` of `requirements.txt` is enough: the same version,
on the `onnxruntime` that is already there.
