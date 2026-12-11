# Emilia speaking-rate test

## Instructions

Download WavLM ECAPA-TDNN checkpoint follow [instructions](https://github.com/SWivid/F5-TTS/tree/main/src/f5_tts/eval#objective-evaluation-on-generated-results) from F5-TTS repository. Place the checkpoint in `./wavlm-large/` directory in the repository root.

### Emilia speaking rate

Use the following command to run the test. The Emilia speaking-rate dataset, Whisper-ASR and UTMOS models will be downloaded automatically and stored in the `~/.cache` directory. Specify output directory to store generated audio files and target speaking rate from [1-7] range:

```bash
python run.py -o /path/to/output/directory --speaking-rate 4.0 --prompt-enhancement
```

### SEED TTS EN

Download dataset following [instructions](https://github.com/BytedanceSpeech/seed-tts-eval?tab=readme-ov-file#dataset) from the official repository. Specify dataset directory, dataset name, and output directory to store generated audio files:

```bash
python run.py -d seedtts-en -dd /path/to/seedtts_testset/en -o /path/to/output/directory --prompt-enhancement
```

`-c` picks the model (`configs/generator.json` for VoXtream3, `configs/generator_voxtream2.5.json` for VoXtream2.5, `configs/generator_voxtream2.1.json` for VoXtream2.1). On a machine without a GPU, the generation runs through llama.cpp (int8 GGUF files of the model repo) as `gguf` and `cpu_threads` of the config set it.

### SEED TTS ZH

For a multilingual model. The dataset is the `zh` directory of the same download. Its protocol scores the character error rate with Paraformer-zh, which needs three more packages:

```bash
pip install funasr zhconv zhon
python run.py -d seedtts-zh -dd /path/to/seedtts_testset/zh -o /path/to/output/directory -c /path/to/generator/config.json
```

The texts are read as Mandarin (`-l cmn`, the default of this dataset) and the score is written to `wer_paraformer.txt` as `CER`. Paraformer-large is downloaded from Hugging Face (`funasr/paraformer-zh`). `-asr openai/whisper-large-v3` scores with Whisper instead (still `zhconv` and `zhon`); its numbers are not those of the protocol.

### SEED TTS HARD

The hard cases of Seed-TTS (tongue twisters and repeated words): `hardcase.lst` of the same `zh` directory, with the prompts of test-zh. Scored as SEED TTS ZH, with Paraformer-zh CER:

```bash
python run.py -d seedtts-hard -dd /path/to/seedtts_testset/zh -o /path/to/output/directory -c /path/to/generator/config.json
```

### MiniMax multilingual

For a multilingual model: the [MiniMax Multilingual TTS Test Set](https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set), 24 languages with 100 texts and two Common Voice voices in each. It is downloaded automatically, or read from `-dd`. It needs the packages of SEED TTS ZH (Mandarin is recognised with Paraformer-zh, every other language with Whisper-large-v3, as in the [paper](https://arxiv.org/abs/2505.07916)):

```bash
python run.py -d minimax -o /path/to/output/directory -c /path/to/generator/config.json
```

`-l de,ru,cmn` tests a part of the set; a language the model does not speak is left out. The output directory gets a directory a language with its audio and scores, and `summary.csv` with a language a row. The error rate is that of characters for Mandarin, Cantonese, Japanese, Korean, Thai, Hindi, Arabic, Vietnamese and Greek and that of words elsewhere, after lowercasing and removing punctuation. The paper does not describe its scoring; the list of character languages is that of OmniVoice's public script for this set and of the FireRedTTS3 paper, whose tables the numbers are compared with (OmniVoice counts the spaces as characters as well, which this does not). Hindi is the plainest case: Whisper spells it by ear (a long vowel for a short one, a compound in two words), which a count of words takes for wrong words.

Scoring with Whisper, for every language but English and Mandarin, in this set and in CV3-Eval:

- Whisper hears 0.3 s of silence before the audio. A generated utterance opens on its first sound, and Whisper answers some such openings with a sentence that is not there (a "subscribe to the channel" line). This holds for English too.
- Eleven of the hundred Russian texts of the set are written with Latin letters in place of the Cyrillic letters they look like, at the start of a sentence (lines 35, 36, 38, 39, 41, 43-46, 48 and 50 of `text/russian.txt`: "Hаша", "Oн", "Kогда", "Bдалеке", and "B", "C" for the prepositions). A front end reads them as Latin letters, by name, and a transcript of the right word does not match them. They are corrected in the texts, not in the code: replace those Latin letters (H, O, K, B, C) with the Cyrillic ones in `text/russian.txt` of the directory given with `-dd` before the test. A copy downloaded by the harness has the faulty texts. Line 17 ("Когда depь следующий автобус?") has a word that cannot be restored and is left as it is.
- Numbers are compared as they are written: "13" against "тринадцать" is an error, as it is in the scripts of Seed-TTS and CV3-Eval and in OmniVoice's script for this set, none of which writes numbers out.

### FLEURS-Multilingual-102

For a multilingual model: the multilingual benchmark of [OmniVoice](https://arxiv.org/abs/2604.00688), 102 languages of the FLEURS dev and test splits with 100 texts in each, every text with one of five FLEURS prompts of its language (4-10 s, 16 kHz). The set is the one OmniVoice publishes (`fleurs_multilingual_102` of the Hugging Face dataset `k2-fsa/TTS_eval_datasets`); it is downloaded and unpacked into the Hugging Face cache on first use, or into `-dd`:

```bash
python run.py -d fleurs -o /path/to/output/directory -c /path/to/generator/config.json
```

`-l de,ar,cmn` tests a part of it (by the codes of the data plan or of the set: `arb`, `zh`, `npi` and `ory` are `ar`, `cmn`, `ne` and `or`). VoXtream3 speaks 72 of the 102 languages; 29 of the others are read by the closest language it speaks, as for Higgs-Multilingual-Eval below (`stand_ins.py`): Javanese and Filipino as Indonesian, Khmer and Burmese romanised and read as Malay, and so on. Lao is left out: its closest language, Thai, is recognised in Thai letters, which a CER against the Lao script does not score. The audio goes to a directory a language, named by the code of the set, and the harness scores the UTMOS and the SIM-o (WavLM-ECAPA, as the paper) into `summary.csv`.

The error rate of the protocol is the character error rate of every language with Omnilingual ASR (`omniASR_LLM_Unlimited_7B_v2`, told the language) after the text normalisation of Omnilingual ASR, averaged over the languages. Omnilingual ASR pins packages the TTS model cannot use, so it is scored in an environment of its own:

```bash
conda create -n omniasr python=3.12 && conda activate omniasr
conda install -c conda-forge libsndfile==1.0.31
# 0.2.0 has the v2 models; its `Requires-Python <=3.12` shuts out 3.12.x, hence the flag.
# torchaudio of the torch it installs; pyarrow 20, which still takes the numpy 1 of fairseq2
pip install --ignore-requires-python "omnilingual-asr==0.2.0" jiwer huggingface_hub "unidecode==1.4.0" \
    "torchaudio==2.8.0" "pyarrow==20.0.0"
python -m voxtream.utils.test.fleurs_cer -r /path/to/output/directory --device cuda:0
```

It writes `cer_omniasr.csv` and `cer_omniasr.txt` into the directory of every language, `summary_cer.csv` (with the stand-in of a language in `stand_in`) and `cer_omniasr.txt` (the macro-average CER over all languages and over those the model speaks itself, and the languages at a CER of 5%, 10% and 20% or below) into the output directory, and a `cer` column into `summary.csv`. Urdu and Greek are recognised in their own script (`urd_Arab`, `ell_Grek`). The scorer of OmniVoice tells the recogniser romanised Urdu (`urd_Latn`) and Cypriot Greek (`ell_Grek_cypr1249`), hence the 80% ground-truth CER of Urdu in the paper; `--protocol-languages` does as it does, for numbers comparable with the paper in those two languages. A batch the recogniser fails on (it takes 40 s of audio at most) is recognised a file at a time and a file that still fails counts as recognised empty, where the scorer of OmniVoice leaves out the batch.

### Higgs-Multilingual-Eval

For a multilingual model: the zero-shot voice-cloning benchmark of [Boson AI](https://github.com/boson-ai/Higgs-Multilingual-Eval), 110 languages with 100 samples in each, every sample a reference recording of the language (16 kHz, 4-30 s) and a target text without digits. The set is the Hugging Face dataset `bosonai/Higgs-Multilingual-Eval` (pinned to the revision of `higgs.py`); on first use it is downloaded and written out in the layout of the benchmark (`<lang>.jsonl` and `<lang>/waveform/`) into `-dd`, or into `~/.cache/higgs-multilingual-eval`. `-dd` can also be the `data/` directory that `prepare_inputs.py` of the benchmark writes.

```bash
python run.py -d higgs -dd /path/to/higgs-multilingual-eval -o /path/to/output/directory -c /path/to/generator/config.json
```

`-l de,zh,cmn` tests a part of it (by the codes of the benchmark or of the data plan: `zh` and `no` are `cmn` and `nb`). VoXtream3 speaks 75 of the 110 languages. The leaderboard runs every model on all 110 and scores what it says, so a language VoXtream3 does not speak is read by the closest one it does (`STAND_INS` of `stand_ins.py`: Galician as Portuguese, Luxembourgish as German, Somali and Hausa as Oromo, the Bantu languages as Swahili, Esperanto as Croatian, Sorani and Pashto as Persian, Tajik and Meadow Mari as Tatar, and so on), with the letters the stand-in has no reading for written as its own (`STAND_IN_LETTERS`: Sorani ە as the Persian fatha, Tajik ҷ as Tatar җ, the tones of Igbo and Yoruba dropped). Only the text the model reads is rewritten; the scorer compares with the text of the set. Khmer and Burmese, whose scripts no language of the model reads, are written in Latin letters by [uroman](https://github.com/isi-nlp/uroman) and read as Malay. The audio is written as `<output directory>/<lang>/<id>.wav`, the layout the scorer of the benchmark reads (always WAV, whatever `-e` says), and the harness scores UTMOS and WavLM-ECAPA SIM into `summary.csv`. `--shard i/n` splits the generation over processes, as for the other sets.

WER/CER and SIM are scored by the `score.py` of the benchmark itself, unchanged (Omnilingual ASR `omniASR_LLM_7B_v2` told the language, its normalisation extended by the benchmark, CER for `am ja km ko my th yue zh` and WER elsewhere, each sample capped at 100%; SIM with the WavLM-Large UniSpeech finetune, which is `wavlm-large/wavlm_large_finetune.pth` of this repository). It wants Python 3.10 or 3.11 and pins `jiwer` and `unidecode`, so it runs in an environment of its own, with a clone of the benchmark at the commit `higgs_score.py` names:

```bash
git clone https://github.com/boson-ai/Higgs-Multilingual-Eval /path/to/Higgs-Multilingual-Eval
git -C /path/to/Higgs-Multilingual-Eval checkout b1cefaf353fa
conda create -n higgs-eval -c conda-forge python=3.11 libsndfile==1.0.31 && conda activate higgs-eval
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r /path/to/Higgs-Multilingual-Eval/requirements.txt pyyaml
# `datasets` brings a pyarrow that wants numpy 2; fairseq2 pins numpy 1
pip install "pyarrow==20.0.0"
python -m voxtream.utils.test.higgs_score -r /path/to/output/directory -dd /path/to/higgs-multilingual-eval \
    --higgs-repo /path/to/Higgs-Multilingual-Eval --device cuda:0
```

The recogniser (about 31 GB) is downloaded into the fairseq2 cache on first use and takes about 17 GB of GPU memory in bf16. It takes 2 clips at a time (`--batch-size`). The results go to `higgs_results/` of the output directory: what the scorer of the benchmark writes (`per_sample.jsonl`, `per_language.csv`, `summary.json` with the means over the languages scored, by tier) and two more files. The leaderboard counts a request a model refuses or fails as 100% error: `summary_110.json` has the means over the 110 languages with a language not scored at 100% WER/CER, the number to compare with the leaderboard of its README, and over the 75 languages the model speaks itself (`native`). `leaderboard.csv` has every model of the leaderboard of the clone next to this one, averaged over all 110 (and by tier), over the 75, and over the languages scored here. Score all the languages in one call: the scorer of the benchmark writes `per_language.csv` anew with the languages it is given. A language recognised before is read from `higgs_results/transcripts/` (`--overwrite` recognises it again; do so after generating its audio again).

### CV3-Eval

For a multilingual model: the objective part of [CV3-Eval](https://github.com/QwenAudio/CV3-Eval), the benchmark of CosyVoice 3. `zero_shot` has 500 texts in each of zh, en, ja, ko, de, es, fr, it and ru with a prompt of the same language, and the hard cases `hard_zh` and `hard_en`; `cross_lingual_zeroshot` has `to_zh`, `to_en`, `to_ja`, `to_ko`, `to_hard_zh` and `to_hard_en` with a prompt of another language. Clone the repository and pass it as the dataset directory (the packages of SEED TTS ZH are needed):

```bash
git clone --depth 1 https://github.com/QwenAudio/CV3-Eval /path/to/cv3-eval
python run.py -d cv3-eval -dd /path/to/cv3-eval -o /path/to/output/directory -c /path/to/generator/config.json
```

`-s zero_shot` or `-s zero_shot/hard_zh,cross_lingual_zeroshot/to_en` tests a part of it, `-l ja,ko` the subsets of those languages. The scores are laid out as for MiniMax, a subset a directory and a row of `summary.csv`. The recognisers are those of the benchmark (Paraformer-zh for Mandarin, Whisper-large-v3 for the rest; characters for zh, ja and ko; the languages other than English and Mandarin are scored as in MiniMax), and so are the speaker similarity and the quality score (`cv3_scores.py`): `spk_sim` is the ERes2Net similarity of the benchmark's scorer and `dnsmos` its DNSMOS (the mean P.808 MOS), computed with the models of the clone, ERes2Net and P.835 on the GPU and P.808 on the CPU (the same scores as the benchmark's scripts, which take hours on a busy machine). `utmos` is the UTMOS of this harness; `-spk wavlm-ecapa` gives the WavLM-ECAPA similarity instead. `summary_directions.csv` has the error rate, SPK-SIM and DNSMOS of every direction of the cross-lingual subsets (`to_zh` holds en, ja and ko prompts, 200 texts each). The emotion and subjective subsets are not covered.

Results generated before are scored with

```bash
python -m voxtream.utils.test.cv3_scores -r /path/to/output/directory -dd /path/to/cv3-eval --gpu 0
```

where the output directory holds `<task>/<subset>/<uttid>.flac` (`-s` picks subsets).

### LibriSpeech-Long

The long-form protocol of [Lim et al.](https://arxiv.org/abs/2610.19553) on the dev-clean split of [LibriSpeech-Long](https://github.com/google-deepmind/librispeech-long): the recordings of at least 30 s, the opening sentence(s) of each as the prompt and the rest of its transcript as the text. Download the split and build the protocol once (`meta_longform_dev-clean.csv` and `prompts/` in the dataset directory; the sentence ends of the prompts are found by forced alignment, on the GPU when there is one). It needs `speechbrain` (in `requirements.txt`):

```bash
python -m voxtream.utils.test.librispeech_long -r /path/to/librispeech-long
python run.py -d librispeech-long -dd /path/to/librispeech-long -o /path/to/output/directory -c /path/to/generator/config.json
```

The generated audio is scored by `long_form.py`: WER, SPK-SIM and UTMOS of every 30 s and 10 s segment of the generated audio, pooled over the files, into `long_form.txt` (the 30 s table has the layout of Table 1 of the paper) and the CSVs next to it. The words are timestamped by CTC forced alignment of the Whisper transcript. SPK-SIM is the cosine of the SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`, the model of the paper) embedding of a 15 s window to that of the prompt, a segment holding the mean of the windows in it: with 15 s windows the ground truth comes within 0.006 of the paper's SPK-SIM in every 30 s segment. `-spk wavlm-ecapa` scores WavLM-ECAPA instead. A file already scored is not scored again, so the scorer can run on a directory still being generated:

```bash
python -m voxtream.utils.test.long_form -m /path/to/librispeech-long/meta_longform_dev-clean.csv \
    -d /path/to/output/directory -r /path/to/librispeech-long -spk speechbrain-ecapa -sw 15
```

* Note: Make sure the `$PYTHONPATH` variable contains a repository root directory.
