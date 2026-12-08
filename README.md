# VoXtream: Streaming Multilingual TTS with Dynamic Speaking-Rate Control

- **VoXtream3**: [Demo](https://huggingface.co/spaces/herimor/voxtream3) · [Paper](https://arxiv.org/pdf/2612.07804) · [Model](https://huggingface.co/herimor/voxtream3)
- **VoXtream2**: [Demo](https://huggingface.co/spaces/herimor/voxtream2.5-q8) · [Paper](https://arxiv.org/abs/2603.13518) · Models: [2](https://huggingface.co/herimor/voxtream2), [2.1](https://huggingface.co/herimor/voxtream2.1), [2.5](https://huggingface.co/herimor/voxtream2.5) · [Blog post](https://herimor.github.io/voxtream2.5) · [Project page](https://herimor.github.io/voxtream2)
- **VoXtream**: [Demo](https://huggingface.co/spaces/herimor/voxtream) · [Paper](https://arxiv.org/abs/2509.15969) · [Model](https://huggingface.co/herimor/voxtream) · [Project page](https://herimor.github.io/voxtream) · [Code](https://github.com/herimor/voxtream/tree/voxtream)

VoXtream is a family of zero-shot, full-stream text-to-speech models. The latest model, VoXtream3, speaks 80 languages in the voice of a short prompt recorded in any language. It starts speaking from the first words of a text that is still being written. Its speaking rate can be changed while it speaks. It runs in real time on a single CPU core.

## Key features

- **80 languages**, low-resource ones included: all but one of the 72 that FLEURS covers reach a CER below 10%. A voice prompt in one language can speak any other, and a text may switch language within an utterance.
- **Full streaming**: text goes in word by word and audio comes out frame by frame. The first audio packet comes after 20 ms, and generation runs more than 10x faster than real time on an RTX 3090 GPU.
- **Dynamic speaking-rate control**: duration distribution guidance follows a target rate in syllables per second, and the target can change mid-utterance.
- **CPU inference**: real-time streaming on a single CPU core with GGUF (q8_0) and llama.cpp.
- **Long-form generation**: up to 5 minutes of speech, with a WER below 2% on the LibriSpeech-Long benchmark.

## Updates

- `2026/12`: Released [VoXtream3](https://huggingface.co/herimor/voxtream3), which speaks 80 languages.
- `2026/11`: Released [VoXtream2.5](https://huggingface.co/herimor/voxtream2.5), with faster generation and better objective metrics.
- `2026/10`: Updated the speaking-rate control. Released [VoXtream2.1](https://huggingface.co/herimor/voxtream2.1), with better objective metrics.
- `2026/03`: Released VoXtream2.
- `2026/01`: VoXtream was accepted for an oral presentation at ICASSP 2026.
- `2025/09`: Released VoXtream, now on the [voxtream](https://github.com/herimor/voxtream/tree/voxtream) branch.

## Installation

### eSpeak NG

The English text is phonemized by the espeak-ng of the system:

```bash
# Debian-like distributions (Ubuntu, Mint, ...)
apt-get install espeak-ng
# RedHat-like distributions (CentOS, Fedora, ...)
yum install espeak-ng
# macOS
brew install espeak-ng
```

### Python package

Python 3.10 or newer:

```bash
pip install voxtream==0.3.0
```

The package carries the generator configs, the example voices and the default texts. A path below such as `configs/generator.json` or `assets/audio/english_male.flac` is read from the working directory if it is there, and from the package otherwise (`voxtream.resources`). To change the code or train, install from a clone (`pip install -e .`); the files of the clone are then the ones read.

The package brings the text front ends of all the languages (see [Language front ends](#language-front-ends)) and `llama-cpp-python` for CPU inference, which pip may compile from source. The model weights, the Mimi codec, the speaker encoder and the models of some front ends (Russian stress, Thai) are downloaded from Hugging Face on first use.

### Models

| Config | Model | Phoneme vocabulary | Depth transformer head |
| :- | :- | :- | :- |
| `configs/generator.json` | [VoXtream3](https://huggingface.co/herimor/voxtream3), 80 languages | factored, with a tone and a mark stream and a language embedding | as VoXtream2.5 |
| `configs/generator_voxtream2.5.json` | [VoXtream2.5](https://huggingface.co/herimor/voxtream2.5) | factored: phoneme root, stress, length, punctuation and end of word | 3 codebooks AR, then all the rest in one Mixture of Gaussians step |
| `configs/generator_voxtream2.1.json` | [VoXtream2.1](https://huggingface.co/herimor/voxtream2.1) | flat, one token per phoneme | 15 codebooks AR |

Every setting of a model is in its generator config (`voxtream/config.py` documents them); pass another config with `-c`/`--config` to any of the commands below. `model_repo` is a Hugging Face repo or a local directory with the same files.

## Usage

* Prompt audio: 3-15 seconds of the target voice, in any language. Up to 20 seconds is used; longer audio is trimmed.
* Text: what the model says. A text longer than `max_phone_tokens` phonemes (generator config) is trimmed.
* Language: the language of the text; English by default.
* Speaking rate (optional): the target rate in syllables per second.

**Notes**:
* Tested on Ubuntu 22.04, CUDA 12.8 and PyTorch 2.8.
* The model needs 3 GB of VRAM; prompt enhancement adds 2 GB.
* Generation is limited by `max_audio_length_ms` of the generator config: 5 minutes for VoXtream >= 2.5, 1 minute for earlier versions.
* The first run takes longer: it downloads the weights and warms up the model graph.
* If you have problems with CUDA Graphs, see this [issue](https://github.com/herimor/voxtream/issues/8).

The Python examples share one generator:

```python
import json
from itertools import repeat
from pathlib import Path

import numpy as np
import soundfile as sf

from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
from voxtream.resources import find_file
from voxtream.utils.generator import set_seed, text_generator

set_seed()
# a file of the working directory, else the copy of the package
with open(find_file("configs/generator.json")) as f:
    config = SpeechGeneratorConfig(**json.load(f))
with open(find_file("configs/speaking_rate.json")) as f:
    spk_rate_config = json.load(f)

speech_generator = SpeechGenerator(config, spk_rate_config)


def save(speech_stream, path):
    audio_frames = [audio_frame for audio_frame, _ in speech_stream]
    sf.write(path, np.concatenate(audio_frames), config.mimi_sr)
```

### Multilingual generation

The language of the text is given by its code (`de`, `fr`, `cmn`, ...): see [Supported languages](#supported-languages), or run `voxtream --list-languages`. The prompt may be in any language: its text is never read, so a voice speaks a language it was not recorded in.

```bash
voxtream \
    --prompt-audio assets/audio/english_male.flac \
    --language de \
    --text "Diese Stimme wurde auf Englisch aufgenommen und spricht jetzt Deutsch." \
    --output "output_de.wav"
```

```python
save(
    speech_generator.generate_stream(
        prompt_audio_path=Path("assets/audio/english_male.flac"),
        text="Esta voz fue grabada en inglés y ahora habla español.",
        language="es",
    ),
    "output_es.wav",
)
```

### Speaking-rate control

`speaking_rate` is an iterator of target rates in syllables per second (2 to 6, `configs/speaking_rate.json`), read once per 80 ms frame, so the target can change while the model speaks.

```bash
voxtream \
    --prompt-audio assets/audio/english_female.flac \
    --text "Staff do not always do enough to prevent violence." \
    --output "slow_2sps.wav" \
    --spk-rate 2.0
```

```python
# a fixed rate of 2 syllables per second
save(
    speech_generator.generate_stream(
        prompt_audio_path=Path("assets/audio/english_female.flac"),
        text="Staff do not always do enough to prevent violence.",
        speaking_rate=repeat(2.0),
    ),
    "slow_2sps.wav",
)


# slow for the first two seconds (25 frames), then fast
def slow_then_fast():
    yield from repeat(2.0, 25)
    yield from repeat(5.0)


save(
    speech_generator.generate_stream(
        prompt_audio_path=Path("assets/audio/english_female.flac"),
        text="Staff do not always do enough to prevent violence in the workplace.",
        speaking_rate=slow_then_fast(),
    ),
    "slow_then_fast.wav",
)
```

### Streaming

`generate_stream` yields the audio frame by frame (output streaming). In full streaming the text arrives as a stream too: give it a generator of text chunks, such as `text_generator`, which yields a text word by word.

```bash
# output streaming
voxtream \
    --prompt-audio assets/audio/english_male.flac \
    --text "In general, some method is then needed to evaluate each approximation." \
    --output "output_stream.wav"

# full streaming
voxtream \
    --prompt-audio assets/audio/english_male.flac \
    --text "In general, some method is then needed to evaluate each approximation." \
    --output "full_stream.wav" \
    --full-stream
```

```python
for audio_frame, _ in speech_generator.generate_stream(
    prompt_audio_path=Path("assets/audio/english_male.flac"),
    text=text_generator("In general, some method is then needed to evaluate each approximation."),
):
    ...  # play or send each frame as it comes
```

### Prompt enhancement

A noisy prompt can be cleaned up before it is encoded (with [Sidon](https://github.com/sarulab-speech/Sidon); a GPU is recommended):

```bash
voxtream \
    --prompt-audio assets/test/english_male.flac \
    --text "In general, however, some method is then needed to evaluate each approximation." \
    --output "output_enhanced.wav" \
    --prompt-enhancement
```

In Python, pass `enhance_prompt=True` to `generate_stream`.

### Code-switching

A text that switches language is given as its pieces, each with its language: a list of `(language, text)` pairs. `LanguageDetector`, the detector behind the "Auto" language of the demo, finds them:

```python
from voxtream.utils.text.language_detection import LanguageDetector

detection = LanguageDetector(speech_generator.languages).detect(
    "Вчера мы собирались пойти на матч Golden State Warriors, а сегодня гуляли по Мадриду.",
    prior="ru",  # the language of the voice breaks a tie
)
# detection.spans: [("ru", "Вчера мы собирались пойти на матч "),
#                   ("en", "Golden State Warriors,"), ("ru", " а сегодня гуляли по Мадриду.")]
save(
    speech_generator.generate_stream(
        prompt_audio_path=Path("assets/audio/english_female.flac"),
        text=detection.spans,
        language=detection.language,
    ),
    "code_switching.wav",
)
```

Each piece is read by the front end of its language, and its phonemes take the embedding of that language. In a text stream, a chunk may be a `(language, text)` pair. The model was trained on utterances of one language each, so how well it switches depends on the pair of languages and on the voice.

### Gradio demo

There is a web demo for each generation of the models. For VoXtream3 (`configs/generator.json`):
```bash
voxtream-app
```

The page offers a male and a female voice for each language of the model, from the dataset [herimor/voxtream3-prompts](https://huggingface.co/datasets/herimor/voxtream3-prompts). It is downloaded automatically when the app first starts and is then read from the Hugging Face cache; `--prompts` takes another dataset id or a local copy of it. Choosing the language of a voice sets the language of the text and fills in a sentence in it (`assets/default_texts.json`). The text may then be in any other language, in the same voice. "Own prompt" takes an uploaded or recorded voice instead. The "Auto" language detects the language of each word, so a text may switch language.

For VoXtream2, VoXtream2.1 and VoXtream2.5, the English models (`configs/generator_voxtream2.5.json` by default; `-c configs/generator_voxtream2.1.json` for VoXtream2.1):
```bash
voxtream2-app
```

Its page takes a prompt audio (upload or microphone) and has examples with the voices of `assets/audio` (`assets/examples.json`). The examples are FLAC files, which gradio reads with `ffmpeg` (`apt-get install ffmpeg`, `brew install ffmpeg`). Each demo stops with a pointer to the other one when given a model of the other kind.

Without a GPU, the demos run only VoXtream2.5 and VoXtream3, whose transformer stacks run through llama.cpp (GGUF q8_0). VoXtream2 and VoXtream2.1 are too slow on a CPU, so their demo stops. Prompt enhancement is offered on a GPU only, in both demos.

To make the voices start speaking at once, encode them ahead of time (the default prompts for `voxtream-app`, the voices of the examples for `voxtream2-app`):
```bash
voxtream-app --build-prompt-cache
voxtream2-app --build-prompt-cache
```

### Websocket

To start a websocket server run:
```bash
voxtream-server [--config configs/generator.json] [--port 7860]
```

To send a request to the server run:
```bash
python voxtream/client.py [--prompt-audio assets/audio/english_male.flac] [--text "..."]
```

It sends a path to the audio prompt and the text word by word to the server and plays the audio as it arrives (`pip install sounddevice`), or saves it with `--output file.wav`. `--language` sets the language of the text.

### Evaluation

To reproduce evaluation metrics from the paper check [evaluation](voxtream/utils/test/README.md) section.

Zero-shot TTS performance on SEED test-en set:

| Model   | WER (%) | SPK-SIM | UTMOS |
| :-:     | :-:     | :-:     | :-:   |
| [VoXtream](https://huggingface.co/herimor/voxtream)       | 3.24 | 0.524 | 3.92 |
| [VoXtream2](https://huggingface.co/herimor/voxtream2)     | 1.45 | 0.679 | 3.56 |
| [VoXtream2.1](https://huggingface.co/herimor/voxtream2.1) | 1.32 | 0.682 | 3.78 |
| [VoXtream2.5](https://huggingface.co/herimor/voxtream2.5) | 1.34 | 0.714 | 3.89 |
| [VoXtream3](https://huggingface.co/herimor/voxtream3)     | 1.14 | 0.718 | 3.96 |

## Training

- Build the Docker container. If you have another version of Docker compose installed use `docker compose -f ...` instead.
```bash
docker-compose -f .devcontainer/docker-compose.yaml build voxtream
```

- Run training using the `train.py` script. You should specify GPU IDs that will be seen inside the container, ex. `GPU_IDS=0,1`. Specify the batch size according to your GPU. The default batch size is 64 (tested on H200), batch size 12 fits into RTX3090. Results will be stored at the `./experiments` directory.

There are two recipes:

- `configs/train.yaml`, VoXtream2.5: word-aligned crops of the Emilia and HiFiTTS-2 stores, the factored phoneme vocabulary and the hybrid AR + MoG depth transformer head, all trained from scratch. The codebooks of the MoG step reach the temporal transformer as a linear projection of their latent, the sum of their codebook vectors, instead of their embeddings (`model.mog_input_codebooks`), so the generator does not quantize the latent the MoG head predicts: it projects it and hands the Mimi decoder the latent of the acoustic codebooks. The stores are built locally (see [dataset](voxtream/utils/dataset/README.md)) and passed with `dataset_base_dir`.
```bash
GPU_IDS=0,1 docker-compose -f .devcontainer/docker-compose.yaml run voxtream python voxtream/train.py dataset_base_dir=/path/to/stores batch_size=12
```

- `configs/train_voxtream2.1.yaml`, VoXtream2.1: random crops of the flat-vocabulary arrays of [herimor/voxtream2-train](https://huggingface.co/datasets/herimor/voxtream2-train), downloaded automatically to the HF cache directory (80Gb, loaded to RAM during training, make sure you can allocate ~80Gb of RAM per GPU), and the AR depth transformer initialized from the pre-trained one of CSM. Its audio embeddings and AR head stay frozen (`freeze`), its layers are trained.
```bash
GPU_IDS=0,1 docker-compose -f .devcontainer/docker-compose.yaml run voxtream python voxtream/train.py --config-name train_voxtream2.1 batch_size=12
```

The dataset is picked by `dataset.name` from `DATASET_POOL` (`voxtream/dataset`), as the transformers are picked from `MODEL_POOL`: `aligned` for the stores, `flat` for the arrays.

### Inference with a trained model

`voxtream.utils.export_model` writes a checkpoint as a model directory laid out like the Hugging Face repo of a release (`model.safetensors`, `config.json`, `phoneme_vocab.json`); a generator config with `model_repo` set to that directory runs it.
```bash
python -m voxtream.utils.export_model \
    --checkpoint /path/to/checkpoint.ckpt \
    --model-config /path/to/run/config.json \
    --phoneme-vocab $(hf download herimor/voxtream2.5 phoneme_vocab.json) \
    --out-dir /path/to/model
```

### Custom dataset

To prepare a custom training dataset check [dataset](voxtream/utils/dataset/README.md) section. Its part "Fine-tuning VoXtream3 on one language" takes the release to a dataset of one language: filtering, the training store and the training settings.

## Benchmark

To evaluate model's real time factor (RTF) and First packet latency (FPL) run `voxtream-benchmark`.

| Model     | Device  | FPL, ms | RTF   |
| :-:       | :-:     | :-:     | :-:   |
| VoXtream  | RTX3090 | 78      | 0.306 |
| VoXtream2 | RTX3090 | 74      | 0.256 |
| VoXtream3 | RTX3090 | 20      | 0.091 |

## Supported languages

VoXtream3 speaks these 80 languages; `--language` (`language=` in Python) takes the code. `voxtream --list-languages` prints the languages of the model of the config (`-c`), and `speech_generator.languages` gives them in Python. VoXtream2, 2.1 and 2.5 speak English only.

| Language | Code | Language | Code | Language | Code | Language | Code |
| :- | :- | :- | :- | :- | :- | :- | :- |
| Afrikaans | `af` | Estonian | `et` | Kyrgyz | `ky` | Russian | `ru` |
| Albanian | `sq` | Finnish | `fi` | Latvian | `lv` | Serbian | `sr` |
| Amharic | `am` | French | `fr` | Lithuanian | `lt` | Sindhi | `sd` |
| Arabic | `ar` | Georgian | `ka` | Macedonian | `mk` | Slovak | `sk` |
| Armenian | `hy` | German | `de` | Malay | `ms` | Slovenian | `sl` |
| Assamese | `as` | Greek | `el` | Malayalam | `ml` | Spanish | `es` |
| Azerbaijani | `az` | Guarani | `gn` | Maltese | `mt` | Swahili | `sw` |
| Bashkir | `ba` | Gujarati | `gu` | Mandarin | `cmn` | Swedish | `sv` |
| Basque | `eu` | Hebrew | `he` | Maori | `mi` | Tamil | `ta` |
| Belarusian | `be` | Hindi | `hi` | Marathi | `mr` | Tatar | `tt` |
| Bengali | `bn` | Hungarian | `hu` | Mongolian | `mn` | Telugu | `te` |
| Bosnian | `bs` | Icelandic | `is` | Nepali | `ne` | Thai | `th` |
| Bulgarian | `bg` | Indonesian | `id` | Norwegian Bokmal | `nb` | Tigrinya | `ti` |
| Cantonese | `yue` | Irish | `ga` | Odia | `or` | Turkish | `tr` |
| Catalan | `ca` | Italian | `it` | Oromo | `om` | Ukrainian | `uk` |
| Croatian | `hr` | Japanese | `ja` | Persian | `fa` | Urdu | `ur` |
| Czech | `cs` | Kannada | `kn` | Polish | `pl` | Uyghur | `ug` |
| Danish | `da` | Kazakh | `kk` | Portuguese | `pt` | Uzbek | `uz` |
| Dutch | `nl` | Korean | `ko` | Punjabi | `pa` | Vietnamese | `vi` |
| English | `en` | Kurdish (Kurmanji) | `ku` | Romanian | `ro` | Welsh | `cy` |

## Language front ends

English is read as the English models read it. Every other language is read by the front end its training data was phonemized with (`voxtream/utils/text/g2p.py`). A front end is loaded when its language is first asked for.

| Languages | Front end | Packages |
| :- | :- | :- |
| English (`en`) | espeak-ng of the system, after the English text normalizer | `espeak-ng` (system) |
| Mandarin (`cmn`) | pypinyin readings, jieba words, tone sandhi | `pypinyin`, `jieba` |
| Cantonese (`yue`) | ToJyutping readings, words from the PyCantonese word list | `ToJyutping`, `pycantonese` |
| Japanese (`ja`) | Open JTalk words and readings | `pyopenjtalk-plus` |
| Thai (`th`) | PyThaiNLP words, read by the thaig2p v2 model | `pythainlp` |
| Hebrew (`he`) | the renikud model | `renikud-onnx` |
| Arabic (`ar`) | CATT diacritization, then espeak-ng | `catt-tashkeel-cpu` |
| Maltese (`mt`), Mongolian (`mn`) | Epitran letter-to-sound tables | `epitran` |
| Russian (`ru`) | espeak-ng 1.52, with word stress from RUAccent and numbers written out in words | `espeakng-loader`, `ruaccent` |
| the other 70 languages | espeak-ng 1.52 | `espeakng-loader` |

`catt-tashkeel-cpu` is the code of `catt-tashkeel` 1.0.2 with `onnxruntime` in place of `onnxruntime-gpu`, which has no macOS build. Without `ruaccent`, Russian words take espeak-ng's guess at the stress.

## License

The code in this repository is provided under the MIT License.

The Depth Transformer component from SesameAI-CSM is included under the Apache 2.0 License (see LICENSE-APACHE and NOTICE). This only relates to VoXtream < 2.5. Later releases do not use the weights of the SesameAI-CSM model.

The model weights are released under the CC BY-NC 4.0 License due to constraints from their training data (e.g., Emilia). [ATTRIBUTION.md](ATTRIBUTION.md) lists the training datasets and their licenses.

## Acknowledgements

- [Mimi](https://huggingface.co/kyutai/mimi): Streaming audio codec from [Kyutai](https://kyutai.org)
- [eSpeak NG](https://github.com/espeak-ng/espeak-ng): IPA Phonemizer from eSpeak
- [ReDimNet2](https://github.com/PalabraAI/redimnet2): Speaker recognition model from [PalabraAI](https://palabra.ai)
- [CSM](https://github.com/SesameAILabs/csm): Conversation speech model from [Sesame](https://sesame.com)
- [Sidon](https://github.com/sarulab-speech/Sidon): Speech enhancemnet model from [SaruLab](https://sp.ipc.i.u-tokyo.ac.jp/index-en)

## Citation
```
@article{torgashov2026voxtream3,
  author    = {Torgashov, Nikita and Henter, Gustav Eje and Skantze, Gabriel},
  title     = {Vo{X}tream3: {E}fficient {S}treaming {M}ultilingual {TTS}},
  journal   = {arXiv:2612.07804},
  year      = {2026}
}

@article{torgashov2026voxtream2,
  author    = {Torgashov, Nikita and Henter, Gustav Eje and Skantze, Gabriel},
  title     = {Vo{X}tream2: Full-stream TTS with dynamic speaking rate control},
  journal   = {arXiv:2603.13518},
  year      = {2026}
}

@inproceedings{torgashov2026voxtream,
  title={Vo{X}tream: Full-Stream Text-to-Speech with Extremely Low Latency},
  author={Torgashov, Nikita and Henter, Gustav Eje and Skantze, Gabriel},
  booktitle={Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year={2026},
  url={https://arxiv.org/abs/2509.15969}
}
```

## Disclaimer
Any organization or individual is prohibited from using any technology mentioned in this paper to generate someone's speech without his/her consent, including but not limited to government leaders, political figures, and celebrities. If you do not comply with this item, you could be in violation of copyright laws.
