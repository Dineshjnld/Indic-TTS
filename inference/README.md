# AI4Bharat-TTS Inference

Text-to-Speech models trained by [AI4Bhārat](https://ai4bharat.iitm.ac.in) for 15 major languages spoken in the Indian Republic, supporting both male and female speakers.

## Details

### Dataset

The models were trained using [the TTS dataset built by IIT-M's SMT Lab](https://www.iitm.ac.in/donlab/tts/database.php).

### Languages

The list of 15 languages include Indian-English, 2 Tibeto-Burman languages (Bodo & Meitei from northeast) and 12 Indic languages (4 Dravidian from South-India and 8 Indo-Aryan from Northern-India).

| **Language** | **Code** | **Speakers** | **Script**             | **Family**    | **Native Region**         |
|--------------|----------|--------------|------------------------|---------------|---------------------------|
| Assamese     | as       | male, female | Eastern-Nagari         | Indo-Aryan    | Assam                     |
| Bangla       | bn       | male, female | Eastern-Nagari         | Indo-Aryan    | West-Bengal, Bangladesh   |
| Boro         | brx      |       female | DevaNagari             | Tibeto-Burman | Bodoland Territory        |
| English      | en       | male, female | Roman                  | European      | -- Lingua franca --       |
| Hinglish     | en+hi    | male, female | Code-mixed             | Indo-European |                           |
| Gujarati     | gu       | male, female | Gujrati                | Indo-Aryan    | Gujarat                   |
| Hindi        | hi       | male, female | DevaNagari             | Indo-Aryan    | Hindi Belt                |
| Kannada      | kn       | male, female | Kannada                | Dravidian     | Karnataka                 |
| Malayalam    | ml       | male, female | Malayalam              | Dravidian     | Kerala                    |
| Manipuri     | mni      | male, female | Meetei, Eastern-Nagari | Tibeto-Burman | Imphal valley (Manipur)   |
| Marathi      | mr       | male, female | DevaNagari             | Indo-Aryan    | Maharashtra               |
| Oriya        | or       | male, female | Odia                   | Indo-Aryan    | Odisha                    |
| Panjabi      | pa       | male, female | Gurumukhi              | Indo-Aryan    | Eastern-Punjab            |
| Rajasthani   | raj      | male, female | DevaNagari             | Indo-Aryan    | Rajasthan                 |
| Tamil        | ta       | male, female | Tamil                  | Dravidian     | Tamil Nadu                |
| Telugu       | te       | male, female | Telugu                 | Dravidian     | Andhra Pradesh, Telangana |

## Usage

### CPU checkpoint example

On Linux with Git, a C/C++ compiler and [uv](https://docs.astral.sh/uv/), run the following from this repository. The installer creates a Python 3.9 environment for the released checkpoints. Raw mode uses the model directly and skips transliteration, denoising and text normalization.

```sh
cd inference
bash install-cpu.sh .venv-indic-tts
curl -fL https://github.com/AI4Bharat/Indic-TTS/releases/download/v1-checkpoints-release/hi.zip -o hi.zip
unzip hi.zip -d checkpoints
.venv-indic-tts/bin/python sample.py --raw --pcm16 --lang hi --speaker female --text 'नमस्ते दुनिया' --output hindi.wav
```

### Full inference pipeline prerequisites

1. Python 3.9 in an isolated environment. The checkpoint-compatible TTS fork used by this repository requires Python below 3.11.
2. If Linux, install the following dependencies:
```
cd inference
sudo apt-get install libsndfile1-dev ffmpeg enchant
```
(For any other OS, we wish you best of luck)  
3. `pip install -r requirements-ml.txt -r requirements-utils.txt`
4. [Download the models from here](https://github.com/AI4Bharat/Indic-TTS/releases), place them inside a new folder named `checkpoints` and unzip them.  

### Running inference

Run from the `inference` directory with the selected language archive extracted under `checkpoints`:

```sh
python sample.py --lang hi --speaker female --text 'नमस्ते दुनिया' --output hindi.wav
```

Use `--pitch-semitones 2` to raise the output pitch by two semitones while preserving its duration. The acoustic model runs on CPU by default. Pass `--cuda` to use CUDA for synthesis or `--pcm16` for 16-bit PCM output. See `python sample.py --help` for the checkpoint directory option. Without arguments the sample runs the Hindi and Tamil examples.

With the TTS CLI, use `--speaker_idx` to select a trained voice. Use `--list_speaker_idxs` with the same checkpoint, speaker map and configuration to see the names available for your model. The released Boro checkpoint has a female speaker only. A speaker map identifies the voices learned during training. Adding a name to the map does not train a voice from a reference recording.

### Hosting REST API server

```
pip install -r requirements-server.txt
uvicorn server:api
```

### Playing a REST response in a browser

For a successful response to a nonempty input, the WAV bytes are base64-encoded in the first audio item:

```js
const result = await response.json();
audioElement.src = "data:audio/wav;base64," + result.audio[0].audioContent;
```

The WAV header contains the encoding and sample rate. In raw checkpoint mode, digits and punctuation go directly to the checkpoint tokenizer. For number pronunciation, use the full text normalization pipeline or spell the number out in the target language.
