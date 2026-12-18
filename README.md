# AudioConverter

Turn an ebook or text document into **one audiobook file** (`.m4b` with chapter markers),
narrated by [XTTS-v2](https://huggingface.co/coqui/XTTS-v2) in any voice you give it a
short sample of. Runs locally on your own computer, with a web UI or from the command line.

Based on [DrewThomasson/ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook),
with these changes:

- **One output file per book** by default (the original left many short chapter files behind),
  or optional sequential parts of a length you choose, always cut between sentences.
- Memory-efficient merging with ffmpeg, so very long books work.
- Input formats are checked up front, with clear warnings for `.txt` and `.pdf`.
- Better chaptering for plain `.txt` files, and clear errors instead of silent failures.

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [First run](#3-first-run)
4. [Usage: web UI](#4-usage-web-ui)
5. [Usage: command line](#5-usage-command-line)
6. [Accepted formats and warnings](#6-accepted-formats-and-warnings)
7. [Output](#7-output)
8. [How it works](#8-how-it-works)
9. [Project layout](#9-project-layout)
10. [Troubleshooting](#10-troubleshooting)
11. [Docker](#11-docker)
12. [Credits and licences](#12-credits-and-licences)

---

## 1. Requirements

| What | Why | Notes |
|---|---|---|
| **Python 3.10 – 3.12** | runs the app | Tested with 3.11 |
| **ffmpeg** (includes `ffprobe`) | merges and encodes the audio | must be on your `PATH` |
| **Calibre** (`ebook-convert`, `ebook-meta`) | reads every format except `.txt` | not needed if you only convert `.txt` |
| ~6 GB free disk | Python packages + the ~1.8 GB voice model | plus ~170 MB of temporary audio per hour of book |
| NVIDIA GPU (optional) | much faster narration | CPU works, including Apple Silicon, but is slow |

Install the system tools:

```bash
# macOS (Homebrew)
brew install python@3.11 ffmpeg
brew install --cask calibre

# Ubuntu / Debian
sudo apt update && sudo apt install -y python3.11 python3.11-venv ffmpeg calibre

# Windows (PowerShell, winget)
winget install Python.Python.3.11
winget install Gyan.FFmpeg
winget install calibre.calibre
```

Check that they are found (open a new terminal first):

```bash
ffmpeg -version
ebook-convert --version
```

## 2. Installation

```bash
git clone https://github.com/SabastianGu/AudioConverter.git
cd AudioConverter

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

**NVIDIA GPU (Windows/Linux):** install the CUDA build of PyTorch *before* the requirements,
otherwise you get the CPU-only build:

```bash
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

When the app starts it prints `Device selected is: cuda` (GPU) or `cpu`.

## 3. First run

```bash
python app.py
```

On the first conversion the app downloads the XTTS-v2 model (~1.8 GB) and NLTK's sentence
data. Both are cached, so this happens once.

- **Model cache location:** `~/.local/share/tts` (Linux), `~/Library/Application Support/tts`
  (macOS), `%LOCALAPPDATA%\tts` (Windows).
- **Licence prompt:** XTTS-v2 is released under the
  [Coqui Public Model License](https://coqui.ai/cpml), which allows **non-commercial use only**.
  On first download you are asked to agree **in the terminal** (type `y`). The web page waits
  until you do. To accept it in advance, once you have read the licence:

  ```bash
  export COQUI_TOS_AGREED=1          # Windows PowerShell: $env:COQUI_TOS_AGREED=1
  ```

Quick test with the bundled sample book:

```bash
python app.py --headless --ebook demo_mini_story_chapters_Drew.epub
```

## 4. Usage: web UI

```bash
python app.py
```

Open **http://localhost:7860** in your browser.

1. **eBook / Document File:** upload your book. Open *Accepted formats and warnings* to see
   what is supported.
2. **Target Voice File (optional):** a clean recording of one speaker, ideally 6–30 seconds,
   WAV, no music or background noise. If you leave it empty, `default_voice.wav` is used.
   Only clone voices you have permission to use.
3. **Language:** language of the book (`en`, `es`, `fr`, `de`, `it`, `pt`, `pl`, `tr`, `ru`,
   `nl`, `cs`, `ar`, `zh-cn`, `ja`, `hu`, `ko`).
4. **Max minutes per output file:** `0` (default) gives **one file for the whole book**.
   Enter e.g. `30` to get `Part 1`, `Part 2`, … of at most 30 minutes each.
5. *Audio Generation Preferences* tab (optional): temperature, speed, etc. The defaults are fine.
6. Click **Convert to Audiobook**. Progress is shown in the terminal. When it finishes, the
   book plays in the page and **Download Audiobook Files** gives you the file.

Other options:

- **Use Custom Model:** use your own fine-tuned XTTS model (`model.pth`, `config.json`,
  `vocab.json`, or a zip URL containing them).
- The server listens on all network interfaces, so other devices on your network can open
  `http://<your-ip>:7860`. Add `--share True` for a temporary public Gradio link.

## 5. Usage: command line

```bash
python app.py --headless --ebook "My Book.epub"

# your own narrator voice, Spanish, split into 45-minute parts
python app.py --headless --ebook libro.epub --voice narrator.wav --language es --max_part_minutes 45
```

| Option | Default | Meaning |
|---|---|---|
| `--headless` | off | run without the web UI |
| `--ebook PATH` | — | input file (required with `--headless`) |
| `--voice PATH` | `default_voice.wav` | narrator voice sample |
| `--language CODE` | `en` | book language (see list above) |
| `--max_part_minutes N` | `0` | `0` = one file; `N` = parts of at most N minutes |
| `--speed X` | `1.0` | speaking speed |
| `--temperature X` | `0.65` | higher = more expressive, but more mistakes |
| `--use_custom_model` + `--custom_model/--custom_config/--custom_vocab` or `--custom_model_url` | off | fine-tuned XTTS model |
| `--share True` | off | public Gradio link (UI mode) |

Run `python app.py --help` for the full list.

## 6. Accepted formats and warnings

| Format | Notes |
|---|---|
| `.epub` | **Best results:** real chapters, cover art and title are used |
| `.mobi`, `.azw`, `.azw3` | Kindle, **DRM-free files only** |
| `.fb2`, `.docx`, `.odt`, `.rtf`, `.html`, `.htm`, `.xhtml`, `.lit`, `.pdb` | fine |
| `.txt` | works, see warning |
| `.pdf` | works, see warning |

Rejected: comics (`.cbz`, `.cbr`) and `.djvu`. They are images, so there is no text to read.

> **⚠️ .txt:** plain text has no real chapter structure, so chapters are guessed. A new chapter
> starts at a heading on its own line (`Chapter 3`, `CHAPTER IV`, a lone Roman numeral or
> `# Title`), and short sections are merged until a chapter has ~2,300+ characters. With no
> headings, chapters are cut by size. Separate paragraphs with blank lines. The file must be
> **UTF-8**, otherwise some characters come out garbled. There is no cover or title metadata;
> the file name becomes the book title.

> **⚠️ .pdf:** PDF stores page layout, not text flow. Expect page headers, footers and page
> numbers to be read aloud, footnotes to interrupt sentences, multi-column pages, tables and
> captions to come out in the wrong order, words hyphenated across lines to be split, and
> weak chapter detection. **Scanned PDFs** (photos of pages) contain no text: run OCR first,
> e.g. `ocrmypdf in.pdf out.pdf`. If less than 100 characters of text can be extracted, the
> app stops before narration instead of wasting hours. If an EPUB or DOCX of the same book
> exists, use that instead.

## 7. Output

- Finished books go to **`Audiobooks/`**:
  - `Audiobooks/<Book name>.m4b`: one file (default), or
  - `Audiobooks/<Book name> - Part 1.m4b`, `Part 2`, … when a max length is set.
- `.m4b` is the standard audiobook format: AAC audio with **chapter markers**, plus cover art
  when the source has one. It plays in Apple Books, VLC, BookPlayer, Smart AudioBook Player,
  foobar2000 and most players. Rename it to `.m4a` if a player refuses the extension.
- Size: roughly 20–30 MB per hour of audio (AAC 64 kbps mono, plenty for speech).
- `Working_files/` and `Chapter_wav_files/` are temporary. They are wiped at the start of each
  run, and the chapter audio is deleted after a successful merge.

## 8. How it works

```
input file
   │  1. format check (extension whitelist, .txt/.pdf warnings)
   ▼
chapter extraction ──► Working_files/temp_ebook/chapter_N.txt
   │  .txt : split directly on blank lines + heading detection
   │  other: Calibre ebook-convert → EPUB → one chapter per EPUB document
   │         (sections shorter than ~2,300 chars are merged into the previous one)
   │  2. sanity check: stop if (almost) no text was extracted
   ▼
narration (XTTS-v2, per chapter)
   │  NLTK splits each chapter into sentences; long sentences are cut to the
   │  model's per-language character limit; each piece is synthesised with
   │  the cloned voice (24 kHz mono)
   ▼
Chapter_wav_files/audio_chapter_N.wav  (+ .json with sentence timestamps)
   │
   ▼
assembly (assemble_audiobook)
   │  • measure each chapter from its WAV header (no decoding)
   │  • plan output: one part (default) or parts ≤ N minutes, cut at chapter
   │    boundaries first, sentence boundaries second (from the .json timestamps)
   │  • ffmpeg concat demuxer streams the chapter WAVs straight from disk
   │    → AAC 64k mono .m4b with chapter markers, title and cover art
   │  • ffprobe checks each file's length against the chapter audio total
   │  • only then is the file moved into Audiobooks/ (all-or-nothing)
   ▼
Audiobooks/<Book>.m4b
```

Design notes:

- **Why one `.m4b` instead of many files:** players handle chapters inside one file, so you
  keep navigation without managing dozens of fragments.
- **Why the ffmpeg concat demuxer:** the previous approach decoded every chapter into Python
  memory and wrote one giant temporary WAV, which used ~170 MB RAM per hour of audio and
  breaks past 4 GB. Streaming keeps memory flat regardless of book length.
- **Failure safety:** if any step of the merge fails, nothing half-written is left in
  `Audiobooks/`, and the chapter WAVs are kept so you can see what happened.

Everything lives in `app.py`. The main entry points are `convert_ebook_to_audio()` (the whole
pipeline), `create_chapter_labeled_book()` (chaptering),
`convert_chapters_to_audio_standard_model()` / `_custom_model()` (narration) and
`assemble_audiobook()` (merging).

## 9. Project layout

```
app.py                  # the whole app: web UI, CLI, chaptering, narration, merging
requirements.txt        # pinned Python dependencies
Dockerfile              # container build (see below)
default_voice.wav       # narrator voice used when you don't upload one
demo_mini_story_chapters_Drew.epub   # small sample book for testing
Audiobooks/             # finished audiobooks (created when you run it)
Working_files/          # temporary text (created and cleaned automatically)
Chapter_wav_files/      # temporary chapter audio (created and cleaned automatically)
legacy/, Notebooks/, readme/         # leftovers from the original project, not used by app.py
```

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `Calibre is not installed` | Install Calibre and make sure `ebook-convert --version` works in a **new** terminal. On macOS, if it is not found: `export PATH="/Applications/calibre.app/Contents/MacOS:$PATH"` |
| `ffmpeg was not found` / pydub warning about ffmpeg | Install ffmpeg and check `ffmpeg -version` |
| The page seems stuck on the first conversion | The terminal is waiting for you to accept the model licence; type `y`, or set `COQUI_TOS_AGREED=1` |
| `LookupError: punkt_tab` | `python -c "import nltk; nltk.download('punkt_tab')"` (normally done automatically) |
| Very slow | Expected on CPU. Use an NVIDIA GPU with the CUDA build of torch (see Installation) |
| `CUDA out of memory` | Close other GPU programs; XTTS needs roughly 4 GB of VRAM |
| Weird characters in narration from `.txt` | Re-save the file as UTF-8 |
| `Only N characters of text could be extracted` | The file is scanned/image-only or DRM-protected; OCR it or use another copy |
| Header/page numbers read aloud | That is a PDF limitation (see warnings); use EPUB/DOCX if possible |
| `Audiobook assembly failed …` | The chapter audio is kept in `Chapter_wav_files/`; the message says which step failed |

## 11. Docker

```bash
docker build -t audioconverter .

# NVIDIA GPU (needs the NVIDIA Container Toolkit); drop --gpus all for CPU
docker run --gpus all -p 7860:7860 \
  -e COQUI_TOS_AGREED=1 \
  -v tts-models:/root/.local/share/tts \
  -v "$(pwd)/Audiobooks:/app/Audiobooks" \
  audioconverter
```

Then open http://localhost:7860. The `tts-models` volume keeps the 1.8 GB model between runs.

## 12. Credits and licences

- Code: based on [ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook) by
  Drew Thomasson, MIT licence (see `LICENSE`).
- TTS engine: [coqui-tts](https://github.com/idiap/coqui-ai-TTS) (MPL-2.0).
- Voice model: [XTTS-v2](https://huggingface.co/coqui/XTTS-v2),
  [Coqui Public Model License](https://coqui.ai/cpml): **non-commercial use only**.
  Audio you generate falls under that licence.
