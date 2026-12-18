print("starting...")

import argparse

language_options = [
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko"
]
char_limits = {
    "en": 250,      # English
    "es": 239,      # Spanish
    "fr": 273,      # French
    "de": 253,      # German
    "it": 213,      # Italian
    "pt": 203,      # Portuguese
    "pl": 224,      # Polish
    "tr": 226,      # Turkish
    "ru": 182,      # Russian
    "nl": 251,      # Dutch
    "cs": 186,      # Czech
    "ar": 166,      # Arabic
    "zh-cn": 82,    # Chinese (Simplified)
    "ja": 71,       # Japanese
    "hu": 224,      # Hungarian
    "ko": 95,       # Korean
}

# Mapping of language codes to NLTK's supported language names
language_mapping = {
    "en": "english",
    "de": "german",
    "fr": "french",
    "es": "spanish",
    "it": "italian",
    "pt": "portuguese",
    "nl": "dutch",
    "pl": "polish",  
    "cs": "czech",   
    "ru": "russian",
    "tr": "turkish",
    "el": "greek",
    "et": "estonian",
    "no": "norwegian",
    "ml": "malayalam",
    "sl": "slovene",
    "da": "danish",
    "fi": "finnish",
    "sv": "swedish"
}


# Convert the list of languages to a string to display in the help text
language_options_str = ", ".join(language_options)

def str2bool(value):
    """argparse helper: `--flag`, `--flag True` and `--flag False` all behave as expected."""
    if isinstance(value, bool):
        return value
    if value.lower() in ("1", "true", "yes", "y", "on"):
        return True
    if value.lower() in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")

# Argument parser to handle optional parameters with descriptions
parser = argparse.ArgumentParser(
    description="Convert eBooks to Audiobooks using a Text-to-Speech model. You can either launch the Gradio interface or run the script in headless mode for direct conversion.",
    epilog="Example: python script.py --headless --ebook path_to_ebook --voice path_to_voice --language en --use_custom_model True --custom_model model.pth --custom_config config.json --custom_vocab vocab.json"
)
parser.add_argument("--share", type=str2bool, nargs="?", const=True, default=False, help="Set to True to enable a public shareable Gradio link. Defaults to False.")
parser.add_argument("--headless", type=str2bool, nargs="?", const=True, default=False, help="Set to True to run in headless mode without the Gradio interface. Defaults to False.")
parser.add_argument("--ebook", type=str, help="Path to the ebook file for conversion. Required in headless mode.")
parser.add_argument("--voice", type=str, help="Path to the target voice file for TTS. Optional, uses a default voice if not provided.")
parser.add_argument("--language", type=str, default="en", 
                    help=f"Language for the audiobook conversion. Options: {language_options_str}. Defaults to English (en).")
parser.add_argument("--use_custom_model", type=str2bool, nargs="?", const=True, default=False, 
                    help="Set to True to use a custom TTS model. Defaults to False. Must be True to use custom models, otherwise you'll get an error.")
parser.add_argument("--custom_model", type=str, help="Path to the custom model file (.pth). Required if using a custom model.")
parser.add_argument("--custom_config", type=str, help="Path to the custom config file (config.json). Required if using a custom model.")
parser.add_argument("--custom_vocab", type=str, help="Path to the custom vocab file (vocab.json). Required if using a custom model.")
parser.add_argument("--custom_model_url", type=str, 
                    help=("URL to download the custom model as a zip file. Optional, but will be used if provided. "
                          "Examples include David Attenborough's model: "
                          "'https://huggingface.co/drewThomasson/xtts_David_Attenborough_fine_tune/resolve/main/Finished_model_files.zip?download=true'. "
                          "More XTTS fine-tunes can be found on my Hugging Face at 'https://huggingface.co/drewThomasson'."))
parser.add_argument("--temperature", type=float, default=0.65, help="Temperature for the model. Defaults to 0.65. Higher Tempatures will lead to more creative outputs IE: more Hallucinations. Lower Tempatures will be more monotone outputs IE: less Hallucinations.")
parser.add_argument("--length_penalty", type=float, default=1.0, help="A length penalty applied to the autoregressive decoder. Defaults to 1.0.  Not applied to custom models.")
parser.add_argument("--repetition_penalty", type=float, default=2.0, help="A penalty that prevents the autoregressive decoder from repeating itself. Defaults to 2.0.")
parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling. Lower values mean more likely outputs and increased audio generation speed. Defaults to 50.")
parser.add_argument("--top_p", type=float, default=0.8, help="Top-p sampling. Lower values mean more likely outputs and increased audio generation speed. Defaults to 0.8.")
parser.add_argument("--speed", type=float, default=1.0, help="Speed factor for the speech generation. IE: How fast the Narrerator will speak. Defaults to 1.0.")
parser.add_argument("--max_part_minutes", type=float, default=0, help="Max length of one output audiobook file in minutes. 0 (default) = one single file for the whole book; e.g. 30 = sequential 'Part N' files of at most 30 minutes, cut at chapter/sentence boundaries.")
parser.add_argument("--enable_text_splitting", type=str2bool, nargs="?", const=True, default=False, help="Enable splitting text into sentences. Defaults to True.")

args = parser.parse_args()



import os
import shutil
import subprocess
import re
import json
import traceback
import threading
import queue
import numpy as np
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
import tempfile
import wave
from pydub import AudioSegment
import nltk
from nltk.tokenize import sent_tokenize
import sys
import torch
from TTS.api import TTS
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
from tqdm import tqdm
import gradio as gr
from gradio import Progress
import urllib.request
import zipfile
import socket
#import MeCab
#import unidic

#nltk.download('punkt_tab')
# Sentence splitting (nltk >= 3.9) needs the punkt_tab data; fetch it once if missing.
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# Import the locally stored Xtts default model
#import import_locally_stored_tts_model_files

#make the nltk folder point to the nltk folder in the app dir
#nltk.data.path.append('/home/user/app/nltk_data')

# Download UniDic if it's not already installed
#unidic.download()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device selected is: {device}")

# PyTorch >= 2.6 changed torch.load's weights_only default from False to True.
# XTTS / CoquiTTS model files contain non-tensor objects (configs, vocab dicts)
# that require weights_only=False. Patch torch.load globally so callers inside
# TTS continue to work without modification.
import warnings as _warnings
_warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*weights_only.*"
)
_orig_torch_load = torch.load
def _patched_torch_load(f, map_location=None, pickle_module=None, **kwargs):
    kwargs.setdefault('weights_only', False)
    if pickle_module is not None:
        return _orig_torch_load(f, map_location=map_location,
                                pickle_module=pickle_module, **kwargs)
    return _orig_torch_load(f, map_location=map_location, **kwargs)
torch.load = _patched_torch_load

#nltk.download('punkt')  # Make sure to download the necessary models


def download_and_extract_zip(url, extract_to='.'):
    try:
        # Ensure the directory exists
        os.makedirs(extract_to, exist_ok=True)
        
        zip_path = os.path.join(extract_to, 'model.zip')
        
        # Download with progress bar
        with tqdm(unit='B', unit_scale=True, miniters=1, desc="Downloading Model") as t:
            def reporthook(blocknum, blocksize, totalsize):
                t.total = totalsize
                t.update(blocknum * blocksize - t.n)

            urllib.request.urlretrieve(url, zip_path, reporthook=reporthook)
        print(f"Downloaded zip file to {zip_path}")
        
        # Unzipping with progress bar
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            files = zip_ref.namelist()
            with tqdm(total=len(files), unit="file", desc="Extracting Files") as t:
                for file in files:
                    if not file.endswith('/'):  # Skip directories
                        # Extract the file to the temporary directory
                        extracted_path = zip_ref.extract(file, extract_to)
                        # Move the file to the base directory
                        base_file_path = os.path.join(extract_to, os.path.basename(file))
                        os.rename(extracted_path, base_file_path)
                    t.update(1)
        
        # Cleanup: Remove the ZIP file and any empty folders
        os.remove(zip_path)
        for root, dirs, files in os.walk(extract_to, topdown=False):
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        print(f"Extracted files to {extract_to}")
        
        # Check if all required files are present
        required_files = ['model.pth', 'config.json', 'vocab.json_']
        missing_files = [file for file in required_files if not os.path.exists(os.path.join(extract_to, file))]
        
        if not missing_files:
            print("All required files (model.pth, config.json, vocab.json_) found.")
        else:
            print(f"Missing files: {', '.join(missing_files)}")
    
    except Exception as e:
        print(f"Failed to download or extract zip file: {e}")



def is_folder_empty(folder_path):
    if os.path.exists(folder_path) and os.path.isdir(folder_path):
        # List directory contents
        if not os.listdir(folder_path):
            return True  # The folder is empty
        else:
            return False  # The folder is not empty
    else:
        print(f"The path {folder_path} is not a valid folder.")
        return None  # The path is not a valid folder

def remove_folder_with_contents(folder_path):
    try:
        shutil.rmtree(folder_path)
        print(f"Successfully removed {folder_path} and all of its contents.")
    except Exception as e:
        print(f"Error removing {folder_path}: {e}")




def wipe_folder(folder_path):
    # Check if the folder exists
    if not os.path.exists(folder_path):
        print(f"The folder {folder_path} does not exist.")
        return

    # Iterate over all the items in the given folder
    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        # If it's a file, remove it and print a message
        if os.path.isfile(item_path):
            os.remove(item_path)
            print(f"Removed file: {item_path}")
        # If it's a directory, remove it recursively and print a message
        elif os.path.isdir(item_path):
            shutil.rmtree(item_path)
            print(f"Removed directory and its contents: {item_path}")
    
    print(f"All contents wiped from {folder_path}.")


# Example usage
# folder_to_wipe = 'path_to_your_folder'
# wipe_folder(folder_to_wipe)


def create_m4b_from_chapters(input_dir, ebook_file, output_dir):
    # Function to sort chapters based on their numeric order
    def sort_key(chapter_file):
        numbers = re.findall(r'\d+', chapter_file)
        return int(numbers[0]) if numbers else 0

    # Extract metadata and cover image from the eBook file
    def extract_metadata_and_cover(ebook_path):
        try:
            cover_path = ebook_path.rsplit('.', 1)[0] + '.jpg'
            subprocess.run(['ebook-meta', ebook_path, '--get-cover', cover_path], check=True)
            if os.path.exists(cover_path):
                return cover_path
        except Exception as e:
            print(f"Error extracting eBook metadata or cover: {e}")
        return None
        # Combine WAV files into a single file
    def combine_wav_files(chapter_files, output_path, batch_size=256):
        # Initialize an empty audio segment
        combined_audio = AudioSegment.empty()
    
        # Process the chapter files in batches
        for i in range(0, len(chapter_files), batch_size):
            batch_files = chapter_files[i:i + batch_size]
            batch_audio = AudioSegment.empty()  # Initialize an empty AudioSegment for the batch
    
            # Sequentially append each file in the current batch to the batch_audio
            for chapter_file in batch_files:
                audio_segment = AudioSegment.from_wav(chapter_file)
                batch_audio += audio_segment
    
            # Combine the batch audio with the overall combined_audio
            combined_audio += batch_audio
    
        # Export the combined audio to the output file path
        combined_audio.export(output_path, format='wav')
        print(f"Combined audio saved to {output_path}")

    # Function to generate metadata for M4B chapters
    def generate_ffmpeg_metadata(chapter_files, metadata_file):
        with open(metadata_file, 'w') as file:
            file.write(';FFMETADATA1\n')
            start_time = 0
            for index, chapter_file in enumerate(chapter_files):
                duration_ms = len(AudioSegment.from_wav(chapter_file))
                file.write(f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={start_time}\n')
                file.write(f'END={start_time + duration_ms}\ntitle=Chapter {index + 1}\n')
                start_time += duration_ms

    # Generate the final M4B file using ffmpeg
    def create_m4b(combined_wav, metadata_file, cover_image, output_m4b):
        # Ensure the output directory exists
        os.makedirs(os.path.dirname(output_m4b), exist_ok=True)
        
        ffmpeg_cmd = ['ffmpeg', '-i', combined_wav, '-i', metadata_file]
        if cover_image:
            ffmpeg_cmd += ['-i', cover_image, '-map', '0:a', '-map', '2:v']
        else:
            ffmpeg_cmd += ['-map', '0:a']
        
        ffmpeg_cmd += ['-map_metadata', '1', '-c:a', 'aac', '-b:a', '192k']
        if cover_image:
            ffmpeg_cmd += ['-c:v', 'png', '-disposition:v', 'attached_pic']
        ffmpeg_cmd += [output_m4b]

        subprocess.run(ffmpeg_cmd, check=True)



    # Main logic
    chapter_files = sorted([os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith('.wav')], key=sort_key)
    temp_dir = tempfile.gettempdir()
    temp_combined_wav = os.path.join(temp_dir, 'combined.wav')
    metadata_file = os.path.join(temp_dir, 'metadata.txt')
    cover_image = extract_metadata_and_cover(ebook_file)
    output_m4b = os.path.join(output_dir, os.path.splitext(os.path.basename(ebook_file))[0] + '.m4b')

    combine_wav_files(chapter_files, temp_combined_wav)
    generate_ffmpeg_metadata(chapter_files, metadata_file)
    create_m4b(temp_combined_wav, metadata_file, cover_image, output_m4b)

    # Cleanup
    if os.path.exists(temp_combined_wav):
        os.remove(temp_combined_wav)
    if os.path.exists(metadata_file):
        os.remove(metadata_file)
    if cover_image and os.path.exists(cover_image):
        os.remove(cover_image)

# Example usage
# create_m4b_from_chapters('path_to_chapter_wavs', 'path_to_ebook_file', 'path_to_output_dir')


# ---------------------------------------------------------------------------
# Audiobook assembly: merge the per-chapter wavs into the final .m4b file(s).
#
# Default (max_part_seconds=None): ONE .m4b for the whole book, with a chapter
# marker per chapter so players can still jump between chapters.
#
# Optional cap (CLI --max_part_minutes / "Max minutes per output file" in the UI):
# the book is split into sequential "<Book> - Part N.m4b" files, cut at chapter
# boundaries first and at sentence boundaries (from the .json manifests written by
# combine_wav_files) second -- never mid-sentence.
#
# The merge is streamed by ffmpeg's concat demuxer straight from the chapter wavs
# (inpoint/outpoint for partial chapters): no decoding into Python memory, no giant
# temporary combined.wav and no 4 GB WAV limit. Memory use is constant, so book
# length is effectively unbounded.
# ---------------------------------------------------------------------------

DEFAULT_MAX_PART_SECONDS = None   # None -> one single audiobook file
MIN_FILL_MS = 60 * 1000           # don't top up a part with < 60 s of a split chapter
FFPROBE_TOLERANCE_SECONDS = 2     # container / AAC-priming rounding allowed in verification
AUDIOBOOK_AAC_BITRATE = "64k"     # XTTS outputs 24 kHz mono speech; 64k mono AAC is plenty
AUDIOBOOK_CHANNELS = 1


class AudiobookAssemblyError(Exception):
    """
    Raised when merging the per-chapter wavs into verified .m4b file(s) fails.
    The per-chapter wavs in Chapter_wav_files/ are then left in place for debugging;
    they are intermediate artifacts, NOT the finished audiobook.
    """
    pass


def _wav_info(wav_path):
    """Duration (ms) and PCM format of a wav, read from its header only (no decoding)."""
    try:
        with wave.open(wav_path, 'rb') as w:
            rate = w.getframerate()
            duration_ms = int(w.getnframes() * 1000 / rate) if rate else 0
            return duration_ms, (rate, w.getnchannels(), w.getsampwidth())
    except (wave.Error, EOFError):
        pass
    # Not plain PCM (e.g. a float wav) -- fall back to a full decode.
    try:
        seg = AudioSegment.from_wav(wav_path)
    except (CouldntDecodeError, OSError, IndexError) as e:
        raise AudiobookAssemblyError(
            f"Chapter audio {wav_path} is unreadable or corrupt ({e}). "
            f"Re-run the conversion; the other chapter wavs were kept.") from e
    return len(seg), (seg.frame_rate, seg.channels, seg.sample_width)


def _load_chapter_units(input_dir):
    """
    Return the audio_chapter_N.wav files in input_dir, in chapter order, as dicts
    {chapter_num, wav_path, duration_ms, fmt, cutpoints}. cutpoints are sentence end
    times (ms) from the audio_chapter_N.wav.json manifest, used only when a length cap
    forces a chapter to be split; a missing/corrupt manifest just means no cutpoints.
    """
    def sort_key(fname):
        numbers = re.findall(r'\d+', fname)
        return int(numbers[0]) if numbers else 0

    wav_files = sorted((f for f in os.listdir(input_dir) if f.endswith('.wav')), key=sort_key)

    units = []
    for fname in wav_files:
        wav_path = os.path.join(input_dir, fname)
        match = re.search(r'(\d+)', fname)
        chapter_num = int(match.group(1)) if match else len(units)

        duration_ms, fmt = _wav_info(wav_path)
        if duration_ms <= 0:
            print(f"Warning: chapter wav {wav_path} is empty; skipping.")
            continue

        cutpoints = []
        manifest_path = wav_path + ".json"
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, 'r', encoding='utf-8') as mf:
                    manifest = json.load(mf)
                cutpoints = [s["end_ms"] for s in manifest.get("sentences", []) if "end_ms" in s]
            except (OSError, ValueError, TypeError, AttributeError) as e:
                print(f"Warning: could not parse manifest {manifest_path}: {e}. "
                      f"{fname} can only be hard-cut if it alone exceeds the length cap.")
                cutpoints = []

        units.append({
            "chapter_num": chapter_num,
            "wav_path": wav_path,
            "duration_ms": duration_ms,
            "fmt": fmt,
            "cutpoints": sorted(set(cp for cp in cutpoints if 0 < cp < duration_ms)),
        })

    return units


def _last_cutpoint_at_most(cutpoints, limit_ms):
    """Return the largest cutpoint <= limit_ms, or None if none qualify."""
    best = None
    for cp in cutpoints:
        if cp <= limit_ms:
            if best is None or cp > best:
                best = cp
        else:
            break
    return best


def pack_chapters_into_parts(chapters, max_part_ms=None):
    """
    Pure, audio-free packing step.

    chapters: ordered list of {chapter_num, duration_ms, cutpoints}.
    max_part_ms: None/0 -> everything goes into ONE part (the default).
                 Otherwise each part's total duration is <= max_part_ms, cutting at
                 chapter boundaries first and sentence cutpoints second; a hard cut is
                 used (and reported) only if a single sentence is longer than the cap.

    Returns (parts, warnings); each part is an ordered list of slices
    {chapter_num, start_ms, end_ms}. Content is never reordered.
    """
    if not max_part_ms:
        single = [{"chapter_num": c["chapter_num"], "start_ms": 0, "end_ms": c["duration_ms"]}
                  for c in chapters if c["duration_ms"] > 0]
        return ([single] if single else []), []

    parts = []
    warnings = []
    current_part = []
    current_part_ms = 0

    def close_current_part():
        nonlocal current_part, current_part_ms
        if current_part:
            parts.append(current_part)
        current_part = []
        current_part_ms = 0

    for chapter in chapters:
        chapter_num = chapter["chapter_num"]
        duration_ms = chapter["duration_ms"]
        cutpoints = chapter["cutpoints"]

        if duration_ms <= 0:
            continue

        if current_part_ms + duration_ms <= max_part_ms:
            current_part.append({"chapter_num": chapter_num, "start_ms": 0, "end_ms": duration_ms})
            current_part_ms += duration_ms
            continue

        remaining_ms = max_part_ms - current_part_ms
        remainder_start = 0

        if remaining_ms >= MIN_FILL_MS and cutpoints:
            split_point = _last_cutpoint_at_most(cutpoints, remaining_ms)
            if split_point and split_point > 0:
                current_part.append({"chapter_num": chapter_num, "start_ms": 0, "end_ms": split_point})
                current_part_ms += split_point
                remainder_start = split_point

        close_current_part()

        cursor = remainder_start
        while (duration_ms - cursor) > max_part_ms:
            limit = cursor + max_part_ms
            split_point = _last_cutpoint_at_most(cutpoints, limit)
            if split_point is None or split_point <= cursor:
                split_point = limit
                msg = (f"WARNING: chapter {chapter_num} has no sentence boundary between "
                       f"{cursor}ms and {limit}ms; hard cut at {limit}ms. A single "
                       f"sentence/fragment is longer than the {max_part_ms // 1000}s cap.")
                print(msg)
                warnings.append(msg)
            parts.append([{"chapter_num": chapter_num, "start_ms": cursor, "end_ms": split_point}])
            cursor = split_point

        current_part = [{"chapter_num": chapter_num, "start_ms": cursor, "end_ms": duration_ms}]
        current_part_ms = duration_ms - cursor

    close_current_part()

    return parts, warnings


def _extract_cover_image(ebook_file, work_dir):
    """Extract cover art with Calibre's ebook-meta into work_dir. Returns path or None."""
    cover_path = os.path.join(work_dir, 'cover.jpg')
    try:
        subprocess.run(['ebook-meta', ebook_file, '--get-cover', cover_path],
                       check=True, capture_output=True)
        if os.path.exists(cover_path) and os.path.getsize(cover_path) > 0:
            return cover_path
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"Note: no cover art extracted (non-fatal, continuing without cover): {e}")
    return None


def _ffconcat_quote(path):
    """Quote a path for an ffconcat list (single quotes, ' escaped as '\\'')."""
    return "'" + os.path.abspath(path).replace("'", "'\\''") + "'"


def _write_concat_list(chapters_by_num, slices, list_path):
    """Write an ffconcat list for one part. Returns the expected duration in ms."""
    expected_ms = 0
    with open(list_path, 'w', encoding='utf-8') as f:
        f.write('ffconcat version 1.0\n')
        for sl in slices:
            unit = chapters_by_num[sl["chapter_num"]]
            f.write(f'file {_ffconcat_quote(unit["wav_path"])}\n')
            if sl["start_ms"] > 0:
                f.write(f'inpoint {sl["start_ms"] / 1000:.3f}\n')
            if sl["end_ms"] < unit["duration_ms"]:
                f.write(f'outpoint {sl["end_ms"] / 1000:.3f}\n')
            expected_ms += sl["end_ms"] - sl["start_ms"]
    return expected_ms


def _ffmeta_escape(value):
    """Escape a value for ffmpeg's ;FFMETADATA1 format."""
    return re.sub(r'([=;#\\\n])', r'\\\1', str(value))


def _generate_part_metadata(chapters_by_num, slices, metadata_file, part_label=None):
    """
    Write ffmpeg ;FFMETADATA1 with one chapter marker per slice. Original chapter
    numbers are kept so a part that starts mid-chapter doesn't restart at "Chapter 1".
    """
    with open(metadata_file, 'w', encoding='utf-8') as f:
        f.write(';FFMETADATA1\n')
        if part_label:
            f.write(f'title={_ffmeta_escape(part_label)}\n')
            f.write('genre=Audiobook\n')
        start_time = 0
        for sl in slices:
            duration_ms = sl["end_ms"] - sl["start_ms"]
            f.write('[CHAPTER]\nTIMEBASE=1/1000\n')
            f.write(f'START={start_time}\n')
            f.write(f'END={start_time + duration_ms}\n')
            f.write(f'title=Chapter {sl["chapter_num"] + 1}\n')
            start_time += duration_ms


def _encode_m4b(list_path, metadata_file, cover_image, output_path):
    """Stream-concat the listed wavs and encode them to AAC .m4b at output_path."""
    cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
           '-f', 'concat', '-safe', '0', '-i', list_path,
           '-i', metadata_file]
    if cover_image:
        cmd += ['-i', cover_image, '-map', '0:a', '-map', '2:v',
                '-c:v', 'png', '-disposition:v:0', 'attached_pic']
    else:
        cmd += ['-map', '0:a']
    cmd += ['-map_metadata', '1', '-map_chapters', '1',
            '-c:a', 'aac', '-b:a', AUDIOBOOK_AAC_BITRATE, '-ac', str(AUDIOBOOK_CHANNELS),
            '-movflags', '+faststart', '-f', 'ipod', output_path]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise AudiobookAssemblyError("ffmpeg was not found. Install ffmpeg (e.g. `brew install ffmpeg`).") from e
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or '').strip()[-1500:]
        raise AudiobookAssemblyError(f"ffmpeg failed while encoding {output_path}: {tail}") from e


def _verify_m4b(path, expected_seconds, max_seconds=None):
    """
    ffprobe the encoded file: it must be readable, its duration must match the summed
    chapter audio (catches truncated/silently-failed merges) and, when a cap is set,
    stay within it. Returns the measured duration in seconds.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise AudiobookAssemblyError(f"Verification failed: {path} is missing or empty.")
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', path],
            check=True, capture_output=True, text=True)
        duration = float(result.stdout.strip())
    except FileNotFoundError as e:
        raise AudiobookAssemblyError("ffprobe was not found. Install ffmpeg (it includes ffprobe).") from e
    except (subprocess.CalledProcessError, ValueError) as e:
        raise AudiobookAssemblyError(f"Verification failed: ffprobe could not read {path}: {e}") from e

    tolerance = max(FFPROBE_TOLERANCE_SECONDS, expected_seconds * 0.005)
    if abs(duration - expected_seconds) > tolerance:
        raise AudiobookAssemblyError(
            f"Verification failed: {path} is {duration:.1f}s long but the chapter audio "
            f"adds up to {expected_seconds:.1f}s (merge was truncated or corrupted).")
    if max_seconds and duration > max_seconds + FFPROBE_TOLERANCE_SECONDS:
        raise AudiobookAssemblyError(
            f"Verification failed: {path} is {duration:.1f}s, over the {max_seconds:.0f}s cap.")
    return duration


def _fmt_hms(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def assemble_audiobook(input_dir, ebook_file, output_dir, max_part_seconds=DEFAULT_MAX_PART_SECONDS):
    """
    Merge all audio_chapter_N.wav files in input_dir into the final audiobook.

    max_part_seconds=None (default) -> one file "<Book>.m4b" with chapter markers.
    max_part_seconds=N -> sequential "<Book> - Part K.m4b" files of at most N seconds
    (a book that fits in one part still gets the plain "<Book>.m4b" name).

    All-or-nothing: every output is encoded to a temp file, verified with ffprobe and
    only then moved into place. On any failure, AudiobookAssemblyError is raised, parts
    already written by this run are removed, and the chapter wavs are kept for
    debugging. On success the chapter wavs/manifests are deleted. Returns the paths.
    """
    book_title = os.path.splitext(os.path.basename(ebook_file))[0]

    units = _load_chapter_units(input_dir)
    if not units:
        raise AudiobookAssemblyError(
            f"No chapter audio (.wav) files found in {input_dir}; synthesis produced no output.")

    formats = {u["fmt"] for u in units}
    if len(formats) > 1:
        raise AudiobookAssemblyError(
            f"Chapter wavs have mixed audio formats {sorted(formats)} (rate, channels, "
            f"sample width); they must be identical to be merged.")

    max_part_ms = int(max_part_seconds * 1000) if max_part_seconds else None
    chapters_by_num = {u["chapter_num"]: u for u in units}
    parts, pack_warnings = pack_chapters_into_parts(
        [{"chapter_num": u["chapter_num"], "duration_ms": u["duration_ms"], "cutpoints": u["cutpoints"]}
         for u in units],
        max_part_ms,
    )
    if not parts:
        raise AudiobookAssemblyError("Packing produced zero output parts.")

    os.makedirs(output_dir, exist_ok=True)
    work_dir = tempfile.mkdtemp(prefix="audiobook_assembly_")
    rendered_paths = []
    try:
        cover_image = _extract_cover_image(ebook_file, work_dir)
        for i, slices in enumerate(parts):
            if len(parts) == 1:
                output_m4b = os.path.join(output_dir, f"{book_title}.m4b")
                part_label = book_title
            else:
                output_m4b = os.path.join(output_dir, f"{book_title} - Part {i + 1}.m4b")
                part_label = f"{book_title} - Part {i + 1}"

            list_path = os.path.join(work_dir, f"part_{i + 1}.ffconcat")
            metadata_file = os.path.join(work_dir, f"part_{i + 1}.ffmeta")
            temp_m4b = os.path.join(work_dir, f"part_{i + 1}.m4b")

            expected_ms = _write_concat_list(chapters_by_num, slices, list_path)
            _generate_part_metadata(chapters_by_num, slices, metadata_file, part_label=part_label)
            _encode_m4b(list_path, metadata_file, cover_image, temp_m4b)
            duration = _verify_m4b(temp_m4b, expected_ms / 1000, max_part_seconds)
            shutil.move(temp_m4b, output_m4b)  # works across filesystems (tmp -> project dir)
            rendered_paths.append(output_m4b)
            print(f"Verified {i + 1}/{len(parts)}: {output_m4b} ({_fmt_hms(duration)})")
    except (AudiobookAssemblyError, OSError, ValueError) as e:
        for p in rendered_paths:
            try:
                os.remove(p)
            except OSError:
                pass
        if isinstance(e, AudiobookAssemblyError):
            raise
        raise AudiobookAssemblyError(
            f"Assembly failed: {e}. Chapter wavs in {input_dir} were kept for debugging.") from e
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    # Success: the chapter wavs are pure intermediates now.
    for u in units:
        for path in (u["wav_path"], u["wav_path"] + ".json"):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError as e:
                    print(f"Warning: could not remove intermediate file {path}: {e}")

    if pack_warnings:
        print(f"Assembly completed with {len(pack_warnings)} hard-cut warning(s) (see above).")

    return rendered_paths



#this code right here isnt the book grabbing thing but its before to refrence in order to create the sepecial chapter labeled book thing with calibre idk some systems cant seem to get it so just in case but the next bit of code after this is the book grabbing code with booknlp 
import os
import subprocess
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
import re
import csv
import nltk

# Only run the main script if Value is True
def create_chapter_labeled_book(ebook_file_path):
    # Function to ensure the existence of a directory
    def ensure_directory(directory_path):
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)
            print(f"Created directory: {directory_path}")

    ensure_directory(os.path.join(".", 'Working_files', 'Book'))

    def convert_to_epub(input_path, output_path):
        # Convert the ebook to EPUB format using Calibre's ebook-convert
        try:
            subprocess.run(['ebook-convert', input_path, output_path], check=True)
        except subprocess.CalledProcessError as e:
            print(f"An error occurred while converting the eBook: {e}")
            return False
        return True

    def save_chapters_as_text(epub_path):
        # Create the directory if it doesn't exist
        directory = os.path.join(".", "Working_files", "temp_ebook")
        ensure_directory(directory)

        # Open the EPUB file
        book = epub.read_epub(epub_path)

        previous_chapter_text = ''
        previous_filename = ''
        chapter_counter = 0

        # Iterate through the items in the EPUB file
        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                # Use BeautifulSoup to parse HTML content
                soup = BeautifulSoup(item.get_content(), 'html.parser')
                text = soup.get_text()

                # Check if the text is not empty
                if text.strip():
                    if len(text) < 2300 and previous_filename:
                        # Append text to the previous chapter if it's short
                        with open(previous_filename, 'a', encoding='utf-8') as file:
                            file.write('\n' + text)
                    else:
                        # Create a new chapter file and increment the counter
                        previous_filename = os.path.join(directory, f"chapter_{chapter_counter}.txt")
                        chapter_counter += 1
                        with open(previous_filename, 'w', encoding='utf-8') as file:
                            file.write(text)
                            print(f"Saved chapter: {previous_filename}")

    def save_chapters_from_plain_text(txt_path, min_chapter_chars=2300):
        """
        Direct .txt -> chapter_N.txt path that bypasses Calibre's ebook-convert/EPUB
        item-splitting heuristic entirely. Plain .txt files have no EPUB document-item
        structure, so routing them through Calibre first (as the EPUB path does for
        every other format) is what produces the "excessive spurious chapter splits"
        the brief calls out for .txt input -- Calibre's txt->epub conversion can chop
        a single text file into many small HTML "items" with no real chapter meaning.

        Instead, for .txt we split directly on blank-line-delimited paragraphs/sections,
        treating common chapter heading patterns ("Chapter N", "CHAPTER N", a lone
        Roman numeral, or a markdown-style heading) as a strong signal to start a new
        chapter, and otherwise greedily merging short sections into the previous chapter
        (same merge-threshold convention as the EPUB path, for consistent chapter sizes)
        so we don't end up with one chapter per paragraph.
        """
        directory = os.path.join(".", "Working_files", "temp_ebook")
        ensure_directory(directory)

        with open(txt_path, 'r', encoding='utf-8', errors='replace') as f:
            raw_text = f.read()

        # Split on blank lines into candidate sections (paragraphs/blocks).
        blocks = [b.strip() for b in re.split(r'\n\s*\n', raw_text) if b.strip()]
        if not blocks:
            blocks = [raw_text.strip()] if raw_text.strip() else []

        heading_pattern = re.compile(
            r'^(chapter\s+\d+|chapter\s+[ivxlcdm]+|#{1,3}\s+\S|[ivxlcdm]+\.?)\s*$',
            re.IGNORECASE
        )

        chapter_counter = 0
        current_chunks = []
        current_len = 0

        def flush_chapter():
            nonlocal chapter_counter, current_chunks, current_len
            if not current_chunks:
                return
            filename = os.path.join(directory, f"chapter_{chapter_counter}.txt")
            with open(filename, 'w', encoding='utf-8') as out:
                out.write('\n\n'.join(current_chunks))
            print(f"Saved chapter: {filename}")
            chapter_counter += 1
            current_chunks = []
            current_len = 0

        for block in blocks:
            first_line = block.splitlines()[0].strip() if block.splitlines() else ''
            is_heading = bool(heading_pattern.match(first_line)) and len(first_line) < 60

            if is_heading and current_len >= min_chapter_chars:
                # Strong chapter-boundary signal AND current chapter already has
                # meaningful content -- start a fresh chapter rather than merging.
                flush_chapter()
                current_chunks.append(block)
                current_len += len(block)
            elif current_len == 0 or current_len < min_chapter_chars:
                # Keep growing the current chapter until it reaches a sane minimum
                # size, regardless of heading signals -- this is what prevents
                # "one chapter per paragraph" for plain .txt input.
                current_chunks.append(block)
                current_len += len(block)
            else:
                # Current chapter is already large enough; this block starts the next one.
                flush_chapter()
                current_chunks.append(block)
                current_len += len(block)

        flush_chapter()

        if chapter_counter == 0:
            # Degenerate case (e.g. an essentially empty file) -- still produce one
            # chapter file so downstream synthesis has something to read rather than
            # silently producing zero audio.
            filename = os.path.join(directory, "chapter_0.txt")
            with open(filename, 'w', encoding='utf-8') as out:
                out.write(raw_text)
            print(f"Saved chapter: {filename} (fallback, no content blocks detected)")

    # Example usage
    input_ebook = ebook_file_path  # Replace with your eBook file path
    output_epub = os.path.join(".", "Working_files", "temp.epub")


    if os.path.exists(output_epub):
        os.remove(output_epub)
        print(f"File {output_epub} has been removed.")
    else:
        print(f"The file {output_epub} does not exist.")

    if input_ebook.lower().endswith('.txt'):
        # Plain .txt: chapter directly from the source text, skipping Calibre's
        # ebook-convert/EPUB step entirely (see save_chapters_from_plain_text docstring
        # for why -- this is the fix for excessive spurious chapter splits on .txt).
        save_chapters_from_plain_text(input_ebook)
    else:
        # Non-.txt path: convert to EPUB via Calibre first, then extract chapters.
        # Previously this used `elif convert_to_epub(...):` which silently did
        # nothing on Calibre failure -- synthesis would then run over an empty
        # chapters dir and produce no audio. Now we raise explicitly so the caller
        # gets a clear error instead of a cryptic "no chapter audio found" message.
        if not convert_to_epub(input_ebook, output_epub):
            raise RuntimeError(
                f"Failed to convert '{os.path.basename(input_ebook)}' to EPUB. "
                f"Calibre's ebook-convert returned an error. The file may be "
                f"corrupted, password-protected, or in an unsupported format."
            )
        save_chapters_as_text(output_epub)

    # Download the necessary NLTK data (if not already present)
    #nltk.download('punkt')

    def process_chapter_files(folder_path, output_csv):
        with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            # Write the header row
            writer.writerow(['Text', 'Start Location', 'End Location', 'Is Quote', 'Speaker', 'Chapter'])

            # Process each chapter file
            chapter_files = sorted(os.listdir(folder_path), key=lambda x: int(x.split('_')[1].split('.')[0]))
            for filename in chapter_files:
                if filename.startswith('chapter_') and filename.endswith('.txt'):
                    chapter_number = int(filename.split('_')[1].split('.')[0])
                    file_path = os.path.join(folder_path, filename)

                    try:
                        with open(file_path, 'r', encoding='utf-8') as file:
                            text = file.read()
                            # Insert "NEWCHAPTERABC" at the beginning of each chapter's text
                            if text:
                                text = "NEWCHAPTERABC" + text
                            sentences = nltk.tokenize.sent_tokenize(text)
                            for sentence in sentences:
                                start_location = text.find(sentence)
                                end_location = start_location + len(sentence)
                                writer.writerow([sentence, start_location, end_location, 'True', 'Narrator', chapter_number])
                    except Exception as e:
                        print(f"Error processing file {filename}: {e}")

    # Example usage
    folder_path = os.path.join(".", "Working_files", "temp_ebook")
    output_csv = os.path.join(".", "Working_files", "Book", "Other_book.csv")

    process_chapter_files(folder_path, output_csv)

    def sort_key(filename):
        """Extract chapter number for sorting."""
        match = re.search(r'chapter_(\d+)\.txt', filename)
        return int(match.group(1)) if match else 0

    def combine_chapters(input_folder, output_file):
        # Create the output folder if it doesn't exist
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        # List all txt files and sort them by chapter number
        files = [f for f in os.listdir(input_folder) if f.endswith('.txt')]
        sorted_files = sorted(files, key=sort_key)

        with open(output_file, 'w', encoding='utf-8') as outfile:  # Specify UTF-8 encoding here
            for i, filename in enumerate(sorted_files):
                with open(os.path.join(input_folder, filename), 'r', encoding='utf-8') as infile:  # And here
                    outfile.write(infile.read())
                    # Add the marker unless it's the last file
                    if i < len(sorted_files) - 1:
                        outfile.write("\nNEWCHAPTERABC\n")

    # Paths
    input_folder = os.path.join(".", 'Working_files', 'temp_ebook')
    output_file = os.path.join(".", 'Working_files', 'Book', 'Chapter_Book.txt')


    # Combine the chapters
    combine_chapters(input_folder, output_file)

    ensure_directory(os.path.join(".", "Working_files", "Book"))


#create_chapter_labeled_book()




import os
import subprocess
import sys
import torchaudio

# Check if Calibre's ebook-convert tool is installed
def calibre_installed():
    try:
        subprocess.run(['ebook-convert', '--version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except FileNotFoundError:
        print("Calibre is not installed. Please install Calibre for this functionality.")
        return False


import os
import torch
from TTS.api import TTS
from nltk.tokenize import sent_tokenize
from pydub import AudioSegment

default_target_voice_path = "default_voice.wav"  # Ensure this is a valid path
default_language_code = "en"


# Function to check if vocab.json exists and rename it
def rename_vocab_file_if_exists(directory):
    vocab_path = os.path.join(directory, 'vocab.json')
    new_vocab_path = os.path.join(directory, 'vocab.json_')

    # Check if vocab.json exists
    if os.path.exists(vocab_path):
        # Rename the file
        os.rename(vocab_path, new_vocab_path)
        print(f"Renamed {vocab_path} to {new_vocab_path}")
        return True  # Return True if the file was found and renamed


def combine_wav_files(input_directory, output_directory, file_name, sentence_texts=None):
    """
    Combine all fragment .wav files in input_directory (in numeric order) into a single
    output wav file. If sentence_texts is provided (a dict mapping fragment index -> text,
    or a list aligned by sorted fragment order), also writes a sidecar JSON manifest
    "<file_name>.json" next to the output wav recording each fragment's start/end ms.
    This manifest is used by assemble_audiobook() as sentence-level cutpoints for clean
    splitting inside long chapters, without needing to re-run TTS or re-tokenize text.
    """
    # Ensure that the output directory exists, create it if necessary
    os.makedirs(output_directory, exist_ok=True)

    # Specify the output file path
    output_file_path = os.path.join(output_directory, file_name)

    # Initialize an empty audio segment
    combined_audio = AudioSegment.empty()

    # Get a list of all .wav files in the specified input directory and sort them
    input_file_paths = sorted(
        [os.path.join(input_directory, f) for f in os.listdir(input_directory) if f.endswith(".wav")],
        key=lambda f: int(''.join(filter(str.isdigit, os.path.basename(f))) or '0')
    )

    # Sequentially append each file to the combined_audio, recording per-fragment
    # start/end timestamps (ms) for the sentence-cutpoint manifest.
    sentence_entries = []
    cursor_ms = 0
    for idx, input_file_path in enumerate(input_file_paths):
        audio_segment = AudioSegment.from_wav(input_file_path)
        frag_duration_ms = len(audio_segment)
        combined_audio += audio_segment
        text = None
        if sentence_texts is not None:
            try:
                text = sentence_texts[idx]
            except (IndexError, KeyError, TypeError):
                text = None
        sentence_entries.append({
            "start_ms": cursor_ms,
            "end_ms": cursor_ms + frag_duration_ms,
            "text": text if text is not None else ""
        })
        cursor_ms += frag_duration_ms

    # Export the combined audio to the output file path
    combined_audio.export(output_file_path, format='wav')

    print(f"Combined audio saved to {output_file_path}")

    if sentence_texts is not None:
        manifest = {
            "total_duration_ms": cursor_ms,
            "sentences": sentence_entries
        }
        manifest_path = output_file_path + ".json"
        tmp_manifest_path = manifest_path + ".tmp"
        try:
            with open(tmp_manifest_path, 'w', encoding='utf-8') as mf:
                json.dump(manifest, mf)
            os.replace(tmp_manifest_path, manifest_path)
            print(f"Sentence cutpoint manifest saved to {manifest_path}")
        except Exception as e:
            print(f"Warning: failed to write sentence cutpoint manifest {manifest_path}: {e}")
            if os.path.exists(tmp_manifest_path):
                try:
                    os.remove(tmp_manifest_path)
                except OSError:
                    pass

# Function to split long strings into parts
# Modify the function to handle special cases for Chinese, Italian, and default for others
def split_long_sentence(sentence, language='en', max_pauses=10):
    """
    Splits a sentence into parts based on length or number of pauses without recursion.
    
    :param sentence: The sentence to split.
    :param language: The language of the sentence (default is English).
    :param max_pauses: Maximum allowed number of pauses in a sentence.
    :return: A list of sentence parts that meet the criteria.
    """
    #Get the Max character length for the selected language -2 : with a default of 248 if no language is found
    max_length = (char_limits.get(language, 250)-2)

    # Adjust the pause punctuation symbols based on language
    if language == 'zh-cn':
        punctuation = ['，', '。', '；', '？', '！']  # Chinese-specific pause punctuation including sentence-ending marks
    elif language == 'ja':
        punctuation = ['、', '。', '；', '？', '！']  # Japanese-specific pause punctuation
    elif language == 'ko':
        punctuation = ['，', '。', '；', '？', '！']  # Korean-specific pause punctuation
    elif language == 'ar':
        punctuation = ['،', '؛', '؟', '!', '·', '؛', '.']  # Arabic-specific punctuation
    elif language == 'en':
        punctuation = [',', ';', '.']  # English-specific pause punctuation
    else:
        # Default pause punctuation for other languages (es, fr, de, it, pt, pl, cs, ru, nl, tr, hu)
        punctuation = [',', '.', ';', ':', '?', '!']


    
    parts = []
    while len(sentence) > max_length or sum(sentence.count(p) for p in punctuation) > max_pauses:
        possible_splits = [i for i, char in enumerate(sentence) if char in punctuation and i < max_length]
        if possible_splits:
            # Find the best place to split the sentence, preferring the last possible split to keep parts longer
            split_at = possible_splits[-1] + 1
        else:
            # If no punctuation to split on within max_length, split at max_length
            split_at = max_length
        
        # Split the sentence and add the first part to the list
        parts.append(sentence[:split_at].strip())
        sentence = sentence[split_at:].strip()
    
    # Add the remaining part of the sentence
    parts.append(sentence)
    return parts

"""
if 'tts' not in locals():
    tts = TTS(selected_tts_model, progress_bar=True).to(device)
"""
from tqdm import tqdm


def _iter_chapters_prefetched(chapters_dir, chapter_files, language):
    """
    Yield (chapter_num, sentences, error) for each chapter, pre-reading and
    NLTK-tokenizing the NEXT chapter in a background thread while the GPU is
    busy synthesizing the current one.  Hides the disk-read + tokenization
    latency (~5-50 ms per chapter) that otherwise stalls the GPU between chapters.
    Tier-2 optimisation — pure CPU, works on any hardware.
    """
    q = queue.Queue(maxsize=2)   # buffer at most 2 chapters ahead

    def _worker():
        for chapter_file in chapter_files:
            match = re.search(r"chapter_(\d+)\.txt$", chapter_file)
            if not match:
                continue
            chapter_num = int(match.group(1))
            chapter_path = os.path.join(chapters_dir, chapter_file)
            try:
                with open(chapter_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                # Normalise embedded single newlines → spaces so that table
                # rows / soft line-breaks do not become one giant "sentence"
                # that overflows XTTS's 400-token limit.
                text = _normalize_text_for_tts(text)
                nltk_lang = language_mapping.get(language)
                sentences = (sent_tokenize(text, language=nltk_lang)
                             if nltk_lang else [text])
                q.put((chapter_num, sentences, None))
            except Exception as e:
                q.put((chapter_num, None, e))
        q.put(None)   # sentinel

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is None:
            break
        yield item


def _wav_array_to_audiosegment(wav_array, sample_rate=24000):
    """
    Convert a float32 numpy array (values in [-1, 1]) from model.inference()
    to a pydub AudioSegment without touching the filesystem.
    Tier-1 optimisation — eliminates per-fragment temp-file write + read-back.
    """
    wav_np = np.clip(np.array(wav_array, dtype=np.float32), -1.0, 1.0)
    wav_int16 = (wav_np * 32767).astype(np.int16)
    return AudioSegment(
        data=wav_int16.tobytes(),
        sample_width=2,       # 16-bit PCM
        frame_rate=sample_rate,
        channels=1,
    )


def _normalize_text_for_tts(text):
    """
    Clean a text block before it is sent to NLTK / XTTS.

    Source documents (especially PDFs and ebooks) often contain:
    - Single \\n characters inside paragraphs (soft line-breaks from layout)
    - Tables where each row ends with \\n
    - Footnote markers, page numbers, etc.

    NLTK's sent_tokenize treats \\n as whitespace, so a table like
        "Dept  Applicants\\nMath  825\\nPhysics 307"
    becomes a single "sentence" that can exceed XTTS's 400-token limit.

    Fix: replace single \\n (not paragraph breaks) with a space so sentences
    are properly delimited, then collapse redundant whitespace.
    """
    # Keep double-newlines (paragraph breaks); replace single newlines with space
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    # Collapse tabs, multiple spaces, etc.
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def _bisect_and_synthesize(text, inference_fn, max_depth=4):
    """
    Recursively bisect a text fragment that is too long for XTTS (>400 tokens)
    and synthesize each half independently. Returns a list of AudioSegments.

    Falls back to a single empty segment (silent) only when max_depth is
    exhausted — i.e., a single WORD still exceeds 400 tokens, which should
    never happen in practice.
    """
    if max_depth == 0 or not text.strip():
        print(f"  [bisect] Fragment cannot be reduced further; "
              f"producing silence for: {text[:80]!r}")
        return []

    try:
        seg = inference_fn(text)
        return [seg]
    except AssertionError as e:
        if '400 tokens' not in str(e):
            raise
        # Split at the last word boundary before the midpoint
        mid = len(text) // 2
        split_at = text.rfind(' ', 0, mid)
        if split_at <= 0:                 # no space found — hard split at midpoint
            split_at = mid
        left  = text[:split_at].strip()
        right = text[split_at:].strip()
        print(f"  [bisect] Fragment too long ({len(text)} chars); "
              f"splitting into {len(left)}+{len(right)} chars.")
        segs = []
        if left:
            segs += _bisect_and_synthesize(left,  inference_fn, max_depth - 1)
        if right:
            segs += _bisect_and_synthesize(right, inference_fn, max_depth - 1)
        return segs


def _join_segments(segments):
    """
    O(n) AudioSegment join via raw-bytes concatenation instead of the O(n²)
    repeated += copy that pydub produces when concatenating in a loop.
    Tier-1 optimisation.
    """
    if not segments:
        return AudioSegment.empty()
    ref = segments[0]
    raw = b''.join(s.raw_data for s in segments)
    return AudioSegment(
        data=raw,
        sample_width=ref.sample_width,
        frame_rate=ref.frame_rate,
        channels=ref.channels,
    )


def _write_chapter_wav_and_manifest(segments, manifest_entries, total_ms,
                                    output_path):
    """Write the combined chapter WAV and its sidecar JSON manifest."""
    combined = _join_segments(segments)
    combined.export(output_path, format='wav')

    manifest_path = output_path + ".json"
    tmp_path = manifest_path + ".tmp"
    try:
        with open(tmp_path, 'w', encoding='utf-8') as mf:
            json.dump({"total_duration_ms": total_ms,
                       "sentences": manifest_entries}, mf)
        os.replace(tmp_path, manifest_path)
    except Exception as e:
        print(f"Warning: could not write sentence manifest {manifest_path}: {e}")

# Convert chapters to audio using XTTS

def convert_chapters_to_audio_custom_model(chapters_dir, output_audio_dir, temperature, length_penalty, repetition_penalty, top_k, top_p, speed, enable_text_splitting, target_voice_path=None, language=None, custom_model=None):
    if not os.path.isdir(chapters_dir):
        raise FileNotFoundError(
            f"Chapters directory '{chapters_dir}' does not exist. "
            f"Chapter extraction must have failed or was skipped."
        )

    if target_voice_path is None:
        target_voice_path = default_target_voice_path

    if not os.path.exists(output_audio_dir):
        os.makedirs(output_audio_dir)

    # ── Model loading + Tier-1 speaker embedding cache ───────────────────────
    if custom_model:
        print("Loading custom model…")
        config = XttsConfig()
        config.load_json(custom_model['config'])
        model = Xtts.init_from_config(config)
        model.load_checkpoint(
            config,
            checkpoint_path=custom_model['model'],
            vocab_path=custom_model['vocab'],
            use_deepspeed=False,
        )
        model.to(device)

        # ── Tier 2 (CUDA): BF16 + torch.compile ──────────────────────────────
        if device.type == 'cuda':
            try:
                model = model.to(torch.bfloat16)
                print("BF16 half-precision enabled for custom model (CUDA).")
            except Exception as e:
                print(f"BF16 not available, using FP32: {e}")
            try:
                import torch._dynamo
                torch._dynamo.config.suppress_errors = True
                model.gpt = torch.compile(model.gpt, mode="reduce-overhead")
                print("torch.compile applied to custom model GPT backbone.")
            except Exception as e:
                print(f"torch.compile not available: {e}")

        print("Computing speaker latents (cached for all chapters)…")
        with torch.inference_mode():
            gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
                audio_path=[target_voice_path]
            )
        xtts_model = model
        use_direct_inference = True
        tts = None
    else:
        # Fallback: no custom model files provided – use standard XTTS v2
        selected_tts_model = "tts_models/multilingual/multi-dataset/xtts_v2"
        tts = TTS(selected_tts_model, progress_bar=False).to(device)
        use_direct_inference = False
        xtts_model = gpt_cond_latent = speaker_embedding = None

        # Still cache speaker embedding via the standard model path
        try:
            xtts_model = tts.synthesizer.tts_model
            with torch.inference_mode():
                gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
                    audio_path=[target_voice_path]
                )
            use_direct_inference = True
            print("Speaker embedding cached for standard fallback path.")
        except Exception as e:
            print(f"Speaker embedding caching unavailable ({e}); using tts_to_file().")

    chapter_files = sorted(
        [f for f in os.listdir(chapters_dir)
         if f.endswith('.txt') and re.search(r'chapter_\d+\.txt$', f)]
    )
    total_chapters = len(chapter_files)
    print(f"\nCustom model synthesis: {total_chapters} chapter(s) to process.")

    # ── Tier 2: prefetch next chapter while GPU synthesizes current ───────────
    for chapter_idx, (chapter_num, sentences, read_err) in enumerate(
            _iter_chapters_prefetched(chapters_dir, chapter_files, language), start=1):

        if read_err:
            print(f"\n[ERROR] Could not read chapter {chapter_num}: {read_err!r}")
            traceback.print_exc()
            continue

        output_file_name   = f"audio_chapter_{chapter_num}.wav"
        output_chapter_wav = os.path.join(output_audio_dir, output_file_name)

        print(f"\n[{chapter_idx}/{total_chapters}] Synthesizing chapter {chapter_num} "
              f"({len(sentences)} sentence(s))…")

        # ── Tier 1: in-memory fragment accumulation ───────────────────────────
        in_memory_segments = []
        manifest_entries   = []
        total_ms = 0

        _tmp_c = [0]
        def _infer_fragment(text):
            if use_direct_inference:
                with torch.inference_mode():
                    out = xtts_model.inference(
                        text, language,
                        gpt_cond_latent, speaker_embedding,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        top_k=top_k, top_p=top_p, speed=speed,
                        enable_text_splitting=enable_text_splitting,
                    )
                return _wav_array_to_audiosegment(out["wav"])
            else:
                language_code = language if language else default_language_code
                _tmp_c[0] += 1
                _tmp_dir = os.path.join(".", "Working_files", "temp")
                os.makedirs(_tmp_dir, exist_ok=True)
                _tmp_path = os.path.join(_tmp_dir, f"_f{_tmp_c[0]}.wav")
                tts.tts_to_file(
                    text=text, file_path=_tmp_path,
                    speaker_wav=target_voice_path,
                    language=language_code,
                    temperature=temperature,
                    length_penalty=length_penalty,
                    repetition_penalty=repetition_penalty,
                    top_k=top_k, top_p=top_p, speed=speed,
                    enable_text_splitting=enable_text_splitting,
                )
                seg = AudioSegment.from_wav(_tmp_path)
                os.remove(_tmp_path)
                return seg

        try:
            for sentence in tqdm(sentences, desc=f"Chapter {chapter_num}"):
                for fragment in split_long_sentence(sentence, language=language):
                    if not fragment.strip():
                        continue
                    try:
                        new_segs = _bisect_and_synthesize(fragment, _infer_fragment)
                        for seg in new_segs:
                            frag_ms = len(seg)
                            in_memory_segments.append(seg)
                            manifest_entries.append({
                                "start_ms": total_ms,
                                "end_ms":   total_ms + frag_ms,
                                "text":     fragment,
                            })
                            total_ms += frag_ms

                    except Exception as frag_err:
                        print(f"\n[WARNING] Fragment failed "
                              f"(chapter {chapter_num}): {frag_err!r}")
                        print(f"  Fragment: {fragment[:120]!r}")
                        traceback.print_exc()

            if in_memory_segments:
                _write_chapter_wav_and_manifest(
                    in_memory_segments, manifest_entries,
                    total_ms, output_chapter_wav
                )
                print(f"[{chapter_idx}/{total_chapters}] Chapter {chapter_num} done "
                      f"({len(in_memory_segments)} fragment(s), "
                      f"{total_ms / 1000:.1f}s).")
            else:
                print(f"[WARNING] Chapter {chapter_num}: no audio produced; "
                      f"chapter will be absent from the final audiobook.")

        except Exception as chapter_err:
            print(f"\n[ERROR] Chapter {chapter_num} failed: {chapter_err!r}")
            traceback.print_exc()
            print("  Continuing with remaining chapters…")



def convert_chapters_to_audio_standard_model(chapters_dir, output_audio_dir, temperature, length_penalty, repetition_penalty, top_k, top_p, speed, enable_text_splitting, target_voice_path=None, language="en"):
    if not os.path.isdir(chapters_dir):
        raise FileNotFoundError(
            f"Chapters directory '{chapters_dir}' does not exist. "
            f"Chapter extraction must have failed or was skipped."
        )

    selected_tts_model = "tts_models/multilingual/multi-dataset/xtts_v2"
    tts = TTS(selected_tts_model, progress_bar=False).to(device)

    if not os.path.exists(output_audio_dir):
        os.makedirs(output_audio_dir)

    speaker_wav_path = target_voice_path if target_voice_path else default_target_voice_path

    # ── Tier 1: cache speaker embedding once ─────────────────────────────────
    # tts_to_file() re-processes the reference WAV on every call (~40-60% of
    # wall-clock time).  Compute the conditioning latents once here and call
    # model.inference() directly inside the loop instead.
    use_direct_inference = False
    xtts_model = gpt_cond_latent = speaker_embedding = None
    try:
        xtts_model = tts.synthesizer.tts_model
        with torch.inference_mode():
            gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
                audio_path=[speaker_wav_path]
            )
        use_direct_inference = True
        print("Speaker embedding cached (computed once for the entire book).")
    except Exception as e:
        print(f"Note: speaker embedding caching unavailable ({e}); "
              f"falling back to tts_to_file() per fragment.")

    # ── Tier 2 (CUDA only): BF16 half-precision + torch.compile ──────────────
    if device.type == 'cuda' and use_direct_inference:
        try:
            tts.synthesizer.tts_model = tts.synthesizer.tts_model.to(torch.bfloat16)
            gpt_cond_latent  = gpt_cond_latent.to(torch.bfloat16)
            speaker_embedding = speaker_embedding.to(torch.bfloat16)
            print("BF16 half-precision enabled (1.5-2× faster on CUDA).")
        except Exception as e:
            print(f"BF16 not available on this GPU, staying at FP32: {e}")
        try:
            import torch._dynamo
            torch._dynamo.config.suppress_errors = True
            tts.synthesizer.tts_model.gpt = torch.compile(
                tts.synthesizer.tts_model.gpt, mode="reduce-overhead"
            )
            print("torch.compile applied to GPT backbone "
                  "(first sentence will be slower – compilation warmup).")
        except Exception as e:
            print(f"torch.compile not available: {e}")

    chapter_files = sorted(
        [f for f in os.listdir(chapters_dir)
         if f.endswith('.txt') and re.search(r'chapter_\d+\.txt$', f)]
    )
    total_chapters = len(chapter_files)
    print(f"\nStandard model synthesis: {total_chapters} chapter(s) to process.")

    # ── Tier 2: prefetch next chapter text while GPU synthesizes current ──────
    for chapter_idx, (chapter_num, sentences, read_err) in enumerate(
            _iter_chapters_prefetched(chapters_dir, chapter_files, language), start=1):

        if read_err:
            print(f"\n[ERROR] Could not read chapter {chapter_num}: {read_err!r}")
            traceback.print_exc()
            continue

        output_file_name  = f"audio_chapter_{chapter_num}.wav"
        output_chapter_wav = os.path.join(output_audio_dir, output_file_name)

        print(f"\n[{chapter_idx}/{total_chapters}] Synthesizing chapter {chapter_num} "
              f"({len(sentences)} sentence(s))…")

        # ── Tier 1: accumulate fragments in RAM; no temp files ────────────────
        in_memory_segments = []
        manifest_entries   = []
        total_ms = 0

        _tmp_c = [0]
        def _infer_fragment(text):
            if use_direct_inference:
                with torch.inference_mode():
                    out = xtts_model.inference(
                        text=text,
                        language=language,
                        gpt_cond_latent=gpt_cond_latent,
                        speaker_embedding=speaker_embedding,
                        temperature=temperature,
                        length_penalty=length_penalty,
                        repetition_penalty=repetition_penalty,
                        top_k=top_k,
                        top_p=top_p,
                        speed=speed,
                        enable_text_splitting=enable_text_splitting,
                    )
                return _wav_array_to_audiosegment(out["wav"])
            else:
                _tmp_c[0] += 1
                _tmp_dir = os.path.join(".", "Working_files", "temp")
                os.makedirs(_tmp_dir, exist_ok=True)
                _tmp_path = os.path.join(_tmp_dir, f"_f{_tmp_c[0]}.wav")
                tts.tts_to_file(
                    text=text, file_path=_tmp_path,
                    speaker_wav=speaker_wav_path, language=language,
                    temperature=temperature, length_penalty=length_penalty,
                    repetition_penalty=repetition_penalty, top_k=top_k,
                    top_p=top_p, speed=speed,
                    enable_text_splitting=enable_text_splitting,
                )
                seg = AudioSegment.from_wav(_tmp_path)
                os.remove(_tmp_path)
                return seg

        try:
            for sentence in tqdm(sentences, desc=f"Chapter {chapter_num}"):
                for fragment in split_long_sentence(sentence, language=language):
                    if not fragment.strip():
                        continue
                    try:
                        new_segs = _bisect_and_synthesize(fragment, _infer_fragment)
                        for seg in new_segs:
                            frag_ms = len(seg)
                            in_memory_segments.append(seg)
                            manifest_entries.append({
                                "start_ms": total_ms,
                                "end_ms":   total_ms + frag_ms,
                                "text":     fragment,
                            })
                            total_ms += frag_ms

                    except Exception as frag_err:
                        print(f"\n[WARNING] Fragment failed "
                              f"(chapter {chapter_num}): {frag_err!r}")
                        print(f"  Fragment: {fragment[:120]!r}")
                        traceback.print_exc()

            if in_memory_segments:
                # ── Tier 1: O(n) raw-bytes join ──────────────────────────────
                _write_chapter_wav_and_manifest(
                    in_memory_segments, manifest_entries,
                    total_ms, output_chapter_wav
                )
                print(f"[{chapter_idx}/{total_chapters}] Chapter {chapter_num} done "
                      f"({len(in_memory_segments)} fragment(s), "
                      f"{total_ms / 1000:.1f}s).")
            else:
                print(f"[WARNING] Chapter {chapter_num}: no audio produced; "
                      f"chapter will be absent from the final audiobook.")

        except Exception as chapter_err:
            print(f"\n[ERROR] Chapter {chapter_num} failed: {chapter_err!r}")
            traceback.print_exc()
            print("  Continuing with remaining chapters…")



# ---------------------------------------------------------------------------
# Accepted input formats
#
# .txt is chaptered directly (no Calibre). Every other format goes through Calibre's
# ebook-convert -> EPUB -> chapters, so any format Calibre reads *as text* works.
# Image-only formats (comics .cbz/.cbr, scanned .djvu) are deliberately not accepted:
# there is no text in them to narrate.
# ---------------------------------------------------------------------------

SUPPORTED_INPUT_FORMATS = {
    ".epub": "EPUB (best results: real chapters, cover, title)",
    ".mobi": "Kindle MOBI (DRM-free only)",
    ".azw": "Kindle AZW (DRM-free only)",
    ".azw3": "Kindle AZW3/KF8 (DRM-free only)",
    ".fb2": "FictionBook",
    ".docx": "Microsoft Word",
    ".odt": "OpenDocument Text",
    ".rtf": "Rich Text Format",
    ".html": "HTML",
    ".htm": "HTML",
    ".xhtml": "XHTML",
    ".lit": "Microsoft Reader",
    ".pdb": "Palm eReader",
    ".txt": "Plain text (see warning)",
    ".pdf": "PDF (see warning)",
}

INPUT_FORMAT_WARNINGS = {
    ".txt": (
        "TXT files have no real chapter structure, so chapters are guessed: a new chapter "
        "starts at a heading on its own line ('Chapter 3', 'CHAPTER IV', a lone Roman "
        "numeral, or '# Title'), and short sections are merged until a chapter has about "
        "2,300+ characters; with no headings, chapters are cut by size. Separate paragraphs "
        "with blank lines for good results. The file must be UTF-8 encoded, otherwise some "
        "characters come out garbled. There is no cover or title metadata; the file name "
        "is used as the book title."
    ),
    ".pdf": (
        "PDF is a page-layout format, not a text format. Expect page headers, footers and "
        "page numbers to be read aloud, footnotes to interrupt sentences, multi-column "
        "pages, tables and captions to be read out of order, words hyphenated across lines "
        "to be split, and weak chapter detection. Scanned PDFs (images of pages) contain "
        "no text at all and must be OCR'd first (e.g. `ocrmypdf in.pdf out.pdf`). If an "
        "EPUB or DOCX version of the book exists, use that instead."
    ),
}

MIN_EXTRACTED_TEXT_CHARS = 100  # less than this after extraction = nothing to narrate


def check_input_format(path):
    """
    Validate the input file's extension before any work starts.
    Returns (ok, error_message, warnings).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_INPUT_FORMATS:
        return False, (
            f"Unsupported input format '{ext or '(no extension)'}'. "
            f"Accepted formats: {', '.join(SUPPORTED_INPUT_FORMATS)}."
        ), []
    warnings = [f"{ext.upper()[1:]} input: {INPUT_FORMAT_WARNINGS[ext]}"] if ext in INPUT_FORMAT_WARNINGS else []
    return True, "", warnings


def supported_formats_markdown():
    exts = ", ".join(f"`{e}`" for e in SUPPORTED_INPUT_FORMATS)
    lines = [f"**Accepted formats:** {exts}. EPUB gives the best results; "
             f"Kindle formats must be DRM-free.", ""]
    for ext, text in INPUT_FORMAT_WARNINGS.items():
        lines += [f"⚠️ **{ext}:** {text}", ""]
    return "\n".join(lines)


def _minutes_to_cap_seconds(max_part_minutes):
    """UI/CLI minutes -> seconds cap; 0, empty or invalid means no cap (one file)."""
    try:
        minutes = float(max_part_minutes or 0)
    except (TypeError, ValueError):
        minutes = 0
    return minutes * 60 if minutes > 0 else None



# Define the functions to be used in the Gradio interface
def convert_ebook_to_audio(ebook_file, target_voice_file, language, use_custom_model, custom_model_file, custom_config_file, custom_vocab_file, temperature, length_penalty, repetition_penalty, top_k, top_p, speed, enable_text_splitting, custom_model_url=None, max_part_minutes=None, progress=gr.Progress()):

    ebook_file_path = args.ebook if args.ebook else ebook_file.name
    target_voice = args.voice if args.voice else target_voice_file.name if target_voice_file else None
    custom_model = None

    # Reject unsupported formats up front and surface format-specific warnings.
    fmt_ok, fmt_error, input_warnings = check_input_format(ebook_file_path)
    if not fmt_ok:
        print(fmt_error)
        return fmt_error, None
    for w in input_warnings:
        print(f"WARNING: {w}")
        if not args.headless:
            gr.Warning(w)
    input_ext = os.path.splitext(ebook_file_path)[1].lower()
    max_part_seconds = _minutes_to_cap_seconds(max_part_minutes)


    working_files = os.path.join(".", "Working_files", "temp_ebook")
    full_folder_working_files = os.path.join(".", "Working_files")
    chapters_directory = os.path.join(".", "Working_files", "temp_ebook")
    output_audio_directory = os.path.join(".", 'Chapter_wav_files')
    remove_folder_with_contents(full_folder_working_files)
    remove_folder_with_contents(output_audio_directory)

    # If running in headless mode, use the language from args
    if args.headless and args.language:
        language = args.language
    else:
        language = language  # Gradio dropdown value

    # If headless is used with the custom model arguments
    if args.use_custom_model and args.custom_model and args.custom_config and args.custom_vocab:
        custom_model = {
            'model': args.custom_model,
            'config': args.custom_config,
            'vocab': args.custom_vocab
        }

    elif use_custom_model and custom_model_file and custom_config_file and custom_vocab_file:
        custom_model = {
            'model': custom_model_file.name,
            'config': custom_config_file.name,
            'vocab': custom_vocab_file.name
        }
    if (use_custom_model and custom_model_url) or (args.use_custom_model and custom_model_url):
        print(f"Received custom model URL: {custom_model_url}")
        download_dir = os.path.join(".", "Working_files", "custom_model")
        download_and_extract_zip(custom_model_url, download_dir)

        # Check if vocab.json exists and rename it
        if rename_vocab_file_if_exists(download_dir):
            print("vocab.json file was found and renamed.")
        
        custom_model = {
            'model': os.path.join(download_dir, 'model.pth'),
            'config': os.path.join(download_dir, 'config.json'),
            'vocab': os.path.join(download_dir, 'vocab.json_')
        }
    
    try:
        progress(0, desc="Starting conversion")
    except Exception as e:
        print(f"Error updating progress: {e}")
    
    # Plain .txt input no longer requires Calibre (see create_chapter_labeled_book /
    # save_chapters_from_plain_text) -- only non-.txt formats still need ebook-convert.
    if not ebook_file_path.lower().endswith('.txt') and not calibre_installed():
        return "Calibre is not installed. Calibre is required for non-.txt ebook formats.", None


    try:
        progress(0.1, desc="Creating chapter-labeled book")
    except Exception as e:
        print(f"Error updating progress: {e}")
    
    try:
        create_chapter_labeled_book(ebook_file_path)
    except RuntimeError as e:
        print(f"Chapter extraction error: {e}")
        return str(e), None

    # Validate that chapter extraction actually produced chapter files before
    # starting TTS (which can take hours) -- gives a clear early error instead
    # of a cryptic "no chapter audio found" message from assemble_audiobook.
    if not os.path.isdir(chapters_directory):
        msg = (f"Chapter extraction failed: directory '{chapters_directory}' was not "
               f"created. The input file may be in an unsupported format or Calibre "
               f"failed to process it.")
        print(msg)
        return msg, None
    chapter_txt_files = [f for f in os.listdir(chapters_directory)
                         if re.search(r'chapter_\d+\.txt$', f)]
    if not chapter_txt_files:
        msg = (f"Chapter extraction failed: no chapter_N.txt files found in "
               f"'{chapters_directory}'. The input file may be empty or unreadable.")
        print(msg)
        return msg, None

    extracted_chars = 0
    for fname in chapter_txt_files:
        with open(os.path.join(chapters_directory, fname), 'r', encoding='utf-8', errors='replace') as fh:
            extracted_chars += len(fh.read().strip())
    if extracted_chars < MIN_EXTRACTED_TEXT_CHARS:
        if input_ext == ".pdf":
            hint = ("This PDF looks scanned (images of pages, no text layer). Run OCR first, "
                    "e.g. `ocrmypdf input.pdf output.pdf`, then convert the OCR'd file.")
        else:
            hint = "The file may be empty, image-only or DRM-protected."
        msg = f"Only {extracted_chars} characters of text could be extracted, so there is nothing to narrate. {hint}"
        print(msg)
        return msg, None

    audiobook_output_path = os.path.join(".", "Audiobooks")
    
    try:
        progress(0.3, desc="Converting chapters to audio")
    except Exception as e:
        print(f"Error updating progress: {e}")
    
    if use_custom_model:
        convert_chapters_to_audio_custom_model(chapters_directory, output_audio_directory, temperature, length_penalty, repetition_penalty, top_k, top_p, speed, enable_text_splitting, target_voice, language, custom_model)
    else:
        convert_chapters_to_audio_standard_model(chapters_directory, output_audio_directory, temperature, length_penalty, repetition_penalty, top_k, top_p, speed, enable_text_splitting, target_voice, language)
    
    try:
        progress(0.9, desc="Assembling final audiobook file(s)")
    except Exception as e:
        print(f"Error updating progress: {e}")

    os.makedirs(audiobook_output_path, exist_ok=True)

    try:
        part_paths = assemble_audiobook(output_audio_directory, ebook_file_path, audiobook_output_path,
                                        max_part_seconds=max_part_seconds)
    except AudiobookAssemblyError as e:
        error_message = (
            f"Audiobook assembly failed: {e} "
            f"The per-chapter audio fragments in '{output_audio_directory}' were preserved "
            f"for debugging and are NOT the finished audiobook -- conversion did not complete."
        )
        print(error_message)
        try:
            progress(1.0, desc="Conversion failed")
        except Exception as pe:
            print(f"Error updating progress: {pe}")
        return error_message, None

    try:
        progress(1.0, desc="Conversion complete")
    except Exception as e:
        print(f"Error updating progress: {e}")

    if len(part_paths) == 1:
        status_message = f"Audiobook created as one file: {part_paths[0]}"
    else:
        joined = "\n".join(part_paths)
        status_message = (
            f"Audiobook created as {len(part_paths)} sequential parts "
            f"(each <= {max_part_seconds / 60:g} minutes):\n{joined}"
        )
    if input_warnings:
        status_message += "\n\n" + "\n\n".join(f"WARNING: {w}" for w in input_warnings)
    print(status_message)
    # First part is returned as the single playable filepath for the Gradio audio
    # player; list_audiobook_files()/download_audiobooks() already glob all .m4b
    # files in Audiobooks/ for the download button, so all parts are downloadable
    # with no further change needed there.
    return status_message, part_paths[0]


def list_audiobook_files(audiobook_folder):
    # List all files in the audiobook folder
    files = []
    for filename in os.listdir(audiobook_folder):
        if filename.endswith('.m4b'):  # Adjust the file extension as needed
            files.append(os.path.join(audiobook_folder, filename))
    return files

def download_audiobooks():
    audiobook_output_path = os.path.join(".", "Audiobooks")
    return list_audiobook_files(audiobook_output_path)


# Gradio UI setup
def run_gradio_interface():
    language_options = [
        "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko"
    ]

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="blue",
        neutral_hue="blue",
        text_size=gr.themes.sizes.text_md,
    )

# Gradio UI setup
def run_gradio_interface():
    language_options = [
        "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko"
    ]

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="blue",
        neutral_hue="blue",
        text_size=gr.themes.sizes.text_md,
    )

    with gr.Blocks(theme=theme) as demo:
        gr.Markdown(
        """
        # eBook to Audiobook Converter

        Transform your eBooks into immersive audiobooks with optional custom TTS models.

        This interface is based on [Ebook2AudioBookXTTS](https://github.com/DrewThomasson/ebook2audiobookXTTS).
        """
        )

        with gr.Tabs():  # Create tabs for better UI organization
            with gr.TabItem("Input Options"):
                with gr.Row():
                    with gr.Column(scale=3):
                        ebook_file = gr.File(label="eBook / Document File", file_types=list(SUPPORTED_INPUT_FORMATS))
                        with gr.Accordion("Accepted formats and warnings", open=False):
                            gr.Markdown(supported_formats_markdown())
                        target_voice_file = gr.File(label="Target Voice File (Optional)")
                        language = gr.Dropdown(label="Language", choices=language_options, value="en")
                        max_part_minutes = gr.Number(
                            label="Max minutes per output file",
                            value=0, minimum=0, precision=0,
                            info="0 = one single audiobook file (default). E.g. 30 = sequential 30-minute parts."
                        )

                    with gr.Column(scale=3):
                        use_custom_model = gr.Checkbox(label="Use Custom Model")
                        custom_model_file = gr.File(label="Custom Model File (Optional)", visible=False)
                        custom_config_file = gr.File(label="Custom Config File (Optional)", visible=False)
                        custom_vocab_file = gr.File(label="Custom Vocab File (Optional)", visible=False)
                        custom_model_url = gr.Textbox(label="Custom Model Zip URL (Optional)", visible=False)

            with gr.TabItem("Audio Generation Preferences"):  # New tab for preferences
                gr.Markdown(
                """
                ### Customize Audio Generation Parameters
                
                Adjust the settings below to influence how the audio is generated. You can control the creativity, speed, repetition, and more.
                """
                )
                temperature = gr.Slider(
                    label="Temperature", 
                    minimum=0.1, 
                    maximum=10.0, 
                    step=0.1, 
                    value=0.65,
                    info="Higher values lead to more creative, unpredictable outputs. Lower values make it more monotone."
                )
                length_penalty = gr.Slider(
                    label="Length Penalty", 
                    minimum=0.5, 
                    maximum=10.0, 
                    step=0.1, 
                    value=1.0, 
                    info="Penalize longer sequences. Higher values produce shorter outputs. Not applied to custom models."
                )
                repetition_penalty = gr.Slider(
                    label="Repetition Penalty", 
                    minimum=1.0, 
                    maximum=10.0, 
                    step=0.1, 
                    value=2.0, 
                    info="Penalizes repeated phrases. Higher values reduce repetition."
                )
                top_k = gr.Slider(
                    label="Top-k Sampling", 
                    minimum=10, 
                    maximum=100, 
                    step=1, 
                    value=50, 
                    info="Lower values restrict outputs to more likely words and increase speed at which audio generates. "
                )
                top_p = gr.Slider(
                    label="Top-p Sampling", 
                    minimum=0.1, 
                    maximum=1.0, 
                    step=.01, 
                    value=0.8, 
                    info="Controls cumulative probability for word selection. Lower values make the output more predictable and increase speed at which audio generates."
                )
                speed = gr.Slider(
                    label="Speed", 
                    minimum=0.5, 
                    maximum=3.0, 
                    step=0.1, 
                    value=1.0, 
                    info="Adjusts How fast the narrator will speak."
                )
                enable_text_splitting = gr.Checkbox(
                    label="Enable Text Splitting", 
                    value=False,
                    info="Splits long texts into sentences to generate audio in chunks. Useful for very long inputs."
                )

        convert_btn = gr.Button("Convert to Audiobook", variant="primary")
        output = gr.Textbox(label="Conversion Status")
        audio_player = gr.Audio(label="Audiobook Player", type="filepath")
        download_btn = gr.Button("Download Audiobook Files")
        download_files = gr.File(label="Download Files", interactive=False)

        convert_btn.click(
            lambda *args: convert_ebook_to_audio(
                *args[:7], 
                float(args[7]),  # Ensure temperature is float
                float(args[8]),  # Ensure length_penalty is float
                float(args[9]),  # Ensure repetition_penalty is float
                int(args[10]),   # Ensure top_k is int
                float(args[11]), # Ensure top_p is float
                float(args[12]), # Ensure speed is float
                *args[13:]
            ),
            inputs=[
                ebook_file, target_voice_file, language, use_custom_model, custom_model_file, custom_config_file, 
                custom_vocab_file, temperature, length_penalty, repetition_penalty, 
                top_k, top_p, speed, enable_text_splitting, custom_model_url, max_part_minutes
            ],
            outputs=[output, audio_player]
        )


        use_custom_model.change(
            lambda x: [gr.update(visible=x)] * 4,
            inputs=[use_custom_model],
            outputs=[custom_model_file, custom_config_file, custom_vocab_file, custom_model_url]
        )

        download_btn.click(
            download_audiobooks,
            outputs=[download_files]
        )

    # Get the correct local IP or localhost
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)

    # Ensure Gradio runs and prints the correct local IP
    print(f"Running on local URL: http://{local_ip}:7860")
    print(f"Running on local URL: http://localhost:7860")

    # Launch Gradio app
    demo.launch(server_name="0.0.0.0", server_port=7860, share=args.share)





# Check if running in headless mode
if args.headless:
    # If the arg.custom_model_url exists then use it as the custom_model_url lol
    custom_model_url = args.custom_model_url if args.custom_model_url else None
    
    if not args.ebook:
        print("Error: In headless mode, you must specify an ebook file using --ebook.")
        exit(1)

    ebook_file_path = args.ebook
    target_voice = args.voice if args.voice else None
    custom_model = None

    if args.use_custom_model:
        # Check if custom_model_url is provided
        if args.custom_model_url:
            # Download the custom model from the provided URL
            custom_model_url = args.custom_model_url
        else:
            # If no URL is provided, ensure all custom model files are provided
            if not args.custom_model or not args.custom_config or not args.custom_vocab:
                print("Error: You must provide either a --custom_model_url or all of the following arguments:")
                print("--custom_model, --custom_config, and --custom_vocab")
                exit(1)
            else:
                # Assign the custom model files
                custom_model = {
                    'model': args.custom_model,
                    'config': args.custom_config,
                    'vocab': args.custom_vocab
                }



    # Example headless execution
    convert_ebook_to_audio(ebook_file_path, target_voice, args.language, args.use_custom_model, args.custom_model, args.custom_config, args.custom_vocab, args.temperature, args.length_penalty, args.repetition_penalty, args.top_k, args.top_p, args.speed, args.enable_text_splitting, custom_model_url, args.max_part_minutes)


else:
    # Launch Gradio UI
    run_gradio_interface()
