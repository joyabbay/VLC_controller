from pathlib import Path
import tarfile
import urllib.request

# Resolves to <project_root>/models (parent of the scripts/ folder)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

FILES = [
    {
        "target": "vad/silero_vad.onnx",
        "url": "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
        "is_archive": False,
    },
    {
        "target": "kws",
        "archive_dir": "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
        "is_archive": True,
    },
    {
        "target": "asr",
        "archive_dir": "sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        "is_archive": True,
    },
    {
        "target": "moonshine",
        "archive_dir": "sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-base-en-quantized-2026-02-27.tar.bz2",
        "is_archive": True,
    },
    {
        "target": "whisper",
        "archive_dir": "sherpa-onnx-whisper-base.en",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-base.en.tar.bz2",
        "is_archive": True,
    },
    {
        "target": "sense_voice",
        "archive_dir": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        "is_archive": True,
    },
]


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    if total_size > 0:
        pct = min(100, block_num * block_size * 100 // total_size)
        print(f"\r  Downloading... {pct}%", end="", flush=True)


def download_and_extract() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Target directory: {MODELS_DIR}\n")

    for item in FILES:
        target_path = MODELS_DIR / item["target"]

        if target_path.exists():
            print(f"[SKIP] {item['target']} already exists.")
            continue

        print(f"[GET]  {item['target']}")
        if item["is_archive"]:
            archive_dir = item["archive_dir"]
            archive_path = MODELS_DIR / f"{archive_dir}.tar.bz2"
            urllib.request.urlretrieve(item["url"], archive_path, _progress)
            print("\n  Extracting...")
            with tarfile.open(archive_path, "r:bz2") as tar:
                tar.extractall(path=MODELS_DIR)
            archive_path.unlink()  # Remove .tar.bz2 after extraction
            extracted_path = MODELS_DIR / archive_dir
            extracted_path.rename(target_path)
            print("  Done.\n")
        else:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(item["url"], target_path, _progress)
            print("\n  Done.\n")


if __name__ == "__main__":
    download_and_extract()