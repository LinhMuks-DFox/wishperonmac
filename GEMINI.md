# WOM (Whisper On Mac)

## Project Overview

**WOM** (Whisper On Mac) is a robust CLI tool designed to run OpenAI's [Whisper](https://github.com/openai/whisper) ASR model on macOS Apple Silicon (M1/M2/M3) devices.

It specifically addresses the PyTorch MPS backend's lack of support for sparse tensors by dynamically patching the model at runtime (converting sparse tensors to dense), enabling hardware-accelerated transcription.

## Key Features

*   **MPS Acceleration:** Optimized for macOS GPU execution.
*   **Rich CLI Experience:** Beautiful terminal UI with progress indicators, spinners, and formatted output.
*   **Full Whisper Control:** Supports core Whisper parameters including language, task, beam size, temperature, and initial prompts.
*   **Pipx Ready:** Structured as a proper Python package for easy global installation.

## Project Structure

```
.
├── wom/                  # Main package directory
│   ├── __init__.py
│   ├── cli.py            # Entry point and TUI logic
│   └── patch.py          # Core logic for MPS sparse->dense patching
├── pyproject.toml        # Dependency and build configuration
├── README.md             # Original project readme
└── GEMINI.md             # AI Context / Documentation
```

## Installation

### Recommended (Pipx)
To install globally as a standalone tool:
```bash
pipx install .
```
Then run simply with:
```bash
wom audio.mp3
```

### Development Setup
1.  **Clone & Install Dependencies:**
    ```bash
    # Using Poetry
    poetry install
    
    # Or using pip/venv
    python3 -m venv .venv
    source .venv/bin/activate
    pip install .
    ```

## Usage

**Basic Transcription:**
```bash
wom interview.mp3
```

**Advanced Usage:**
```bash
wom audio.mp3 --model small --language zh --task translate --output result.txt
```

**Options:**
*   `audio_file`: Path to input file (required).
*   `--model`, `-m`: Model size (`tiny`, `base`, `small`, `medium`, `large`). Default: `base`.
*   `--language`, `-l`: Force language code (e.g., `en`, `zh`).
*   `--task`: `transcribe` (default) or `translate` (to English).
*   `--initial_prompt`: Provide context or style guidance.
*   `--beam_size`: Adjust beam search width (default: 5).
*   `--temperature`: Sampling temperature (default: 0).
*   `--verbose`: Show detailed Whisper logs.
*   `--no-save`: Print result to stdout only, skipping file save.

## Technical Details

*   **Entry Point:** `wom.cli:main`
*   **Patching Logic:** `wom.patch.get_converted_model` loads the standard Whisper model and iterates through named parameters/buffers, converting any `is_sparse` tensors to `to_dense()` before moving them to the MPS device.