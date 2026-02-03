import argparse
import sys
import os
import warnings
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich import print as rprint
from .patch import get_converted_model
import whisper

# Suppress warnings
warnings.filterwarnings("ignore")

console = Console()

def main():
    parser = argparse.ArgumentParser(
        prog="wom",
        description="Whisper on Mac: Accelerated ASR using MPS with sparse tensor patch."
    )
    
    # Input/Output
    parser.add_argument("audio_file", help="Path to the input audio file")
    parser.add_argument("--output", "-o", help="Output file path. Defaults to <audio_filename>.txt")
    parser.add_argument("--no-save", action="store_true", help="Do not save the output to a file, just print.")
    
    # Model Configuration
    parser.add_argument("--model", "-m", default="base", 
                        choices=["tiny", "base", "small", "medium", "large"], 
                        help="Model size (default: base)")
    parser.add_argument("--device", "-d", default="mps", help="Device to use (default: mps, fallback to cpu)")
    
    # Whisper Generation Parameters
    parser.add_argument("--language", "-l", help="Language code (e.g., en, zh). Auto-detects if omitted.")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"], 
                        help="Task: 'transcribe' or 'translate' (to English).")
    parser.add_argument("--initial_prompt", help="Optional text to guide the model's style or context.")
    parser.add_argument("--temperature", type=float, default=0, help="Sampling temperature (default: 0).")
    parser.add_argument("--beam_size", type=int, default=5, help="Beam size for beam search (default: 5).")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output from Whisper.")

    args = parser.parse_args()

    # Validation
    if not os.path.exists(args.audio_file):
        console.print(f"[bold red]Error:[/bold red] Audio file '{args.audio_file}' not found.")
        sys.exit(1)

    # Header
    console.rule("[bold cyan]Whisper on Mac (MPS)[/bold cyan]")
    
    # 1. Load Model
    with console.status(f"[bold green]Loading and patching model '{args.model}' on {args.device}...", spinner="dots"):
        try:
            model = get_converted_model(args.model, device=args.device)
        except Exception as e:
            console.print(f"[bold red]Failed to load model:[/bold red] {e}")
            sys.exit(1)
    
    console.print(f"[green]✔[/green] Model [bold]{args.model}[/bold] loaded and patched successfully.")

    # 2. Transcribe
    transcribe_options = {
        "task": args.task,
        "temperature": args.temperature,
        "beam_size": args.beam_size,
        "verbose": args.verbose
    }
    if args.language:
        transcribe_options["language"] = args.language
    if args.initial_prompt:
        transcribe_options["initial_prompt"] = args.initial_prompt

    file_name = os.path.basename(args.audio_file)
    with console.status(f"[bold cyan]Transcribing '{file_name}'...[/bold cyan]", spinner="earth"):
        try:
            result = model.transcribe(args.audio_file, **transcribe_options)
        except Exception as e:
            console.print(f"[bold red]Transcription failed:[/bold red] {e}")
            sys.exit(1)

    # 3. Display Result
    text_result = result["text"].strip()
    
    if not text_result:
        console.print("[yellow]Warning: No text transcribed.[/yellow]")
    else:
        # Show a preview in a panel
        console.print(Panel(text_result, title="[bold yellow]Result[/bold yellow]", border_style="blue", expand=False))

    # 4. Save Output
    if not args.no_save:
        if args.output:
            output_path = args.output
        else:
            output_path = os.path.splitext(args.audio_file)[0] + ".txt"
        
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(text_result)
            console.print(f"[green]✔[/green] Transcription saved to [bold underline]{output_path}[/bold underline]")
        except Exception as e:
            console.print(f"[bold red]Error saving file:[/bold red] {e}")

if __name__ == "__main__":
    main()