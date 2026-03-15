"""
main.py — CLI Entry Point for AI Reel Generator

Usage:
  python main.py --topic "How AI replaces jobs" --style viral --duration 30
  python main.py --topic "5 Python tricks" --style educational --duration 60
  python main.py --topic "My story of failure" --style storytelling --duration 45
"""

import os
import typer
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

load_dotenv()

app = typer.Typer()
console = Console()


@app.command()
def generate(
    topic: str = typer.Option(..., "--topic", "-t", help="Reel topic"),
    style: str = typer.Option("viral", "--style", "-s", help="viral | educational | storytelling"),
    duration: int = typer.Option(30, "--duration", "-d", help="Duration in seconds (15-60)"),
    language: str = typer.Option("english", "--language", "-l", help="Language for TTS"),
    no_video: bool = typer.Option(False, "--no-video", help="Skip video download (script only)"),
):
    """🎬 Generate an AI-powered short-form video reel."""

    from graph import reel_graph
    from state import ReelState

    console.print(Panel.fit(
        f"[bold magenta]🚀 AI Reel Generator[/bold magenta]\n"
        f"Topic: [cyan]{topic}[/cyan]\n"
        f"Style: [yellow]{style}[/yellow] | Duration: [green]{duration}s[/green]",
        border_style="magenta",
    ))

    # Validate API keys
    missing = []
    if not os.getenv("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY (optional)")

    if missing:
        console.print(f"[yellow]⚠ Missing keys: {', '.join(missing)}[/yellow]")
        console.print("[dim]Copy .env.example → .env and fill in your keys[/dim]")
        if "GOOGLE_API_KEY" in missing:
            raise typer.Exit(1)

    initial_state: ReelState = {
        "topic": topic,
        "style": style,
        "duration": duration,
        "language": language,
        "research_results": [],
        "research_summary": "",
        "hook": "",
        "script": "",
        "subtitles": [],
        "caption": "",
        "hashtags": [],
        "cta": "",
        "motion_style": "",
        "video_query": "",
        "background_video_path": None,
        "voice_audio_path": None,
        "music_path": None,
        "srt_path": None,
        "output_path": None,
        "thumbnail_path": None,
        "errors": [],
        "current_step": "starting",
        "completed": False,
    }

    # Run the pipeline
    console.print("\n[bold]Running LangGraph pipeline...[/bold]\n")
    final = reel_graph.invoke(initial_state)

    # Print results
    console.print("\n")
    console.print(Panel.fit("[bold green]✅ Reel Generation Complete![/bold green]"))

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_row("[bold]Hook[/bold]",   f"[cyan]{final.get('hook', 'N/A')}[/cyan]")
    table.add_row("[bold]Script[/bold]", final.get('script', 'N/A')[:100] + "...")
    table.add_row("[bold]CTA[/bold]",    f"[yellow]{final.get('cta', 'N/A')}[/yellow]")
    table.add_row("[bold]Motion[/bold]", f"[magenta]{final.get('motion_style', 'auto')}[/magenta]")
    table.add_row("[bold]Caption[/bold]", final.get('caption', 'N/A'))
    table.add_row("[bold]Hashtags[/bold]", " ".join([f"#{h}" for h in final.get('hashtags', [])]))
    console.print(table)

    if final.get("output_path"):
        console.print(f"\n[bold green]🎬 Reel saved:[/bold green] {final['output_path']}")
    if final.get("thumbnail_path"):
        console.print(f"[bold green]🖼️  Thumbnail:[/bold green] {final['thumbnail_path']}")

    if final.get("errors"):
        console.print(f"\n[yellow]⚠ Warnings:[/yellow] {', '.join(final['errors'])}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
):
    """🌐 Start the FastAPI web server."""
    import uvicorn
    console.print(f"[bold green]Starting API server on {host}:{port}[/bold green]")
    uvicorn.run("api:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    app()
