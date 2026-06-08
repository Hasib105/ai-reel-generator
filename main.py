"""
main.py — CLI Entry Point for AI Reel Generator

Usage:
  python main.py --topic "How AI replaces jobs" --style viral --duration 30
  python main.py --topic "5 Python tricks" --style educational --duration 60
  python main.py --topic "My story of failure" --style storytelling --duration 45
  python main.py news --query "technology latest news" --duration 30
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


class SafeConsole(Console):
    """Rich console that tolerates Windows terminals without UTF-8 output."""

    def print(self, *objects, **kwargs):
        encoding = getattr(self.file, "encoding", None) or "utf-8"
        safe_objects = []
        for obj in objects:
            if isinstance(obj, str):
                safe_objects.append(obj.encode(encoding, "replace").decode(encoding))
            else:
                safe_objects.append(obj)
        super().print(*safe_objects, **kwargs)


console = SafeConsole()


@app.command()
def generate(
    topic: str = typer.Option(..., "--topic", "-t", help="Reel topic"),
    style: str = typer.Option("viral", "--style", "-s", help="viral | educational | storytelling | history"),
    duration: int = typer.Option(30, "--duration", "-d", help="Duration in seconds (15-60)"),
    language: str = typer.Option("english", "--language", "-l", help="Language for TTS"),
    renderer: str = typer.Option(os.getenv("REEL_RENDERER", "auto"), "--renderer", "-r", help="auto | hybrid | ffmpeg"),
    image_source: str = typer.Option(os.getenv("REEL_IMAGE_SOURCE", "auto"), "--image-source", help="auto | google | tavily | none"),
    image_query: str = typer.Option("", "--image-query", help="Override image search query"),
    latest_news: bool = typer.Option(False, "--latest-news", help="Auto-pick one topic from today's latest news"),
    news_query: str = typer.Option(os.getenv("LATEST_NEWS_QUERY", ""), "--news-query", help="Broad query for latest-news discovery"),
    news_country: str = typer.Option(os.getenv("LATEST_NEWS_COUNTRY", ""), "--news-country", help="Optional Tavily country filter"),
    skip_audio: bool = typer.Option(False, "--skip-audio", help="Render without narration audio"),
    no_video: bool = typer.Option(False, "--no-video", help="Skip video download (script only)"),
):
    """🎬 Generate an AI-powered short-form video reel."""

    from graph import reel_graph
    from state import create_initial_state, VALID_RENDERERS, VALID_STYLES, VALID_IMAGE_SOURCES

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

    # Validate style
    if style.lower() not in VALID_STYLES:
        console.print(f"[red]✗ Invalid style '{style}'. Must be one of: {', '.join(VALID_STYLES)}[/red]")
        raise typer.Exit(1)

    if renderer.lower() not in VALID_RENDERERS:
        console.print(f"[red]✗ Invalid renderer '{renderer}'. Must be one of: {', '.join(VALID_RENDERERS)}[/red]")
        raise typer.Exit(1)

    if image_source.lower() not in VALID_IMAGE_SOURCES:
        console.print(f"[red]✗ Invalid image source '{image_source}'. Must be one of: {', '.join(VALID_IMAGE_SOURCES)}[/red]")
        raise typer.Exit(1)

    initial_state = create_initial_state(
        topic=topic,
        style=style,
        duration=duration,
        language=language,
        renderer=renderer,
        audio_enabled=not skip_audio,
        image_source=image_source,
        image_query=image_query,
        latest_news=latest_news,
        news_query=news_query,
        news_country=news_country,
    )

    # Run the pipeline
    console.print("\n[bold]Running LangGraph pipeline...[/bold]\n")
    final = reel_graph.invoke(initial_state)

    # Print results
    console.print("\n")
    console.print(Panel.fit("[bold green]✅ Reel Generation Complete![/bold green]"))

    table = Table(show_header=False, box=None, padding=(0, 2))
    if final.get("selected_news_topic"):
        table.add_row("[bold]News Topic[/bold]", f"[cyan]{final.get('selected_news_topic')}[/cyan]")
    table.add_row("[bold]Hook[/bold]",   f"[cyan]{final.get('hook', 'N/A')}[/cyan]")
    script_text = final.get("script") or "N/A"
    table.add_row("[bold]Script[/bold]", script_text[:100] + ("..." if len(script_text) > 100 else ""))
    table.add_row("[bold]CTA[/bold]",    f"[yellow]{final.get('cta', 'N/A')}[/yellow]")
    table.add_row("[bold]Motion[/bold]", f"[magenta]{final.get('motion_style', 'auto')}[/magenta]")
    table.add_row("[bold]Renderer[/bold]", f"[green]{final.get('render_pipeline', 'unknown')}[/green]")
    table.add_row("[bold]Audio[/bold]", "embedded in video" if final.get("audio_enabled", True) else "off")
    if final.get("voice_audio_path"):
        table.add_row("[bold]Voice File[/bold]", final.get("voice_audio_path", "N/A"))
    if final.get("image_paths"):
        table.add_row("[bold]Images[/bold]", f"{len(final.get('image_paths', []))} from {final.get('image_source', 'auto')}")
    table.add_row("[bold]Caption[/bold]", final.get('caption', 'N/A'))
    table.add_row("[bold]Hashtags[/bold]", " ".join([f"#{h}" for h in final.get('hashtags', [])]))
    console.print(table)

    narration_parts = [
        final.get("hook", "").strip(),
        final.get("script", "").strip(),
        final.get("cta", "").strip(),
    ]
    narration_text = "\n\n".join(part for part in narration_parts if part)
    if narration_text:
        console.print(Panel(narration_text, title="Generated Narration Text", border_style="cyan"))

    if final.get("output_path"):
        console.print(f"\n[bold green]🎬 Reel saved:[/bold green] {final['output_path']}")
    if final.get("thumbnail_path"):
        console.print(f"[bold green]🖼️  Thumbnail:[/bold green] {final['thumbnail_path']}")

    if final.get("errors"):
        console.print(f"\n[yellow]⚠ Warnings:[/yellow] {', '.join(final['errors'])}")


@app.command()
def news(
    query: str = typer.Option(os.getenv("LATEST_NEWS_QUERY", "top latest breaking news today"), "--query", "-q", help="Broad news query; app will choose one topic"),
    country: str = typer.Option(os.getenv("LATEST_NEWS_COUNTRY", ""), "--country", "-c", help="Optional Tavily country filter"),
    duration: int = typer.Option(30, "--duration", "-d", help="Duration in seconds (15-60)"),
    language: str = typer.Option("english", "--language", "-l", help="Language for TTS"),
    renderer: str = typer.Option(os.getenv("REEL_RENDERER", "auto"), "--renderer", "-r", help="auto | hybrid | ffmpeg"),
    image_source: str = typer.Option(os.getenv("REEL_IMAGE_SOURCE", "auto"), "--image-source", help="auto | google | tavily | none"),
    skip_audio: bool = typer.Option(False, "--skip-audio", help="Render without narration audio"),
):
    """Find today's latest news, choose one topic, and generate a complete news reel."""
    from graph import reel_graph
    from state import create_initial_state, VALID_RENDERERS, VALID_IMAGE_SOURCES

    console.print(Panel.fit(
        "[bold magenta]🗞️ Latest News Reel[/bold magenta]\n"
        f"Discovery query: [cyan]{query}[/cyan]\n"
        f"Duration: [green]{duration}s[/green] | Images: [yellow]{image_source}[/yellow]",
        border_style="magenta",
    ))

    missing = []
    if not os.getenv("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.getenv("TAVILY_API_KEY") and not os.getenv("GROQ_API_KEY"):
        missing.append("TAVILY_API_KEY or GROQ_API_KEY")

    if missing:
        console.print(f"[red]✗ Missing keys: {', '.join(missing)}[/red]")
        raise typer.Exit(1)

    if renderer.lower() not in VALID_RENDERERS:
        console.print(f"[red]✗ Invalid renderer '{renderer}'. Must be one of: {', '.join(VALID_RENDERERS)}[/red]")
        raise typer.Exit(1)

    if image_source.lower() not in VALID_IMAGE_SOURCES:
        console.print(f"[red]✗ Invalid image source '{image_source}'. Must be one of: {', '.join(VALID_IMAGE_SOURCES)}[/red]")
        raise typer.Exit(1)

    initial_state = create_initial_state(
        topic=query,
        style="news",
        duration=duration,
        language=language,
        renderer=renderer,
        audio_enabled=not skip_audio,
        image_source=image_source,
        latest_news=True,
        news_query=query,
        news_country=country,
    )

    console.print("\n[bold]Running latest-news pipeline...[/bold]\n")
    final = reel_graph.invoke(initial_state)

    console.print("\n")
    console.print(Panel.fit("[bold green]✅ News Reel Complete![/bold green]"))
    console.print(f"[bold]Selected topic:[/bold] [cyan]{final.get('selected_news_topic') or final.get('topic')}[/cyan]")
    console.print(f"[bold]Hook:[/bold] {final.get('hook', 'N/A')}")
    if final.get("output_path"):
        console.print(f"\n[bold green]🎬 Reel saved:[/bold green] {final['output_path']}")
    if final.get("thumbnail_path"):
        console.print(f"[bold green]🖼️  Thumbnail:[/bold green] {final['thumbnail_path']}")
    if final.get("errors"):
        console.print(f"\n[yellow]⚠ Warnings:[/yellow] {', '.join(final['errors'])}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8501, "--port"),
):
    """Start the Streamlit web app."""
    import subprocess
    import sys

    console.print(f"[bold green]Starting Streamlit app on {host}:{port}[/bold green]")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "streamlit_app.py",
            "--server.address",
            host,
            "--server.port",
            str(port),
        ],
        check=False,
    )


if __name__ == "__main__":
    app()
