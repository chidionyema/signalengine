"""Unified CLI for Signal Engine."""

from pathlib import Path

import click
import duckdb
from rich.console import Console
from rich.table import Table

from signal_engine.config import get_settings
from signal_engine.obs.alerts import send_alert
from signal_engine.obs.leaderboard import Leaderboard
from signal_engine.scheduler.run_paper import run_paper

console = Console()


@click.group()
def cli():
    """Signal Engine: Systematic Strategy Lab & Signal Generator."""
    pass


@cli.command()
@click.option("--cash", default=10000.0, help="Initial cash for paper trading.")
def paper(cash: float) -> None:
    """Run the bar-by-bar paper trading simulation."""
    console.print(f"[bold blue]Starting Paper Trading with ${cash:,}[/bold blue]")
    result = run_paper(initial_cash=cash)

    table = Table(title="Paper Trading Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Bars Replayed", str(result["n_bars"]))
    table.add_row("Orders Filled", str(result["n_filled"]))
    table.add_row("Final Equity", f"${result['final_equity']:,.2f}")

    ret_color = "green" if result["total_return"] >= 0 else "red"
    table.add_row(
        "Total Return",
        f"[{ret_color}]{result['total_return'] * 100:+.2f}%[/{ret_color}]",
    )
    table.add_row("Max Drawdown", f"{result['max_drawdown'] * 100:.2f}%")

    console.print(table)

    if result["kill_switch_tripped"]:
        reason = result["kill_switch_reason"]
        console.print(f"[bold red]Kill Switch Tripped: {reason}[/bold red]")


@cli.command()
def daemon() -> None:
    """Start the automated operational loop."""
    from signal_engine.daemon import main as daemon_main

    daemon_main()


@cli.command()
def leaderboard() -> None:
    """Show the strategy leaderboard (Incubator rankings)."""
    settings = get_settings()
    db_path = settings.store_path / "obs.duckdb"

    lb = Leaderboard(db_path)
    rankings = lb.get_rankings()

    if rankings.is_empty():
        console.print(
            "[yellow]No incubator data found. "
            "Run paper trading to populate metrics.[/yellow]"
        )
        return

    table = Table(title="🏆 Strategy Incubator Leaderboard")
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Strategy", style="cyan")
    table.add_column("Return", justify="right")
    table.add_column("Sharpe", justify="right", style="bold magenta")
    table.add_column("MaxDD", justify="right")
    table.add_column("Days", justify="right", style="dim")

    for i, row in enumerate(rankings.to_dicts()):
        ret_color = "green" if row["Return"] >= 0 else "red"
        table.add_row(
            str(i + 1),
            row["Strategy"],
            f"[{ret_color}]{row['Return'] * 100:+.2f}%[/{ret_color}]",
            f"{row['Sharpe']:.2f}",
            f"{row['MaxDD'] * 100:.2f}%",
            str(row["Days Active"]),
        )

    console.print(table)


@cli.command()
def health() -> None:
    """Display system health and recent spend."""
    settings = get_settings()

    # 1. LLM Spend
    cache_path = settings.repo_root / settings.llm.cache_path
    if cache_path.exists():
        with duckdb.connect(str(cache_path), read_only=True) as con:
            try:
                row = con.execute("SELECT sum(usd) FROM llm_spend").fetchone()
                spend = float(row[0]) if row else 0.0
                console.print(f"Total LLM Spend: [bold green]${spend:.4f}[/bold green]")
            except Exception:
                console.print("LLM Spend: No data recorded yet.")

    # 2. Data Store Status
    store_dir = Path("data_store")
    if store_dir.exists():
        files = list(store_dir.glob("*.parquet"))
        console.print(f"Data Store: {len(files)} instruments tracked.")


@cli.command()
@click.argument("message")
def notify(message: str) -> None:
    """Send a test notification via all configured channels."""
    console.print(f"Sending alert: {message}")
    send_alert(message)


@cli.command()
def reset() -> None:
    """Reset portfolio to $10k: back up state, clear positions."""
    from signal_engine.config import get_settings
    from signal_engine.ops.reset import reset_portfolio
    settings = get_settings()
    console.print("[bold yellow]Resetting portfolio...[/bold yellow]")
    reset_portfolio(settings.store_path)
    console.print("[bold green]Portfolio reset complete.[/bold green]")


@cli.command()
def migrate_store() -> None:
    """Migrate OHLCV store to timeframe-partitioned layout."""
    from signal_engine.config import get_settings
    from signal_engine.data.store import migrate_ohlcv_partitions
    settings = get_settings()
    console.print("[bold blue]Migrating OHLCV store...[/bold blue]")
    migrate_ohlcv_partitions(settings.store_path)
    console.print("[bold green]Migration complete.[/bold green]")


if __name__ == "__main__":
    cli()
