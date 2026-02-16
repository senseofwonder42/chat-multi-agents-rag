"""Rich-powered terminal display utilities.

Provides coloured tables, status panels and progress helpers that give
operators instant visual feedback on agent orchestration activity.

Usage::

    from chat_multi_agents_rag.core.display import (
        display_agent_status_table,
        display_routing_decision,
    )
"""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def display_agent_status_table(
    active_agents: dict[str, bool],
) -> None:
    """Print a coloured table showing which agents are enabled.

    Args:
        active_agents: Mapping of agent name → enabled flag.
    """
    table = Table(
        title="🤖 Agent Status",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Agent", style="cyan", min_width=14)
    table.add_column("Status", justify="center", min_width=10)

    for name, enabled in active_agents.items():
        status = (
            "[bold green]● ON[/bold green]"
            if enabled
            else "[dim red]○ OFF[/dim red]"
        )
        table.add_row(name, status)

    console.print(table)


def display_routing_decision(
    agent_name: str,
    reasoning: str,
) -> None:
    """Show the supervisor's routing decision in a bordered panel.

    Args:
        agent_name: Name of the selected agent (or "FINISH").
        reasoning: One-line explanation produced by the supervisor.
    """
    colour = "green" if agent_name != "FINISH" else "yellow"
    console.print(
        Panel(
            f"[bold]{agent_name}[/bold]\n{reasoning}",
            title="🧠 Supervisor Decision",
            border_style=colour,
        )
    )


def display_error(title: str, detail: str) -> None:
    """Display a red error panel.

    Args:
        title: Short error headline.
        detail: Longer explanation or traceback excerpt.
    """
    console.print(
        Panel(
            detail,
            title=f"❌ {title}",
            border_style="red",
        )
    )
