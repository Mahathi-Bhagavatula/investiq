"""InvestIQ CLI — primary entry point for command-line usage.

Commands:
  brief <ticker>             Generate a research brief
  chat                       Continue follow-up Q&A on the last brief
  ingest <ticker>            Ingest, chunk, embed, and store data for a company
  cache-demo                 Ingest RELIANCE, TCS, HDFCBANK sequentially
  search <query>             Semantic search over ingested chunks
  trace --session <ID>       Pretty-print agent trace for a session
  eval run                    Run the evaluation harness
  eval report                  Open the latest HTML eval report
  cache stats                Show cache statistics
  cache clear                Clear cached responses
  lookup <query>             Resolve a company name or ticker
  india screener <ticker>    Show screener.in fundamentals
  india peers <ticker>       Show peer comparison
  india announcements <tkr>  Show corporate announcements
  india ar <ticker>          Download latest annual report PDF
  india news <ticker>        Show recent MoneyControl news
  india concalls <ticker>    Show earnings call transcripts
  us filings <ticker>        Show SEC filings
  us fundamentals <ticker>   Show Yahoo Finance fundamentals
  us transcripts <ticker>    Show earnings call transcripts (HuggingFace)
"""

from __future__ import annotations

import asyncio
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="investiq",
    help="Agentic investment-research copilot for Indian financial advisors.",
    no_args_is_help=True,
)

console = Console()

# ---------------------------------------------------------------------------
# Cache subcommand group
# ---------------------------------------------------------------------------

cache_app = typer.Typer(help="Manage the HTTP response cache.")
app.add_typer(cache_app, name="cache")

india_app = typer.Typer(help="Indian market data — screener.in, BSE, NSE.")
app.add_typer(india_app, name="india")

us_app = typer.Typer(help="US market data — SEC EDGAR, Yahoo Finance, transcripts.")
app.add_typer(us_app, name="us")


@cache_app.command("stats")
def cache_stats() -> None:
    """Show cache statistics: file count, total size, per-host breakdown."""
    from ingestion.cache import get_cache_stats

    stats = get_cache_stats()

    console.print("\n[bold]Cache Statistics[/bold]")
    console.print(f"  Total files: {stats['total_files']}")
    size_kb = stats["total_size_bytes"] / 1024
    console.print(f"  Total size:  {size_kb:.1f} KB")

    hosts = stats.get("hosts", {})
    if hosts:
        table = Table(title="Per-host breakdown")
        table.add_column("Host", style="cyan")
        table.add_column("Files", justify="right")
        table.add_column("Size (KB)", justify="right")

        for host, info in sorted(hosts.items()):
            table.add_row(host, str(info["files"]), f"{info['size_bytes'] / 1024:.1f}")

        console.print(table)
    else:
        console.print("  [dim]Cache is empty.[/dim]")


@cache_app.command("clear")
def cache_clear(
    host: str | None = typer.Option(None, "--host", help="Only clear cache for this host"),
) -> None:
    """Clear cached HTTP responses, optionally filtered by host."""
    from ingestion.cache import clear_cache

    deleted = clear_cache(host=host)
    if host:
        console.print(f"Cleared {deleted} cached response(s) for host: {host}")
    else:
        console.print(f"Cleared {deleted} cached response(s).")


# ---------------------------------------------------------------------------
# Lookup command
# ---------------------------------------------------------------------------


@app.command()
def lookup(
    query: str = typer.Argument(help="Company name or ticker to resolve (e.g., 'TCS', 'Reliance')"),
) -> None:
    """Resolve a company name or ticker to a canonical entity identifier."""
    from ingestion.lookup import lookup_company

    entity = asyncio.run(lookup_company(query))

    if entity is None:
        console.print(f"[yellow]No match found for:[/yellow] {query}")
        raise typer.Exit(code=1)

    table = Table(title=f"Entity: {entity.name}")
    table.add_column("Field", style="cyan")
    table.add_column("Value")

    table.add_row("Entity ID", entity.entity_id)
    table.add_row("Name", entity.name)
    table.add_row("Jurisdiction", entity.jurisdiction)
    table.add_row("Exchange", entity.primary_exchange)
    if entity.isin:
        table.add_row("ISIN", entity.isin)
    if entity.sector:
        table.add_row("Sector", entity.sector)
    if entity.alternative_tickers:
        table.add_row("Alt. Tickers", ", ".join(entity.alternative_tickers))

    console.print(table)


# ---------------------------------------------------------------------------
# India subcommands
# ---------------------------------------------------------------------------


def _resolve_entity(ticker: str) -> Any:
    """Resolve a ticker to an EntityInfo, or exit with an error."""
    from ingestion.lookup import lookup_company

    entity = asyncio.run(lookup_company(ticker))
    if entity is None:
        console.print(f"[yellow]Could not resolve ticker:[/yellow] {ticker}")
        raise typer.Exit(code=1)
    return entity


@india_app.command("screener")
def india_screener(
    ticker: str = typer.Argument(help="Indian stock ticker (e.g. RELIANCE, TCS, HDFCBANK)"),
) -> None:
    """Show screener.in fundamentals for an Indian company."""
    from ingestion.india.screener import fetch_fundamentals

    entity = _resolve_entity(ticker)
    data = asyncio.run(fetch_fundamentals(entity.entity_id))

    table = Table(title=f"Screener Fundamentals: {data.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Ticker", data.ticker)
    table.add_row("Name", data.name)
    table.add_row("Market Cap (Cr)", _fmt(data.market_cap_cr))
    table.add_row("Current Price", _fmt(data.current_price))
    table.add_row("P/E Ratio", _fmt(data.pe_ratio))
    table.add_row("Book Value", _fmt(data.book_value))
    table.add_row("Dividend Yield %", _fmt(data.dividend_yield))
    table.add_row("ROCE %", _fmt(data.roce))
    table.add_row("ROE %", _fmt(data.roe))
    table.add_row("5yr Revenue CAGR %", _fmt(data.five_yr_revenue_cagr))
    table.add_row("5yr Profit CAGR %", _fmt(data.five_yr_profit_cagr))
    table.add_row("5yr Stock CAGR %", _fmt(data.five_yr_stock_cagr))
    table.add_row("Debt/Equity", _fmt(data.debt_to_equity))
    table.add_row("Interest Coverage", _fmt(data.interest_coverage))
    table.add_row("Promoter Holding %", _fmt(data.promoter_holding_pct))
    table.add_row("Promoter Pledged %", _fmt(data.promoter_pledged_pct))

    console.print(table)

    if data.sales_5yr:
        ts_table = Table(title="5-Year Sales Trend")
        for yv in data.sales_5yr:
            ts_table.add_column(yv.year, justify="right")
        ts_table.add_row(*[_fmt(yv.value) for yv in data.sales_5yr])
        console.print(ts_table)


@india_app.command("peers")
def india_peers(
    ticker: str = typer.Argument(help="Indian stock ticker (e.g. RELIANCE, TCS, HDFCBANK)"),
) -> None:
    """Show peer comparison from screener.in."""
    from ingestion.india.screener import fetch_peers

    entity = _resolve_entity(ticker)
    peers = asyncio.run(fetch_peers(entity.entity_id))

    if not peers:
        console.print(f"[yellow]No peer data found for {ticker}[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title=f"Peer Comparison: {ticker}")
    table.add_column("Company", style="cyan")
    table.add_column("Market Cap", justify="right")
    table.add_column("P/E", justify="right")
    table.add_column("ROCE %", justify="right")
    table.add_column("Sales Growth 5yr %", justify="right")

    for p in peers:
        table.add_row(
            p.name,
            _fmt(p.market_cap),
            _fmt(p.pe),
            _fmt(p.roce),
            _fmt(p.sales_growth_5yr),
        )

    console.print(table)


@india_app.command("announcements")
def india_announcements(
    ticker: str = typer.Argument(help="Indian stock ticker (e.g. RELIANCE)"),
    days: int = typer.Option(90, "--days", help="Number of days to look back"),
) -> None:
    """Show recent corporate announcements from BSE/NSE."""
    from ingestion.india.nse_bse import fetch_recent_announcements

    entity = _resolve_entity(ticker)
    bse_code = getattr(entity, "bse_code", "")
    announcements = asyncio.run(
        fetch_recent_announcements(entity.entity_id, days=days, bse_code=bse_code)
    )

    if not announcements:
        console.print(f"[yellow]No announcements found for {ticker} (last {days} days)[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title=f"Announcements: {ticker} (last {days} days)")
    table.add_column("Date", style="cyan")
    table.add_column("Category")
    table.add_column("Headline", max_width=60)
    table.add_column("Source", style="dim")

    for a in announcements[:20]:  # limit display to 20
        table.add_row(a.date, a.category, a.headline, a.source)

    console.print(table)
    if len(announcements) > 20:
        console.print(f"  [dim]... and {len(announcements) - 20} more[/dim]")


@india_app.command("ar")
def india_ar(
    ticker: str = typer.Argument(help="Indian stock ticker (e.g. RELIANCE)"),
    year: int | None = typer.Option(None, "--year", help="Fiscal year (e.g. 2024)"),
) -> None:
    """Download the latest annual report PDF from BSE."""
    from ingestion.india.nse_bse import fetch_annual_report_pdf

    entity = _resolve_entity(ticker)
    bse_code = getattr(entity, "bse_code", "")
    if not bse_code:
        console.print(f"[yellow]No BSE code found for {ticker} — cannot fetch AR[/yellow]")
        raise typer.Exit(code=1)

    path = asyncio.run(
        fetch_annual_report_pdf(entity.entity_id, year=year, bse_code=bse_code)
    )

    if path is None:
        console.print(f"[yellow]Annual report not found for {ticker}[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"[green]Downloaded:[/green] {path}")


@india_app.command("news")
def india_news(
    ticker: str = typer.Argument(help="Indian stock ticker (e.g. RELIANCE, TCS)"),
    days: int = typer.Option(30, "--days", help="Number of days to look back"),
) -> None:
    """Show recent news from MoneyControl for an Indian company."""
    from ingestion.india.moneycontrol import fetch_recent_news

    entity = _resolve_entity(ticker)
    items = asyncio.run(fetch_recent_news(entity.entity_id, days=days))

    if not items:
        console.print(f"[yellow]No news found for {ticker}[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title=f"Recent News: {ticker}")
    table.add_column("Date", style="cyan")
    table.add_column("Title", max_width=70)
    table.add_column("Source", style="dim")

    for item in items[:15]:
        table.add_row(item.date, item.title, item.source)

    console.print(table)
    if len(items) > 15:
        console.print(f"  [dim]... and {len(items) - 15} more[/dim]")


@india_app.command("concalls")
def india_concalls(
    ticker: str = typer.Argument(help="Indian stock ticker (e.g. RELIANCE)"),
    quarters: int = typer.Option(4, "--quarters", help="Number of quarters to fetch"),
) -> None:
    """Show earnings call transcripts for an Indian company."""
    from ingestion.india.concalls import fetch_concalls

    entity = _resolve_entity(ticker)
    bse_code = getattr(entity, "bse_code", "")
    transcripts = asyncio.run(
        fetch_concalls(entity.entity_id, num_quarters=quarters, bse_code=bse_code)
    )

    if not transcripts or (len(transcripts) == 1 and not transcripts[0].available):
        console.print(
            f"[yellow]Concall transcripts unavailable for {ticker}.[/yellow]\n"
            "  Agent will use annual report management commentary as fallback."
        )
        raise typer.Exit(code=1)

    table = Table(title=f"Concall Transcripts: {ticker}")
    table.add_column("Quarter", style="cyan")
    table.add_column("Date")
    table.add_column("Source URL", max_width=60)

    for t in transcripts:
        table.add_row(t.quarter, t.date, t.source_url or "--")

    console.print(table)


# ---------------------------------------------------------------------------
# US subcommands
# ---------------------------------------------------------------------------


@us_app.command("filings")
def us_filings(
    ticker: str = typer.Argument(help="US stock ticker (e.g. AAPL, TSLA, NVDA)"),
    forms: str = typer.Option("10-K,10-Q", "--forms", help="Comma-separated form types"),
    num: int = typer.Option(4, "--num", help="Number of filings per form type"),
) -> None:
    """Show SEC EDGAR filings for a US-listed company."""
    from ingestion.us.sec_edgar import fetch_filings

    entity = _resolve_entity(ticker)
    form_list = [f.strip() for f in forms.split(",")]
    filings = asyncio.run(
        fetch_filings(entity.entity_id, form_types=form_list, num_filings=num)
    )

    if not filings:
        console.print(f"[yellow]No SEC filings found for {ticker}[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title=f"SEC Filings: {ticker}")
    table.add_column("Form", style="cyan")
    table.add_column("Date")
    table.add_column("Accession #", max_width=30)
    table.add_column("URL", max_width=50, style="dim")

    for f in filings:
        table.add_row(f.form_type, f.filing_date, f.accession_number, f.primary_doc_url or "--")

    console.print(table)


@us_app.command("fundamentals")
def us_fundamentals(
    ticker: str = typer.Argument(help="US stock ticker (e.g. AAPL, NVDA, TSLA)"),
) -> None:
    """Show Yahoo Finance fundamentals for a US-listed company."""
    from ingestion.us.yahoo_finance import fetch_fundamentals

    entity = _resolve_entity(ticker)
    data = asyncio.run(fetch_fundamentals(entity.entity_id))

    table = Table(title=f"Yahoo Finance Fundamentals: {data.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Ticker", data.ticker)
    table.add_row("Name", data.name)
    table.add_row("Market Cap", _fmt(data.market_cap))
    table.add_row("Price", _fmt(data.current_price))
    table.add_row("P/E (Trailing)", _fmt(data.pe_ratio))
    table.add_row("P/E (Forward)", _fmt(data.forward_pe))
    table.add_row("PEG Ratio", _fmt(data.peg_ratio))
    table.add_row("Price/Book", _fmt(data.price_to_book))
    table.add_row("Dividend Yield", _fmt(data.dividend_yield))
    table.add_row("EPS (Trailing)", _fmt(data.eps_trailing))
    table.add_row("EPS (Forward)", _fmt(data.eps_forward))
    table.add_row("Revenue", _fmt(data.revenue))
    table.add_row("Revenue Growth", _fmt(data.revenue_growth))
    table.add_row("Profit Margin", _fmt(data.profit_margin))
    table.add_row("Operating Margin", _fmt(data.operating_margin))
    table.add_row("ROE", _fmt(data.roe))
    table.add_row("Debt/Equity", _fmt(data.debt_to_equity))
    table.add_row("Free Cash Flow", _fmt(data.free_cash_flow))
    table.add_row("Beta", _fmt(data.beta))
    table.add_row("52-Week High", _fmt(data.fifty_two_week_high))
    table.add_row("52-Week Low", _fmt(data.fifty_two_week_low))
    table.add_row("Sector", data.sector or "--")
    table.add_row("Industry", data.industry or "--")

    console.print(table)


@us_app.command("transcripts")
def us_transcripts(
    ticker: str = typer.Argument(help="US stock ticker (e.g. AAPL, NVDA)"),
    quarters: int = typer.Option(4, "--quarters", help="Number of quarters to fetch"),
) -> None:
    """Show earnings call transcripts from HuggingFace dataset."""
    from ingestion.us.transcripts import fetch_transcripts

    entity = _resolve_entity(ticker)
    transcripts = asyncio.run(fetch_transcripts(entity.entity_id, num_quarters=quarters))

    if not transcripts:
        console.print(f"[yellow]No transcripts found for {ticker} in HF dataset[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title=f"Earnings Transcripts: {ticker}")
    table.add_column("Quarter", style="cyan")
    table.add_column("Date")
    table.add_column("Text Length", justify="right")
    table.add_column("Source", style="dim")

    for t in transcripts:
        text_len = str(len(t.full_text)) if t.full_text else "0"
        table.add_row(t.quarter, t.date, text_len, t.source)

    console.print(table)


def _fmt(value: float | None) -> str:
    """Format a numeric value for display, or show '--' if None."""
    if value is None:
        return "--"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.2f}"


# ---------------------------------------------------------------------------
# Existing commands (stubs)
# ---------------------------------------------------------------------------


@app.command()
def brief(
    ticker: str = typer.Argument(help="Company ticker or name (e.g., RELIANCE, TCS, AAPL)"),
    with_opinion: bool = typer.Option(False, "--with-opinion", help="Include directional opinion"),
) -> None:
    """Generate a structured research brief for a company."""
    typer.echo(f"Generating brief for {ticker}...")


@app.command()
def chat(
    resume_id: str | None = typer.Option(None, "--resume", help="Resume a previous conversation by ID"),
    with_opinion: bool = typer.Option(False, "--with-opinion", help="Include directional opinion in the brief"),
) -> None:
    """Interactive research REPL — generate briefs and ask follow-up questions.

    Commands:
      /new        Start a fresh conversation
      /resume ID  Resume an existing conversation
      /list       Show recent conversations
      /quit       Exit the REPL
      Ctrl+C      Interrupt current generation
    """
    asyncio.run(_chat_repl(resume_id=resume_id, with_opinion=with_opinion))


async def _chat_repl(
    resume_id: str | None = None,
    with_opinion: bool = False,
) -> None:
    """Async REPL loop using InvestIQOrchestrator."""
    from agent.runtime import (
        ErrorEvent,
        InvestIQOrchestrator,
        ResultEvent,
        SubagentEvent,
        TextEvent,
        ToolUseEvent,
    )

    orch = InvestIQOrchestrator()
    conversation_id: str | None = resume_id

    # Resume or start new
    if conversation_id:
        detail = await orch.get_conversation(conversation_id)
        if detail is None:
            console.print(f"[red]Conversation not found:[/red] {conversation_id}")
            return
        console.print(f"[dim]Resumed conversation {conversation_id}[/dim]")
        console.print(f"[dim]Entity: {detail.entity_id or '(none)'}  |  Messages: {len(detail.messages)}[/dim]")
    else:
        conversation_id = await orch.start_conversation()
        console.print(f"[dim]New conversation: {conversation_id}[/dim]")

    console.print("[dim]Type /quit to exit, /new for new conversation, /list to see history[/dim]\n")

    while True:
        try:
            user_input = console.input("[bold cyan]you>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        # REPL commands
        if user_input == "/quit":
            console.print("[dim]Goodbye.[/dim]")
            break

        if user_input == "/new":
            conversation_id = await orch.start_conversation()
            console.print(f"[dim]New conversation: {conversation_id}[/dim]")
            continue

        if user_input.startswith("/resume"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                console.print("[yellow]Usage: /resume <conversation_id>[/yellow]")
                continue
            rid = parts[1].strip()
            detail = await orch.get_conversation(rid)
            if detail is None:
                console.print(f"[red]Conversation not found:[/red] {rid}")
                continue
            conversation_id = rid
            console.print(f"[dim]Resumed {rid} ({len(detail.messages)} messages)[/dim]")
            continue

        if user_input == "/list":
            convos = await orch.list_conversations(limit=10)
            if not convos:
                console.print("[dim]No conversations yet.[/dim]")
                continue
            table = Table(title="Recent Conversations")
            table.add_column("ID", style="cyan", width=38)
            table.add_column("Entity", width=20)
            table.add_column("Updated", width=20)
            for c in convos:
                marker = " *" if c.conversation_id == conversation_id else ""
                table.add_row(c.conversation_id + marker, c.entity_id or "--", c.updated_at[:19])
            console.print(table)
            continue

        if user_input.startswith("/"):
            console.print(f"[yellow]Unknown command:[/yellow] {user_input}")
            continue

        # Send message and stream response
        console.print()
        try:
            async for event in orch.send_user_message(
                conversation_id, user_input, with_opinion=with_opinion,
            ):
                if isinstance(event, TextEvent):
                    console.print(event.text, end="", highlight=False)
                elif isinstance(event, SubagentEvent):
                    if event.status == "started":
                        console.print(f"\n[dim]  ▸ {event.agent_name} started[/dim]", highlight=False)
                    elif event.status in ("completed", "failed"):
                        style = "green" if event.status == "completed" else "red"
                        console.print(f"[dim]  ▸ {event.agent_name} [{style}]{event.status}[/{style}][/dim]", highlight=False)
                elif isinstance(event, ToolUseEvent):
                    console.print(f"[dim]  ⚙ {event.tool_name}[/dim]", highlight=False)
                elif isinstance(event, ResultEvent):
                    console.print(
                        f"\n[dim]  ── ${event.cost_usd:.4f} · {event.num_turns} turns · "
                        f"{event.duration_ms}ms ──[/dim]",
                        highlight=False,
                    )
                elif isinstance(event, ErrorEvent):
                    console.print(f"\n[red]Error: {event.message}[/red]")
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/yellow]")
        except Exception as exc:
            console.print(f"\n[red]Error: {exc}[/red]")

        console.print()  # Blank line after response


@app.command()
def ingest(
    ticker: str = typer.Argument(help="Company ticker to ingest (e.g. RELIANCE, AAPL)"),
) -> None:
    """Ingest, chunk, embed, and store data for a company."""
    from rich.live import Live
    from rich.spinner import Spinner

    from ingestion.pipeline import ingest_company

    with Live(Spinner("dots", text=f"Ingesting {ticker}..."), console=console):
        report = asyncio.run(ingest_company(query=ticker))

    if not report.entity_id:
        console.print(f"[red]Failed to resolve entity for:[/red] {ticker}")
        if report.errors:
            for err in report.errors:
                console.print(f"  [dim]{err}[/dim]")
        raise typer.Exit(code=1)

    _print_ingestion_report(report)


@app.command(name="cache-demo")
def cache_demo() -> None:
    """Ingest RELIANCE, TCS, and HDFCBANK sequentially (pre-cache demo)."""
    from rich.live import Live
    from rich.spinner import Spinner

    from ingestion.pipeline import ingest_company

    tickers = ["RELIANCE", "TCS", "HDFCBANK"]

    for ticker in tickers:
        console.print(f"\n[bold]Ingesting {ticker}...[/bold]")
        with Live(Spinner("dots", text=f"Processing {ticker}..."), console=console):
            report = asyncio.run(ingest_company(query=ticker))
        _print_ingestion_report(report)

    console.print("\n[green bold]Cache demo complete.[/green bold]")


@app.command()
def search(
    query: str = typer.Argument(help="Search query (e.g. 'promoter pledging', 'capex guidance')"),
    entity: str | None = typer.Option(None, "--entity", help="Filter by entity_id (e.g. IN-NSE:RELIANCE)"),
    source_type: str | None = typer.Option(None, "--source", help="Filter by source type (e.g. concall, news)"),
    k: int = typer.Option(8, "--k", help="Number of results to return"),
) -> None:
    """Semantic search over ingested document chunks."""
    from ingestion.embedder import embed_query
    from storage.milvus_client import MilvusChunkStore

    query_embedding = asyncio.run(embed_query(query))

    store = MilvusChunkStore()
    filters: dict[str, str] = {}
    if entity:
        filters["entity_id"] = entity
    if source_type:
        filters["source_type"] = source_type

    results = asyncio.run(store.search(query_embedding, filters=filters or None, k=k))

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title=f"Search: \"{query}\"")
    table.add_column("#", style="dim", width=3)
    table.add_column("Entity", style="cyan", width=18)
    table.add_column("Source", width=14)
    table.add_column("Section", width=25)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Text Preview", max_width=60)

    for i, hit in enumerate(results, 1):
        text = hit.get("text", "")
        preview = text[:120].replace("\n", " ") + ("..." if len(text) > 120 else "")
        table.add_row(
            str(i),
            hit.get("entity_id", ""),
            hit.get("source_type", ""),
            hit.get("section_heading", "") or "--",
            f"{hit.get('distance', 0):.3f}",
            preview,
        )

    console.print(table)


def _print_ingestion_report(report: Any) -> None:
    """Display an IngestionReport as a Rich table."""
    table = Table(title=f"Ingestion Report: {report.entity_id}")
    table.add_column("Field", style="cyan")
    table.add_column("Value")

    table.add_row("Entity ID", report.entity_id)
    table.add_row("Total Chunks", str(report.total_chunks))
    table.add_row("Started", report.started_at)
    table.add_row("Finished", report.finished_at)

    for source, count in sorted(report.chunks_per_source.items()):
        table.add_row(f"  {source}", str(count))

    if report.errors:
        table.add_row("Errors", str(len(report.errors)))
        for err in report.errors:
            table.add_row("", f"[dim]{err[:100]}[/dim]")
    else:
        table.add_row("Errors", "[green]0[/green]")

    console.print(table)


@app.command(name="mcp-test")
def mcp_test(
    tool_name: str = typer.Option("fetch_financials", "--tool", help="Tool name to test"),
    entity: str = typer.Option("IN-NSE:RELIANCE", "--entity", help="Entity ID to pass"),
) -> None:
    """Run a single MCP tool standalone and display the output as a Rich panel."""
    import json as _json

    from rich.panel import Panel
    from rich.syntax import Syntax

    from mcp_server.tools.lookup_company import lookup_company as _lc
    from mcp_server.tools.fetch_filings import fetch_filings as _ff
    from mcp_server.tools.fetch_financials import fetch_financials as _ffin
    from mcp_server.tools.fetch_peers import fetch_peers as _fp
    from mcp_server.tools.search_news import search_news as _sn
    from mcp_server.tools.fetch_management_commentary import fetch_management_commentary as _fmc
    from mcp_server.tools.fetch_india_specific import fetch_india_specific as _fis
    from mcp_server.tools.calculate_metrics import calculate_metrics as _cm
    from mcp_server.tools.search_corpus import search_corpus as _sc

    tools = {
        "lookup_company": (_lc, {"query": entity.split(":")[-1]}),
        "fetch_filings": (_ff, {"entity_id": entity, "num_quarters": 4}),
        "fetch_financials": (_ffin, {"entity_id": entity}),
        "fetch_peers": (_fp, {"entity_id": entity, "k": 5}),
        "search_news": (_sn, {"entity_id": entity, "recency_days": 30}),
        "fetch_management_commentary": (_fmc, {"entity_id": entity, "quarters": 2}),
        "fetch_india_specific": (_fis, {"entity_id": entity}),
        "calculate_metrics": (_cm, {"entity_id": entity, "metrics": ["quality_score", "leverage_score"]}),
        "search_corpus": (_sc, {"query": "revenue growth", "entity_id": entity, "source_types": None, "k": 4}),
    }

    if tool_name not in tools:
        console.print(f"[red]Unknown tool:[/red] {tool_name}")
        console.print(f"Available: {', '.join(sorted(tools.keys()))}")
        raise typer.Exit(code=1)

    sdk_tool, args = tools[tool_name]
    console.print(f"\n[bold]Running {tool_name}[/bold] with args: {args}")

    resp = asyncio.run(sdk_tool.handler(args))

    # Parse and pretty-print the response
    content = resp.get("content", [])
    is_error = resp.get("is_error", False)

    for item in content:
        if item.get("type") == "text":
            try:
                parsed = _json.loads(item["text"])
                formatted = _json.dumps(parsed, indent=2, default=str)
            except _json.JSONDecodeError:
                formatted = item["text"]

            style = "red" if is_error else "green"
            console.print(Panel(
                Syntax(formatted, "json", theme="monokai", word_wrap=True),
                title=f"[{style}]{tool_name}[/{style}]",
                border_style=style,
            ))


@app.command()
def trace(
    session: str = typer.Option(..., "--session", help="Session ID to filter trace entries"),
    limit: int = typer.Option(50, "--limit", help="Maximum number of entries to display"),
) -> None:
    """Pretty-print the agent trace JSONL for a given session with timing and cost."""
    import json as _json
    from pathlib import Path as _Path

    trace_file = _Path("data/logs/agent_trace.jsonl")
    if not trace_file.exists():
        console.print("[yellow]No trace file found at data/logs/agent_trace.jsonl[/yellow]")
        raise typer.Exit(code=1)

    entries: list[dict] = []
    with open(trace_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            if entry.get("session_id") == session:
                entries.append(entry)

    if not entries:
        console.print(f"[yellow]No trace entries found for session:[/yellow] {session}")
        raise typer.Exit(code=1)

    entries = entries[-limit:]

    table = Table(title=f"Agent Trace: {session}")
    table.add_column("Time", style="dim", width=12)
    table.add_column("Phase", width=10)
    table.add_column("Tool", style="cyan", width=28)
    table.add_column("Latency", justify="right", width=10)
    table.add_column("Cost", justify="right", width=8)
    table.add_column("Status", width=12)
    table.add_column("Detail", max_width=40)

    for entry in entries:
        ts = entry.get("timestamp", "")
        # Show only HH:MM:SS from ISO timestamp
        time_short = ts[11:19] if len(ts) >= 19 else ts

        phase = entry.get("phase", "")
        tool = entry.get("tool_name", "")
        latency = entry.get("latency_ms")
        latency_str = f"{latency:.0f}ms" if latency is not None else "--"

        # Cost columns
        cost_est = entry.get("cost_estimate_usd")
        cost_commit = entry.get("cost_committed_usd")
        if cost_commit is not None:
            cost_str = f"${cost_commit:.3f}"
        elif cost_est is not None:
            cost_str = f"~${cost_est:.3f}"
        else:
            cost_str = "--"

        # Status
        if entry.get("budget_denied"):
            status = "[red]DENIED[/red]"
        elif phase == "validation_warning":
            status = "[yellow]WARN[/yellow]"
        elif phase == "permission":
            status = entry.get("decision", "")
        elif entry.get("success") is True:
            status = "[green]OK[/green]"
        elif entry.get("success") is False:
            status = "[red]FAIL[/red]"
        else:
            status = "--"

        # Detail
        detail = ""
        if entry.get("error"):
            detail = str(entry["error"])[:40]
        elif entry.get("warning"):
            detail = str(entry["warning"])[:40]
        elif entry.get("rationale"):
            detail = str(entry["rationale"])[:40]
        elif phase == "pre":
            args = entry.get("args", {})
            detail = str(args)[:40] if args else ""

        table.add_row(time_short, phase, tool, latency_str, cost_str, status, detail)

    console.print(table)

    # Summary line
    total_cost = sum(e.get("cost_committed_usd", 0) for e in entries)
    total_calls = sum(1 for e in entries if e.get("phase") == "pre")
    failures = sum(1 for e in entries if e.get("success") is False)
    denied = sum(1 for e in entries if e.get("budget_denied"))

    console.print(
        f"\n  [bold]Summary:[/bold] {total_calls} tool calls, "
        f"${total_cost:.4f} total cost, "
        f"{failures} failures, {denied} budget denials"
    )


eval_app = typer.Typer(help="Evaluation harness — run evals and view reports.")
app.add_typer(eval_app, name="eval")


@eval_app.command("run")
def eval_run(
    only_critical: bool = typer.Option(
        False, "--only-critical", help="Only run regression-critical questions",
    ),
    parallel: int = typer.Option(
        2, "--parallel", help="Max concurrent eval questions",
    ),
    golden_set: str | None = typer.Option(
        None, "--golden-set", help="Path to golden set JSONL (default: evals/golden_set.jsonl)",
    ),
) -> None:
    """Run the evaluation harness against the golden set."""
    from pathlib import Path as _Path

    from evals.report_html import generate_html_report
    from evals.runner import run_evals

    gs_path = _Path(golden_set) if golden_set else None
    kwargs: dict[str, Any] = {
        "only_regression_critical": only_critical,
        "parallel": parallel,
    }
    if gs_path:
        kwargs["golden_set_path"] = gs_path

    report = asyncio.run(run_evals(**kwargs))

    # Also generate the HTML report
    html_path = generate_html_report(report)
    console.print(f"[green]HTML report:[/green] {html_path}")

    if report.regression_critical_failures:
        console.print(
            f"[red bold]REGRESSION FAILURES: "
            f"{', '.join(report.regression_critical_failures)}[/red bold]"
        )
        raise typer.Exit(code=1)


@eval_app.command("report")
def eval_report() -> None:
    """Open the latest HTML evaluation report in the default browser."""
    import webbrowser
    from pathlib import Path as _Path

    report_path = _Path(__file__).resolve().parent.parent / "evals" / "reports" / "latest.html"
    if not report_path.exists():
        console.print("[yellow]No report found. Run 'investiq eval run' first.[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"Opening {report_path}")
    webbrowser.open(report_path.as_uri())


if __name__ == "__main__":
    app()
