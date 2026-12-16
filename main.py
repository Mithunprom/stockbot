"""StockBot — FastAPI entry point.

Routes:
  GET  /health            → liveness check
  GET  /signals           → latest ensemble signals for trading universe
  GET  /trades            → recent trade history with full attribution
  GET  /reports/{name}    → latest named report (risk, latency, drift, ...)
  WS   /ws/dashboard      → real-time push: signals, PnL, risk metrics
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from src.config import get_settings
from src.data.alpaca_ws import AlpacaDataStreamClient, RestBarPoller
from src.data.db import get_session_factory, init_db, prune_old_data
from src.data.news import NewsPoller
from src.data.options_flow import OptionsFlowPoller

logger = structlog.get_logger(__name__)

# Default trading universe — overridden by config/paper.yaml or config/live.yaml
_DEFAULT_UNIVERSE: list[str] = [
    # Core mega-cap tech
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "TSLA",
    # Semiconductors / storage
    "AVGO", "AMD", "MU", "SMCI", "SNDK", "WDC",
    # Financials
    "JPM", "V", "MA",
    # AI / high-momentum
    "PLTR", "ARM", "MSTR",
    # Energy
    "XOM", "CVX",
]

# ─── Module-level singletons (populated in lifespan) ──────────────────────────

_signal_loop: Any | None = None    # SignalLoop (imported lazily to avoid circular)
_signal_loop_b: Any | None = None  # SignalLoopB (Pipeline B, A/B testing)
_ab_runner: Any | None = None      # ABTestRunner (manages both pipelines)


# ─── Startup / Shutdown ────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup, clean up on shutdown."""
    global _signal_loop, _signal_loop_b, _ab_runner

    settings = get_settings()
    active = "ab" if settings.ab_test_enabled else settings.active_pipeline
    logger.info(
        "stockbot_starting",
        mode=settings.alpaca_mode,
        environment=settings.environment,
        active_pipeline=active,
        ab_test_enabled=settings.ab_test_enabled,
    )

    # Initialize DB schema (idempotent) + prune old data
    await init_db()
    await prune_old_data()
    session_factory = get_session_factory()

    # ── Trading universe (DB → config file → defaults) ────────────────────────
    # DB first: Railway's container FS is ephemeral, so the nightly screener's
    # config/universe.json write was reverted by every redeploy (universe sat
    # frozen at the 2026-05-27 snapshot for eight weeks).
    universe: list[str] = []
    try:
        from src.agents.screener_agent import load_universe_from_db
        universe = await load_universe_from_db() or []
    except Exception as exc:
        logger.warning("universe_db_load_failed", error=str(exc))
    if not universe:
        universe = _load_universe()

    # ── Phase 1: Real-time data ingest ────────────────────────────────────────
    # WebSocket streaming is optional — disabled on Railway to prevent
    # connection-limit loops that starve the HTTP event loop.
    # The signal loop uses REST-based backfill via AlpacaOrderRouter instead.
    import os as _os
    _ws_enabled = _os.environ.get("ENABLE_ALPACA_WS", "false").lower() == "true"

    from src.features.live import LiveFeatureComputer
    _live_feature_computer: LiveFeatureComputer | None = None
    stream_task = None

    async def _on_1m_bar(ticker: str, bar_time: Any) -> None:
        if _live_feature_computer is not None:
            await _live_feature_computer.on_bar(ticker, bar_time)

    async def _on_1m_bars(bars: dict) -> None:
        """Batch callback — the ONLY path that yields cross-sectional features.

        rs_1m / rs_15m / rs_vwap_dev are defined against the universe mean, so
        they exist only when the whole universe is computed together. The
        per-ticker path zero-filled rs_vwap_dev and stopped trading for seven
        sessions (see src/features/live.py).
        """
        if _live_feature_computer is not None:
            await _live_feature_computer.on_bars(bars)

    rest_bar_poller = None
    if _ws_enabled:
        alpaca_stream = AlpacaDataStreamClient(tickers=universe, feed="iex")
        alpaca_stream.on_1m_bar = _on_1m_bar
        stream_task = asyncio.create_task(
            alpaca_stream.start(), name="alpaca_data_stream"
        )
        logger.info("alpaca_stream_started", tickers=len(universe), feed="iex")
    else:
        # REST bar poller — fetches 1-min bars via Alpaca REST every minute
        # and triggers LiveFeatureComputer, replacing the WebSocket feed
        rest_bar_poller = RestBarPoller(
            tickers=universe,
            on_bar_callback=_on_1m_bar,
            poll_interval=60,
            on_bars_callback=_on_1m_bars,
        )
        stream_task = asyncio.create_task(
            rest_bar_poller.start(), name="rest_bar_poller"
        )
        logger.info("rest_bar_poller_started", tickers=len(universe))

    options_poller = OptionsFlowPoller(universe=universe, poll_interval_seconds=300)
    options_task = asyncio.create_task(
        options_poller.start(), name="options_flow_poller"
    )

    news_poller = NewsPoller(universe=set(universe))
    news_task = asyncio.create_task(news_poller.start(), name="news_poller")

    # ── Download ML checkpoints + FFSA report from S3 FIRST ─────────────────
    # Must happen before loading FFSA features so Railway gets the latest report
    await _download_models_from_s3()

    # ── Phase 3: Load FFSA feature list ──────────────────────────────────────
    feature_cols: list[str] = _load_ffsa_features()
    logger.info("ffsa_features_loaded", n_features=len(feature_cols))

    # Activate live feature computer now that feature_cols are known
    _live_feature_computer = LiveFeatureComputer(feature_cols)
    logger.info("live_feature_computer_ready")

    # ── Phase 3+5: Load ML models ─────────────────────────────────────────────
    from src.models.ensemble import EnsembleEngine, EnsembleWeights

    ensemble = EnsembleEngine()
    try:
        await ensemble.load()
        logger.info("ensemble_models_loaded")
    except Exception as exc:
        logger.warning("ensemble_load_partial", error=str(exc))

    # ── Phase 5: Execution stack ──────────────────────────────────────────────
    from src.execution.alpaca import AlpacaOrderRouter
    from src.execution.position_manager import PositionManager
    from src.risk.circuit_breakers import CircuitBreakers

    circuit_breakers = CircuitBreakers(pipeline_id="pipeline_a")

    # Sync initial portfolio value from broker
    alpaca_router = AlpacaOrderRouter(circuit_breakers)
    initial_portfolio = 100_000.0
    try:
        account = await alpaca_router.get_account()
        initial_portfolio = account.get("portfolio_value", 100_000.0)
        logger.info("portfolio_synced", value=initial_portfolio)
    except Exception as exc:
        logger.warning("portfolio_sync_failed_using_default", error=str(exc))

    pos_manager = PositionManager(initial_portfolio=initial_portfolio, universe=universe)

    # Sync existing broker positions into pos_manager BEFORE signal loop starts.
    # Without this, if the broker already has open positions from a previous session,
    # the signal loop would see "no position" and double-buy on the first tick.
    try:
        # Seed ownership from the ledger first — sync drops any broker position
        # whose ticker the screener rotated out of the universe, and a dropped
        # position is never exit-checked (it iterates _positions). This runs
        # before the loop's own refresh so the very first sync is already safe.
        try:
            from sqlalchemy import select as _sel

            from src.data.db import Trade as _T
            async with session_factory() as _s:
                _owned = (await _s.execute(
                    _sel(_T.ticker).where(
                        _T.exit_time.is_(None), _T.pipeline_id == "pipeline_a"
                    )
                )).scalars().all()
            pos_manager.set_owned_tickers({t.upper() for t in _owned})
        except Exception as exc:
            logger.warning("startup_owned_tickers_failed", error=str(exc))

        await pos_manager.sync_from_broker(alpaca_router)
        logger.info(
            "startup_positions_synced",
            count=len(pos_manager._positions),
            heat=round(pos_manager.portfolio_heat, 3),
            owned_outside_universe=sorted(
                pos_manager._owned_tickers - pos_manager._universe
            ) or None,
        )
    except Exception as exc:
        logger.warning("startup_position_sync_failed", error=str(exc))

    # ── Close stale crypto positions ──────────────────────────────────────────
    # LightGBM is equity-only; crypto positions were entered on noise signals.
    # Liquidate them on startup to stop the stop-loss churn bleeding.
    _CRYPTO_SYMBOLS = {"BTC/USD", "ETH/USD", "SOL/USD", "BTCUSD", "ETHUSD", "SOLUSD"}
    try:
        broker_positions = await alpaca_router.get_positions()
        for bp in broker_positions:
            if bp["ticker"] in _CRYPTO_SYMBOLS or bp["ticker"].replace("/", "") + "USD" in _CRYPTO_SYMBOLS:
                from src.execution.alpaca import OrderRequest as _OR
                _qty = float(bp["qty"])
                if _qty > 0:
                    logger.info("closing_stale_crypto", ticker=bp["ticker"], qty=_qty)
                    await alpaca_router.submit_order(_OR(
                        ticker=bp["ticker"],
                        side="sell",
                        qty=_qty,
                        limit_price=None,  # market order for immediate fill
                        reason="startup: closing stale crypto position (equity-only model)",
                    ))
    except Exception as exc:
        logger.warning("crypto_liquidation_failed", error=str(exc))

    # ── Phase 5: Signal loop ──────────────────────────────────────────────────
    from src.agents.signal_loop import SignalLoop

    use_pipeline_b = settings.active_pipeline == "b" and not settings.ab_test_enabled

    if not use_pipeline_b:
        # Pipeline A (ML-based) — always created for A/B mode or standalone A
        _signal_loop = SignalLoop(
            universe=universe,
            ensemble=ensemble,
            alpaca=alpaca_router,
            circuit_breakers=circuit_breakers,
            pos_manager=pos_manager,
            session_factory=session_factory,
            feature_cols=feature_cols,
            broadcast_fn=broadcast_dashboard,
            pipeline_id="pipeline_a",
        )

    # ── A/B Testing OR Pipeline B standalone ─────────────────────────────────
    signal_task_b = None
    if settings.ab_test_enabled or use_pipeline_b:
        from src.agents.signal_loop_b import SignalLoopB
        from src.data.fundamentals import FundamentalsCache
        from src.data.market_regime import MarketRegimeMonitor
        from src.data.social_stocktwits import StockTwitsFeed
        from src.models.pipeline_b import PipelineBEngine

        if settings.ab_test_enabled:
            from src.agents.ab_runner import ABTestRunner
            # Split capital between Pipeline A and Pipeline B
            split = settings.ab_capital_split
            capital_a = initial_portfolio * split
            capital_b = initial_portfolio * (1.0 - split)
            pos_manager._portfolio_value = capital_a
            pos_manager._peak_value = capital_a
        else:
            # Pipeline B standalone — gets full capital
            capital_b = initial_portfolio

        # Pipeline B manages positions purely in-memory (no broker sync)
        # when in A/B mode. In standalone mode, it syncs from the broker.
        pos_manager_b = PositionManager(
            initial_portfolio=capital_b,
            broker_sync_enabled=use_pipeline_b,  # sync when B is standalone
            universe=universe,
        )

        if use_pipeline_b:
            # Sync existing broker positions into Pipeline B's pos_manager
            try:
                await pos_manager_b.sync_from_broker(alpaca_router)
                logger.info(
                    "pipeline_b_positions_synced",
                    count=len(pos_manager_b._positions),
                    heat=round(pos_manager_b.portfolio_heat, 3),
                )
            except Exception as exc:
                logger.warning("pipeline_b_position_sync_failed", error=str(exc))

        # Separate circuit breakers for Pipeline B so one pipeline's
        # losses don't halt the other.
        circuit_breakers_b = CircuitBreakers(pipeline_id="pipeline_b")

        # Data sources for Pipeline B
        fundamentals_cache = FundamentalsCache(universe=universe)
        market_regime_monitor = MarketRegimeMonitor(session_factory=session_factory)
        social_feed = StockTwitsFeed(universe=universe)

        # Pre-populate caches BEFORE signal loops start.
        # Without this, Pipeline B's first ticks get 0.0 for fundamentals
        # (25% of signal weight) because the background poller hasn't fetched yet.
        try:
            await fundamentals_cache.fetch_universe()
            logger.info("fundamentals_cache_prefetched", n_tickers=len(universe))
        except Exception as exc:
            logger.warning("fundamentals_prefetch_failed", error=str(exc))

        try:
            await market_regime_monitor.poll_once()
            logger.info("market_regime_prefetched")
        except Exception as exc:
            logger.warning("regime_prefetch_failed", error=str(exc))

        # Start background pollers for ongoing updates
        fundamentals_task = asyncio.create_task(
            fundamentals_cache.start(), name="fundamentals_cache"
        )
        regime_task = asyncio.create_task(
            market_regime_monitor.start(), name="market_regime_monitor"
        )
        stocktwits_task = asyncio.create_task(
            social_feed.start(), name="stocktwits_feed"
        )

        # Build Pipeline B engine
        sentiment_scorer = ensemble._sentiment if hasattr(ensemble, '_sentiment') else None
        pipeline_b_engine = PipelineBEngine(
            fundamentals_cache=fundamentals_cache,
            market_regime=market_regime_monitor,
            social_feed=social_feed,
            sentiment_scorer=sentiment_scorer,
        )
        await pipeline_b_engine.load()

        # Build Pipeline B signal loop
        _signal_loop_b = SignalLoopB(
            universe=universe,
            ensemble=ensemble,          # passed to parent __init__ (not used in _tick)
            pipeline_b=pipeline_b_engine,
            alpaca=alpaca_router,
            circuit_breakers=circuit_breakers_b,
            pos_manager=pos_manager_b,
            session_factory=session_factory,
            feature_cols=feature_cols,
            broadcast_fn=broadcast_dashboard,
            pipeline_id="pipeline_b",
        )

        if settings.ab_test_enabled:
            # Create and start A/B runner (manages both pipelines)
            _ab_runner = ABTestRunner(
                signal_loop_a=_signal_loop,
                signal_loop_b=_signal_loop_b,
                pos_manager_a=pos_manager,
                pos_manager_b=pos_manager_b,
                circuit_breakers_a=circuit_breakers,
                circuit_breakers_b=circuit_breakers_b,
            )
            await _ab_runner.start()
            logger.info(
                "ab_test_started",
                capital_a=round(capital_a, 2),
                capital_b=round(capital_b, 2),
            )
        else:
            # Pipeline B standalone — use it as the primary signal loop
            _signal_loop = _signal_loop_b
            signal_task = asyncio.create_task(
                _signal_loop_b.start(), name="signal_loop_b"
            )
            logger.info("pipeline_b_standalone_started", capital=round(capital_b, 2))
    else:
        signal_task = asyncio.create_task(
            _signal_loop.start(), name="signal_loop"
        )
        logger.info("signal_loop_started")

    # ── Signal loop watchdog ──────────────────────────────────────────────────
    # The Pipeline A task died silently on 2026-05-14 and nothing traded for
    # 8 days. Restart the loop if its task ever finishes unexpectedly.
    watchdog_task = None
    if not settings.ab_test_enabled:
        async def _signal_loop_watchdog() -> None:
            nonlocal signal_task
            while True:
                await asyncio.sleep(300)
                if signal_task.done():
                    err: str = ""
                    if not signal_task.cancelled():
                        try:
                            exc = signal_task.exception()
                            err = str(exc) if exc else "completed without error"
                        except Exception:
                            err = "unknown"
                    logger.critical("signal_loop_task_died_restarting", error=err)
                    _signal_loop._stopped = False
                    signal_task = asyncio.create_task(
                        _signal_loop.start(), name="signal_loop_restarted"
                    )

        watchdog_task = asyncio.create_task(
            _signal_loop_watchdog(), name="signal_loop_watchdog"
        )

    # ── Phase 6: Sub-agent scheduler ─────────────────────────────────────────
    from src.agents.critique_agent import CritiqueAgent
    from src.agents.drift_agent import DriftAgent
    from src.agents.forecast_agent import ForecastEmailAgent
    from src.agents.latency_agent import LatencyAgent
    from src.agents.live_ic_tracker import LiveICTracker
    from src.agents.profit_agent import ProfitAgent
    from src.agents.quant_research_agent import QuantResearchAgent
    from src.agents.retrain_agent import RetrainAgent
    from src.agents.risk_agent import RiskAgent
    from src.agents.screener_agent import ScreenerAgent
    from src.agents.scheduler import create_scheduler

    risk_agent = RiskAgent(circuit_breakers, pos_manager, alpaca_router)
    latency_agent = LatencyAgent()
    screener_agent = ScreenerAgent(signal_loop=_signal_loop)
    critique_agent = CritiqueAgent(session_factory=session_factory)
    retrain_agent = RetrainAgent(
        ensemble=ensemble,
        session_factory=session_factory,
        universe=universe,
    )
    quant_research_agent = QuantResearchAgent(
        signal_loop=_signal_loop,
        retrain_agent=retrain_agent,
    )
    live_ic_tracker = LiveICTracker(session_factory=session_factory)
    profit_agent = ProfitAgent(live_ic_tracker=live_ic_tracker, ensemble=ensemble)
    drift_agent = DriftAgent(lookback_days=7, live_ic_tracker=live_ic_tracker)
    forecast_agent = ForecastEmailAgent()
    from src.agents.watchdog_agent import WatchdogAgent
    watchdog_agent = WatchdogAgent(
        signal_loop=_signal_loop,
        pos_manager=pos_manager,
        circuit_breakers=circuit_breakers,
    )
    from src.agents.integrity_agent import IntegrityAgent
    integrity_agent = IntegrityAgent(
        session_factory=session_factory,
        signal_loop=_signal_loop,
        alpaca=alpaca_router,
    )
    from src.agents.news_risk_agent import NewsRiskAgent
    news_risk_agent = NewsRiskAgent()
    _signal_loop.set_ic_tracker(live_ic_tracker)
    # Store globally so API endpoints can trigger it manually
    app.state.quant_research_agent = quant_research_agent
    app.state.live_ic_tracker = live_ic_tracker
    app.state.drift_agent = drift_agent
    app.state.forecast_agent = forecast_agent
    app.state.watchdog_agent = watchdog_agent
    app.state.integrity_agent = integrity_agent
    app.state.news_risk_agent = news_risk_agent
    app.state.ensemble = ensemble
    app.state.screener_agent = screener_agent

    scheduler = create_scheduler(
        risk_agent=risk_agent,
        latency_agent=latency_agent,
        profit_agent=profit_agent,
        screener_agent=screener_agent,
        critique_agent=critique_agent,
        retrain_agent=retrain_agent,
        quant_research_agent=quant_research_agent,
        drift_agent=drift_agent,
        live_ic_tracker=live_ic_tracker,
        forecast_agent=forecast_agent,
        watchdog_agent=watchdog_agent,
        integrity_agent=integrity_agent,
        news_risk_agent=news_risk_agent,
        mode=settings.alpaca_mode,
    )
    scheduler.start()
    logger.info("scheduler_started", jobs=len(scheduler.get_jobs()))

    # ── Immediate first-run for all sub-agents (populate reports at startup) ──
    # Scheduled jobs only fire at their next cron slot (e.g. 4:30pm).
    # By running each agent once now, reports/risk/live.json and
    # reports/latency/YYYY-MM-DD.json are populated right away so the
    # /status endpoint returns real data from the very first request.
    async def _run_startup_agents() -> None:
        # Small delay to let broker connection settle
        await asyncio.sleep(10)
        logger.info("startup_agents_running")
        # Run screener first so universe is fresh from the very first tick
        try:
            await screener_agent.run()
            logger.info("startup_screener_agent_done")
        except Exception as exc:
            logger.warning("startup_screener_failed", error=str(exc))
        try:
            await risk_agent.run()
            logger.info("startup_risk_agent_done")
        except Exception as exc:
            logger.warning("startup_risk_agent_failed", error=str(exc))
        try:
            await latency_agent.run()
            logger.info("startup_latency_agent_done")
        except Exception as exc:
            logger.warning("startup_latency_agent_failed", error=str(exc))
        if profit_agent is not None:
            try:
                await profit_agent.run(mode=settings.alpaca_mode)
                logger.info("startup_profit_agent_done")
            except Exception as exc:
                logger.warning("startup_profit_agent_failed", error=str(exc))
        # Live IC Tracker: fill any unfilled predictions from previous session
        try:
            await live_ic_tracker.fill_actual_returns()
            logger.info("startup_ic_tracker_fill_done")
        except Exception as exc:
            logger.warning("startup_ic_tracker_fill_failed", error=str(exc))
        # Drift Agent: run initial drift check
        try:
            await drift_agent.run()
            logger.info("startup_drift_agent_done")
        except Exception as exc:
            logger.warning("startup_drift_agent_failed", error=str(exc))

    asyncio.create_task(_run_startup_agents(), name="startup_agents")
    logger.info("startup_agents_task_created")

    logger.info("stockbot_ready", universe_size=len(universe))
    yield

    # ── Graceful shutdown ─────────────────────────────────────────────────────
    logger.info("stockbot_shutting_down")
    scheduler.shutdown(wait=False)
    if _ab_runner is not None:
        await _ab_runner.stop()
    elif _signal_loop:
        await _signal_loop.stop()
    if _ws_enabled:
        await alpaca_stream.stop()
    elif rest_bar_poller is not None:
        await rest_bar_poller.stop()
    await options_poller.stop()
    await news_poller.stop()
    shutdown_tasks = [stream_task, options_task, news_task]
    if not settings.ab_test_enabled:
        shutdown_tasks.append(watchdog_task)
        shutdown_tasks.append(signal_task)
    if settings.ab_test_enabled or use_pipeline_b:
        shutdown_tasks.extend([t for t in [
            locals().get("fundamentals_task"),
            locals().get("regime_task"),
            locals().get("stocktwits_task"),
        ] if t is not None])
    for task in shutdown_tasks:
        if task is not None:
            task.cancel()
        try:
            await task
        except (asyncio.CancelledError, TypeError):
            pass


# ─── FFSA feature loader ──────────────────────────────────────────────────────


async def _download_models_from_s3() -> None:
    """Download ML model checkpoints from S3 at startup.

    Only downloads if the file doesn't already exist locally (idempotent).
    Requires AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_S3_BUCKET env vars.
    Silently skips if boto3 is not installed or credentials are missing.
    """
    import os

    bucket = os.environ.get("AWS_S3_BUCKET")
    if not bucket:
        logger.info("s3_download_skipped_no_bucket")
        return

    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        logger.warning("s3_download_skipped_boto3_not_installed")
        return

    # Download all model files from S3 prefixes.
    # Lists objects under each prefix and downloads the latest (alphabetically last).
    prefixes = ["lgbm/", "transformer/", "tcn/", "rl_agent/", "drift/"]
    local_dirs = {
        "lgbm/": Path("models/lgbm"),
        "transformer/": Path("models/transformer"),
        "tcn/": Path("models/tcn"),
        "rl_agent/": Path("models/rl_agent"),
        "drift/": Path("reports/drift"),
    }

    loop = asyncio.get_event_loop()

    def _download() -> None:
        s3 = boto3.client("s3")
        for prefix in prefixes:
            try:
                response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
                objects = response.get("Contents", [])
                if not objects:
                    logger.info("s3_no_objects", prefix=prefix)
                    continue
                for obj in objects:
                    s3_key = obj["Key"]
                    filename = s3_key.split("/")[-1]
                    if not filename:
                        continue
                    local_path = local_dirs[prefix] / filename
                    if local_path.exists():
                        logger.info("s3_model_already_present", path=str(local_path))
                        continue
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        logger.info("s3_downloading", bucket=bucket, key=s3_key)
                        s3.download_file(bucket, s3_key, str(local_path))
                        logger.info("s3_download_complete", path=str(local_path), size=local_path.stat().st_size)
                    except (BotoCoreError, ClientError) as exc:
                        logger.error("s3_download_failed", key=s3_key, error=str(exc))
            except (BotoCoreError, ClientError) as exc:
                logger.error("s3_list_failed", prefix=prefix, error=str(exc))

    await loop.run_in_executor(None, _download)


async def upload_models_to_s3() -> dict[str, str]:
    """Upload current model checkpoints to S3 for backup.

    Call manually or from a scheduled job. Returns a dict of
    {s3_key: status} for each file.
    """
    import os

    bucket = os.environ.get("AWS_S3_BUCKET")
    if not bucket:
        return {"error": "AWS_S3_BUCKET not set"}

    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        return {"error": "boto3 not installed"}

    # Dynamically find best model checkpoints to upload
    upload_files: dict[Path, str] = {}

    def _best_by_sharpe(pattern_dir: Path, glob: str) -> Path | None:
        """Find checkpoint with highest Sharpe value in filename."""
        files = list(pattern_dir.glob(glob))
        if not files:
            return None
        return max(files, key=lambda p: float(p.stem.split("sharpe_")[1]))

    def _best_by_ic(pattern_dir: Path, glob: str) -> Path | None:
        """Find LightGBM checkpoint with highest IC in filename."""
        files = list(pattern_dir.glob(glob))
        if not files:
            return None
        return max(files, key=lambda p: float(p.stem.split("ic_")[1]))

    # LightGBM: best IC checkpoint (.pkl and .json)
    best_pkl = _best_by_ic(Path("models/lgbm"), "lgbm_ic_*.pkl")
    if best_pkl:
        upload_files[best_pkl] = f"lgbm/{best_pkl.name}"
        json_path = best_pkl.with_suffix(".json")
        if json_path.exists():
            upload_files[json_path] = f"lgbm/{json_path.name}"

    # Transformer: best Sharpe checkpoint
    best_t = _best_by_sharpe(Path("models/transformer"), "step_*_sharpe_*.pt")
    if best_t:
        upload_files[best_t] = f"transformer/{best_t.name}"

    # TCN: best Sharpe checkpoint
    best_tcn = _best_by_sharpe(Path("models/tcn"), "step_*_sharpe_*.pt")
    if best_tcn:
        upload_files[best_tcn] = f"tcn/{best_tcn.name}"

    # RL agent
    rl_path = Path("models/rl_agent/best_sizing_ppo.zip")
    if rl_path.exists():
        upload_files[rl_path] = "rl_agent/best_sizing_ppo.zip"

    # FFSA report
    ffsa_files = sorted(Path("reports/drift").glob("ffsa_*.json"), reverse=True)
    if ffsa_files:
        upload_files[ffsa_files[0]] = f"drift/{ffsa_files[0].name}"

    s3 = boto3.client("s3")
    results: dict[str, str] = {}
    for local_path, s3_key in upload_files.items():
        if not local_path.exists():
            results[s3_key] = "skipped (not found)"
            continue
        try:
            s3.upload_file(str(local_path), bucket, s3_key)
            results[s3_key] = f"uploaded ({local_path.stat().st_size} bytes)"
            logger.info("s3_upload_complete", bucket=bucket, key=s3_key)
        except (BotoCoreError, ClientError) as exc:
            results[s3_key] = f"failed: {exc}"
            logger.error("s3_upload_failed", key=s3_key, error=str(exc))

    return results


def _load_universe() -> list[str]:
    """Load trading universe.

    Priority:
      1. config/universe.json  — written nightly by ScreenerAgent
      2. _DEFAULT_UNIVERSE     — hardcoded fallback (first run / no screener yet)
    """
    universe_file = Path("config/universe.json")
    if universe_file.exists():
        with open(universe_file) as f:
            data = json.load(f)
        symbols = data.get("symbols", [])
        if symbols:
            logger.info(
                "universe_loaded_from_screener",
                count=len(symbols),
                updated_at=data.get("updated_at", "unknown"),
            )
            return symbols
    logger.info("universe_using_default", count=len(_DEFAULT_UNIVERSE))
    return _DEFAULT_UNIVERSE


def _load_ffsa_features() -> list[str]:
    """Load top FFSA feature names from the most recent drift report.

    Search order:
      1. reports/drift/ffsa_*.json  (runtime-generated, most up-to-date)
      2. config/ffsa_features.json  (committed fallback for Railway / fresh deploys)
    """
    ffsa_files = sorted(Path("reports/drift").glob("ffsa_*.json"), reverse=True)
    if ffsa_files:
        source = ffsa_files[0]
        logger.info("ffsa_report_found", file=str(source))
    else:
        # Fallback: committed copy shipped with the repo
        source = Path("config/ffsa_features.json")
        if source.exists():
            logger.info("ffsa_report_using_committed_fallback", file=str(source))
        else:
            logger.warning("ffsa_report_not_found_using_empty_list")
            return []

    with open(source) as f:
        data = json.load(f)
    features = data.get("selected_features", [])
    logger.info("ffsa_features_loaded_detail", n=len(features), source=str(source))
    return features


# ─── App ──────────────────────────────────────────────────────────────────────

# Single source of truth for the deployed version. The dashboard's deploy-drift
# card and .github/workflows/watchdog.yml both parse the APP_VERSION line from
# GitHub raw / checkout — keep the exact format `APP_VERSION = "x.y.z"`.
# v0.3.6 — watchdog agent + dashboard + external monitor. Entry/exit LOGIC
# frozen; measurement clock continues from v0.3.5.
#
# v0.7.0 — train/serve skew fix + feature pipeline v2 + retrained model, with
# the correlation guards and exit calibration that bound the damage when
# selection goes wrong. This CHANGES WHAT THE BOT BUYS: live entries were
# landing at the ~46th percentile of the model's own ranking because the live
# feature path could not reproduce the training path. The M2 measurement clock
# RESETS here — no statistic from the v0.6.x window carries forward.
#
# v0.7.1 — entry-rank monitor. Diagnostics only, no behaviour change: logs where
# each filled entry sat in the model's own cross-section and surfaces a rolling
# mean at /diagnostics.entry_rank_mean. Healthy >= 85; the v0.6.x window sat
# near 46 and nothing reported it.
# v0.9.1 — the Kelly governor stops seeding itself from overnight carries. Six
# positions stranded on 2026-09-30 closed on 2026-10-02 for +$3,916; the
# integrity agent's post-repair re-seed turned that into kelly_fraction=+0.4544
# (mode `normal`). The same 10-day window without the carries is n=12, PF 0.89,
# f=-0.0467 (mode `probation`). SIZING CHANGES ON DEPLOY — smaller, probe-gated
# entries. No change to entry/exit logic and no statistic resets.
# v0.9.2 — two risk controls that were decorative start working.
#   * The watchdog was force-selling every position at 90 bars: its zombie check
#     used SIZING_MAX_HOLD_BARS (30) while prod's ladder holds 390. 14 of 18
#     exits Oct 1–7 were the repair path, not the ladder. Threshold now tracks
#     `_effective_hold_bars()`, and force-exits are booked as
#     `watchdog_force_exit` instead of leaving no record.
#   * The per-ticker IC gate had never armed: TICKER_IC_MIN_N=300 against a
#     7-day window over a table pruned at 7 days. Retention 7 → 120 days.
# EXIT TIMING CHANGES ON DEPLOY — positions will run the full session instead of
# being killed at ~90 minutes. Entry/exit LOGIC and all thresholds unchanged.
# Residual: `session_close` is still bar-counted, so a stalled bar feed can
# carry a position overnight. Wall-clock backstop still owed.
# v0.9.3 — LightGBM carries the signal alone. Owner decision 2026-10-07:
# weights 0.60/0.10/0.10/0.20 → 1.0/0/0/0. Transformer and TCN were measured at
# live IC ~0.001; sentiment was never measured. Set as DEFAULTS, not a staged
# proposal, so the decision survives a redeploy. Sentiment inference is now
# skipped at zero weight — it used to run unconditionally and be multiplied by
# 0.0, so the metered FinBERT calls were being paid for either way.
# WHAT CHANGES: candidate RANKING (sorted on |ensemble_signal|, which decides
# which ticker gets the single daily probation probe). Entry gates read
# lgbm_pred_return/lgbm_dir_prob directly and are UNCHANGED — no threshold
# moves. Not backtested as a ranking change; paper is the measurement.
# v0.9.4 — wall-clock session backstop. Nothing carries overnight, enforced by
# the clock instead of a bar counter. `_effective_hold_bars()` promised this but
# counted BARS: at a 390-bar cap a position entered at 09:40 can only reach ~380
# before the close, so it necessarily survived into the next session. SWKS
# proved it 2026-10-09 (Fri 09:40 → Mon 09:42, across a weekend gap). Positions
# now flatten at 15:55 ET, and an already-carried position closes on the next
# tick. H5 keeps its extension attempt first (inert at MAX_HOLD_EXTENSIONS=0).
# v0.9.5 — the outcome-fill job was DEAD, not slow. Measured 2026-10-14: three
# consecutive runs returned filled=0, errors=0. `.limit(500)` with no ORDER BY
# re-selected the same unfillable rows forever, so the whole budget went to rows
# that can never fill and new predictions were never measured. This is why live
# IC read -0.024 vs backtest +0.173 — a FROZEN set, not a sample of the model.
# Fixes: newest-first ordering, retirement of rows past 24h with no bars
# (filled_at stamped, outcome left NULL so no IC query sees them), batch
# 500 -> 1200, and a warning when a full batch yields nothing. Root cause of the
# missing bars is upstream (ENABLE_ALPACA_WS=false) and NOT fixed here.
# v0.9.6 — EMAIL_ALERTS_ENABLED master kill switch for all outbound email
# (owner request). Gated in all five senders: watchdog, circuit breakers,
# integrity, news-risk, forecast. Breakers still fire and still require a manual
# resume — only the notification is suppressed. Also records WHY the volume
# spiked: the watchdog's 4h dedupe is in-memory, so six deploys in two days kept
# re-sending identical alerts.
# v0.9.7 — two fixes for the resume-at-full-size failure, which has now
# happened twice. Kelly's window drains, `_kelly_mode()` returns "inactive",
# and `inactive` applied NO throttle: the bot opened all 6 slots at full size on
# the day it had the least information about its own edge. 2026-10-16 that cost
# $2,147.89; 2026-10-26 the same pattern (6 entries, ~$76k notional) returned
# +$36.78 — same unmanaged risk, different coin flip.
#   * Resume ramp: while `inactive`, daily entries cap at max(1, n//2) bounded
#     by SIZING_MAX_TRADES_PER_DAY, AND notional caps to KELLY_PROBATION_NOTIONAL.
#     At n=8 that is ~$4.8k deployed instead of ~$76k. Reaches a measurable
#     sample in 7 sessions, inside the 10-day window, so it cannot deadlock.
#   * Zero-weight inference skip: Transformer and TCN no longer run at weight 0,
#     clearing the transformer_inference p95=347ms latency escalation against a
#     200ms threshold. ensemble_signal is bit-identical.
# The hard block is UNCHANGED and still takes precedence. CLAUDE.md: "the bot
# should earn the right to larger positions through demonstrated performance,
# not assume them" — `inactive` was assuming them.
# v0.9.8 — probe size becomes a portfolio FRACTION and the size ramp becomes
# continuous. Owner question on 2026-10-28: why was a $99k account buying $1,200
# of AMD? Two real defects behind it. (1) KELLY_PROBATION_NOTIONAL was a
# hardcoded $1,200 — 1.2% at $99k but 0.6% at $200k and 6% at $20k, a budget
# whose meaning drifted with account size. Now 1.25% of portfolio with a $600
# floor, which reproduces ~$1,238 at the current size. (2) Leaving `inactive`
# was a 10x cliff: the 2026-10-28 session took four entries at ~$1,200 then
# $3,949 and $6,045 once the sample crossed KELLY_MIN_TRADES mid-session. Size
# now scales 1.25% -> 11.4% as n goes 0 -> 10, matching the entry-COUNT ramp
# that already existed. `probation` stays flat (it HAS a sample and that sample
# says non-positive). Bounded above by the per-slot notional, so it can only
# ever subtract.
# v0.9.9 — two risk controls that reported protection they were not providing.
#   * max_drawdown measured its peak from a THREE-MONTH broker-history window.
#     A high-water mark is all-time by definition, so the real peak
#     ($108,588.50, 2026-04-03) aged out and the breaker ran on ~$104,278 —
#     reporting 7.33% against an 8% limit while the true drawdown was 11.01%.
#     Window is now 1A. ON DEPLOY THIS HALTS: 11.01% > 8%. That is the control
#     working, and resuming needs a human per CLAUDE.md. Kelly already blocks
#     entries (f=-0.2622), so no NEW restriction today.
#   * consecutive_losses returned action="reduce_sizing_50pct" and NOTHING READ
#     IT. It fired at 6 losses on 2026-10-30 and both later entries still went
#     out at full ~$12,300. Now applied in entry sizing.
# Neither control stopped the 2026-10-29/30 sessions: 12 entries at full size,
# 9 losers, -$2,443.
# v0.10.0 — honest features, honest model, trading restored. Owner-authorised
# 2026-11-17 after 13 flat sessions.
#   * FEATURE_PIPELINE_VERSION 3 goes live: look-ahead removed from 7 of 30
#     features (mtf_* resample bins exposed from their LEFT edge; orb_* used a
#     whole-window max). All 30 now pass scripts/point_in_time_audit.py.
#   * LGBM_MODEL_PATH pins models/lgbm/lgbm_v3_clean.pkl — trained on clean
#     features. It is BELOW MIN_VAL_IC=0.05 (val_ic 0.0218, OOS IC 0.0078) and
#     is reachable only by explicit pin; owner accepted that trade-off. Expected
#     to lose slowly: 0.46 bps edge against 2.0 bps costs.
#   * DRAWDOWN_PEAK_EPOCH re-anchors the high-water mark so the 11.01% halt can
#     clear. The 8% limit is UNCHANGED and still halts on an 8% fall from the
#     epoch forward.
# Kelly governs size: inactive -> ramp cap 1 entry/day at ~1.25% notional, and
# it will throttle to probation then hard-block on its own if the edge measures
# negative. That is the intended safety net for running a near-zero signal.
APP_VERSION = "0.10.0"

app = FastAPI(
    title="StockBot API",
    description="Autonomous trading bot — ML signal ensemble + RL execution",
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── REST Routes ──────────────────────────────────────────────────────────────


@app.get("/")
async def root() -> JSONResponse:
    """Root route — lists available API endpoints."""
    return JSONResponse(content={
        "name": "StockBot API",
        "version": APP_VERSION,
        "mode": get_settings().alpaca_mode,
        "endpoints": {
            "health":  "GET /health",
            "signals": "GET /signals",
            "signals_actionable": "GET /signals/actionable",
            "trades":  "GET /trades",
            "positions_detail": "GET /positions/detail",
            "portfolio_summary": "GET /portfolio/summary",
            "diagnostics": "GET /diagnostics",
            "ab_status": "GET /ab/status",
            "resume_trading": "POST /admin/resume-trading?pipeline=all&authorized_by=admin",
            "reports": "GET /reports/{risk|latency|drift|opportunities}",
            "dashboard_ws": "WS /ws/dashboard",
        },
        "ui": "Run 'cd frontend && npm run dev' then open http://localhost:5173",
    })


@app.get("/health")
async def health() -> dict[str, Any]:
    settings = get_settings()
    active = "ab" if settings.ab_test_enabled else settings.active_pipeline
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": APP_VERSION,
        # Set by the deploy workflow (GIT_COMMIT_SHA) — lets the external
        # watchdog compare deployed commit vs origin/main without manual
        # APP_VERSION bumps. "unknown" when deployed via bare `railway up`.
        "commit": os.environ.get("GIT_COMMIT_SHA", "unknown"),
        "mode": settings.alpaca_mode,
        "active_pipeline": active,
        "running_loop": getattr(_signal_loop, "_pipeline_id", None),
        "ab_test_enabled": settings.ab_test_enabled,
        "signal_loop_active": _signal_loop is not None,
        "market_open": _is_market_open_et(),
    }


def _is_market_open_et() -> bool:
    """Regular-session check (09:30-16:00 ET, Mon-Fri; ignores holidays)."""
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("America/New_York"))
    if now.weekday() >= 5:
        return False
    return (9, 30) <= (now.hour, now.minute) < (16, 0)


@app.get("/watchdog")
async def watchdog_status() -> JSONResponse:
    """Watchdog health snapshot — checked by the dashboard + GitHub Actions."""
    agent = getattr(app.state, "watchdog_agent", None)
    if agent is None:
        return JSONResponse(
            status_code=503, content={"status": "critical", "detail": "watchdog not initialized"}
        )
    report = agent.last_report
    if report is None:
        report = await agent.run(light=True)
    payload = {
        **report,
        "last_tick_at": (
            _signal_loop.last_tick_at.isoformat()
            if getattr(_signal_loop, "last_tick_at", None) else None
        ),
        "last_exit_at": (
            _signal_loop.last_exit_at.isoformat()
            if getattr(_signal_loop, "last_exit_at", None) else None
        ),
        "tick_error_count": getattr(_signal_loop, "tick_error_count", 0),
        "last_tick_error": getattr(_signal_loop, "last_tick_error", ""),
    }
    return JSONResponse(content=jsonable_encoder(payload))


@app.get("/integrity")
async def integrity_status() -> JSONResponse:
    """Integrity Sentinel snapshot — ledger audit (pnl_pct, zombies, Kelly seed)."""
    agent = getattr(app.state, "integrity_agent", None)
    if agent is None:
        return JSONResponse(
            status_code=503, content={"status": "critical", "detail": "integrity agent not initialized"}
        )
    report = agent.last_report
    if report is None:
        report = await agent.run()
    return JSONResponse(content=jsonable_encoder(report))


@app.get("/dashboard")
async def dashboard() -> HTMLResponse:
    """Operator dashboard — full internals (watchdog, Kelly, heat, gates)."""
    from src.dashboard_page import DASHBOARD_HTML
    return HTMLResponse(content=DASHBOARD_HTML)


@app.get("/track")
async def track_record() -> HTMLResponse:
    """Client-facing track record — performance, trades, methodology only."""
    from src.track_page import TRACK_HTML
    return HTMLResponse(content=TRACK_HTML)


@app.post("/admin/upload-models-s3")
async def upload_models_s3() -> JSONResponse:
    """Upload current model checkpoints to S3 as backup."""
    results = await upload_models_to_s3()
    return JSONResponse(content=results)


@app.post("/admin/drift")
async def trigger_drift_check() -> JSONResponse:
    """Manually trigger model drift analysis."""
    agent = getattr(app.state, "drift_agent", None)
    if agent is None:
        return JSONResponse(content={"error": "Drift agent not initialized"}, status_code=503)
    report = await agent.run()
    return JSONResponse(content=report)


@app.post("/admin/ic/fill")
async def trigger_ic_fill() -> JSONResponse:
    """Manually trigger backfill of actual returns for IC tracking."""
    tracker = getattr(app.state, "live_ic_tracker", None)
    if tracker is None:
        return JSONResponse(content={"error": "IC tracker not initialized"}, status_code=503)
    result = await tracker.fill_actual_returns()
    return JSONResponse(content=result)


@app.get("/admin/ic/report")
async def get_ic_report() -> JSONResponse:
    """Generate and return the current live IC report."""
    tracker = getattr(app.state, "live_ic_tracker", None)
    if tracker is None:
        return JSONResponse(content={"error": "IC tracker not initialized"}, status_code=503)
    report = await tracker.generate_report()
    return JSONResponse(content=report)


@app.post("/admin/forecast/run")
async def trigger_forecast() -> JSONResponse:
    """Manually run the daily forecast agent (build + email). For on-demand tests."""
    agent = getattr(app.state, "forecast_agent", None)
    if agent is None:
        return JSONResponse(content={"error": "Forecast agent not initialized"}, status_code=503)
    result = await agent.run()
    return JSONResponse(content=result)


@app.get("/news-risk")
async def news_risk_status() -> JSONResponse:
    """Macro news risk snapshot — level, flagged headlines, gate mode."""
    agent = getattr(app.state, "news_risk_agent", None)
    if agent is None:
        return JSONResponse(status_code=503, content={"error": "news risk agent not initialized"})
    report = agent.last_report
    if report is None:
        report = await agent.run()
    return JSONResponse(content=jsonable_encoder(report))


@app.get("/ensemble")
async def ensemble_weights_status() -> JSONResponse:
    """Running ensemble weights + latest staged attribution/proposal."""
    engine = getattr(app.state, "ensemble", None)
    current = None
    if engine is not None:
        w = engine.weights
        current = {"lgbm": w.lgbm, "transformer": w.transformer,
                   "tcn": w.tcn, "sentiment": w.sentiment}
    staged = None
    try:
        staged = json.loads(Path("config/staging/profit_suggestions.json").read_text())
    except Exception:
        pass
    return JSONResponse(content=jsonable_encoder({
        "current_weights": current,
        "staged": staged,
        "apply_endpoint": "POST /admin/ensemble/apply-staged (paper mode only)",
    }))


@app.post("/admin/ensemble/apply-staged")
async def apply_staged_weights() -> JSONResponse:
    """Hot-swap the running ensemble to the Profit Agent's staged proposal.

    Human-triggered by design (CLAUDE.md: agents write to staging; a human
    applies). Paper mode only — live weight changes go through config review.
    """
    if get_settings().alpaca_mode != "paper":
        return JSONResponse(status_code=403, content={"error": "paper mode only"})
    engine = getattr(app.state, "ensemble", None)
    if engine is None:
        return JSONResponse(status_code=503, content={"error": "ensemble not initialized"})
    from src.models.ensemble import EnsembleWeights
    staging = Path("config/staging/profit_suggestions.json")
    if not staging.exists():
        return JSONResponse(status_code=404, content={"error": "no staged proposal"})
    old = engine.weights
    try:
        new = EnsembleWeights.from_staging(staging)
        engine.update_weights(new)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": f"staged weights invalid: {exc}"})
    logger.info("ensemble_weights_applied_from_staging")
    return JSONResponse(content={
        "applied": True,
        "old": {"lgbm": old.lgbm, "transformer": old.transformer,
                "tcn": old.tcn, "sentiment": old.sentiment},
        "new": {"lgbm": new.lgbm, "transformer": new.transformer,
                "tcn": new.tcn, "sentiment": new.sentiment},
        "note": "runtime-only change; restart reverts to defaults unless staged file persists",
    })


@app.post("/admin/screener/run")
async def trigger_screener() -> JSONResponse:
    """Run the nightly universe screener now (rescans S&P 500, hot-swaps)."""
    agent = getattr(app.state, "screener_agent", None)
    if agent is None:
        return JSONResponse(content={"error": "screener agent not initialized"}, status_code=503)
    await agent.run()
    return JSONResponse(content={
        "universe": getattr(_signal_loop, "_universe", []),
        "count": len(getattr(_signal_loop, "_universe", [])),
    })


@app.post("/admin/news-risk/run")
async def trigger_news_risk() -> JSONResponse:
    """Manually run the macro news risk scan."""
    agent = getattr(app.state, "news_risk_agent", None)
    if agent is None:
        return JSONResponse(content={"error": "news risk agent not initialized"}, status_code=503)
    return JSONResponse(content=jsonable_encoder(await agent.run()))


@app.post("/admin/integrity/run")
async def trigger_integrity(repair: bool = False) -> JSONResponse:
    """Manually run the Integrity Sentinel. `?repair=true` also rewrites
    divergent pnl_pct rows and closes zombie open rows (paper mode only,
    with a JSON backup written to reports/integrity/ first)."""
    agent = getattr(app.state, "integrity_agent", None)
    if agent is None:
        return JSONResponse(content={"error": "Integrity agent not initialized"}, status_code=503)
    result = await agent.run(repair=repair)
    return JSONResponse(content=jsonable_encoder(result))


@app.post("/admin/research/daily")
async def trigger_research_daily() -> JSONResponse:
    """Manually trigger quant research daily analysis."""
    agent = getattr(app.state, "quant_research_agent", None)
    if agent is None:
        return JSONResponse(content={"error": "Quant research agent not initialized"}, status_code=503)
    report = await agent.run_daily()
    return JSONResponse(content=report)


@app.post("/admin/research/weekly")
async def trigger_research_weekly() -> JSONResponse:
    """Manually trigger quant research weekly deep analysis."""
    agent = getattr(app.state, "quant_research_agent", None)
    if agent is None:
        return JSONResponse(content={"error": "Quant research agent not initialized"}, status_code=503)
    report = await agent.run_weekly()
    return JSONResponse(content=report)


@app.get("/diagnostics")
async def diagnostics() -> JSONResponse:
    """Real-time signal gate diagnostics — shows why trades aren't happening.

    For each pipeline, reports:
      - Circuit breaker state
      - Kelly gate state
      - Latest signal values and whether they pass entry gates
      - Cooldowns and trade caps
    """
    from src.agents.signal_loop import SIZING_COST_THRESHOLD, SIZING_DIR_PROB_DEAD_ZONE

    result: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ab_test_active": _ab_runner is not None,
    }

    # H50 — Entry drought detection: last entry timestamp (freeze-exempt diagnostic)
    # Captured by closure in _pipeline_diagnostics below.
    _last_entry_at: datetime | None = None
    try:
        from sqlalchemy import select as _diag_sel
        from src.data.db import Trade as _DiagTrade
        _diag_sf = get_session_factory()
        async with _diag_sf() as _diag_sess:
            _diag_row = await _diag_sess.execute(
                _diag_sel(_DiagTrade.entry_time)
                .order_by(_DiagTrade.entry_time.desc())
                .limit(1)
            )
            _last_entry_at = _diag_row.scalar_one_or_none()
    except Exception:
        pass

    def _pipeline_diagnostics(loop: Any, label: str) -> dict[str, Any]:
        if loop is None:
            return {"active": False}

        # Portfolio summary includes Kelly, cooldowns, trade caps
        summary = loop.get_portfolio_summary()

        # Analyze latest signals against entry gates
        raw_signals = loop._latest_signals or []
        cost_thr = (
            loop._dynamic_cost_threshold()
            if hasattr(loop, "_dynamic_cost_threshold") else SIZING_COST_THRESHOLD
        )
        # Kelly-probation blocks every ticker that isn't a valid probe target.
        # Surfacing it here prevents the false "would_trade: true" that hid the
        # 2026-06 probation deadlock (signal-quality passed, probation blocked).
        probation_active = summary.get("kelly_mode") == "probation"
        probe_eligible = set(summary.get("tickers_probe_eligible", []))
        probe_budget_left = summary.get("probation_entries_today", 0) < 1

        gate_analysis: list[dict[str, Any]] = []
        for sig in raw_signals[:10]:
            pred_ret = float(sig.lgbm_pred_return)
            dir_prob = float(sig.lgbm_dir_prob)
            lo, hi = SIZING_DIR_PROB_DEAD_ZONE
            passes_pred = abs(pred_ret) > cost_thr
            passes_dir = not (lo < dir_prob < hi)
            passes_both = passes_pred and passes_dir
            cooldown_active = sig.ticker in loop._ticker_cooldown
            probation_block = probation_active and not (
                probe_budget_left and sig.ticker in probe_eligible
            )

            gate_analysis.append({
                "ticker": sig.ticker,
                "ensemble_signal": round(float(sig.ensemble_signal), 4),
                "lgbm_pred_return": round(pred_ret, 6),
                "lgbm_dir_prob": round(dir_prob, 4),
                "passes_pred_return_gate": passes_pred,
                "passes_dir_prob_gate": passes_dir,
                "passes_both_gates": passes_both,
                "would_trade": passes_both and not cooldown_active and not probation_block,
                "blocked_by": (
                    []
                    + (["pred_return_too_small"] if not passes_pred else [])
                    + (["dir_prob_in_dead_zone"] if not passes_dir else [])
                    + (["ticker_cooldown"] if cooldown_active else [])
                    + (["kelly_probation"] if probation_block else [])
                    + (["managed_heat_too_high"] if summary.get("managed_heat", 0) >= 0.80 else [])
                ),
            })

        # Count how many signals pass vs fail
        n_pass = sum(1 for g in gate_analysis if g["passes_both_gates"])
        n_fail = len(gate_analysis) - n_pass

        return {
            "active": True,
            "pipeline": label,
            "circuit_breaker_halted": summary.get("halted", False),
            "halt_reason": summary.get("halt_reason", ""),
            "market_open": summary.get("market_open", False),
            "sizing_mode": summary.get("sizing_mode", False),
            "kelly_fraction": summary.get("kelly_fraction", 0.0),
            "kelly_mode": summary.get("kelly_mode", "inactive"),
            "kelly_entries_blocked": summary.get("kelly_entries_blocked", False),
            "kelly_n_trades": summary.get("kelly_n_trades", 0),
            "kelly_epoch": summary.get("kelly_epoch"),
            "kelly_hard_block_threshold": summary.get("kelly_hard_block_threshold"),
            "kelly_entries_hard_blocked": summary.get("kelly_entries_hard_blocked"),
            "kelly_lookback_days": summary.get("kelly_lookback_days"),
            "probation_entries_today": summary.get("probation_entries_today", 0),
            # Resume ramp (v0.9.7). null = ramp not applying. Compare against
            # entries_today to see the throttle working after a block drains.
            "kelly_ramp_entry_cap": summary.get("kelly_ramp_entry_cap"),
            "entries_today": summary.get("entries_today", 0),
            # Train/serve skew watch — the percentile each filled entry occupied
            # in the model's own cross-section. Healthy >= 85; the v0.6.x window
            # averaged ~46 while every other check here stayed green, and that
            # is where the money went. null until 5 fills accumulate.
            "entry_rank_mean": summary.get("entry_rank_mean"),
            "entry_rank_n": summary.get("entry_rank_n", 0),
            "entry_rank_healthy": summary.get("entry_rank_healthy"),
            # Exit-threshold observability. NOTE: this endpoint re-exports an
            # explicit WHITELIST of snapshot keys — adding a field to the
            # signal-loop snapshot is NOT enough to make it visible here. That
            # caught entry_rank_* (v0.7.1 -> v0.7.2) and then ticker_daily_vol
            # (v0.8.6 -> v0.8.7), both times costing a deploy. Always verify a
            # new field against the LIVE endpoint, not just the snapshot.
            "ticker_daily_vol": summary.get("ticker_daily_vol"),
            "computed_exits": summary.get("computed_exits"),
            "daily_vol_cache_n": summary.get("daily_vol_cache_n"),
            "daytrade_count": summary.get("daytrade_count", 0),
            "pdt_budget_remaining": summary.get("pdt_budget_remaining"),
            "ticker_ic_tracked": summary.get("ticker_ic_tracked", 0),
            "tickers_ic_blocked": summary.get("tickers_ic_blocked", []),
            "tickers_probe_eligible": summary.get("tickers_probe_eligible", []),
            "n_trades_today": summary.get("n_trades_today", 0),
            "max_trades_per_day": summary.get("max_trades_per_day", 8),
            "max_open_positions": summary.get("max_open_positions"),
            "heat_ceiling": summary.get("heat_ceiling"),
            "tickers_on_cooldown": summary.get("tickers_on_cooldown", []),
            "n_open_positions": summary.get("n_open_positions", 0),
            "portfolio_heat": summary.get("portfolio_heat", 0.0),
            "managed_heat": summary.get("managed_heat", 0.0),
            "thresholds": {
                "sizing_cost_threshold": round(cost_thr, 5),
                "threshold_mode": "dynamic_percentile" if hasattr(loop, "_dynamic_cost_threshold") else "fixed",
                "dir_prob_dead_zone": list(SIZING_DIR_PROB_DEAD_ZONE),
            },
            "exit_mode": summary.get("exit_mode"),
            "profit_target": summary.get("profit_target"),
            "atr_multipliers": summary.get("atr_multipliers", {}),
            "atr_floors": summary.get("atr_floors", {}),
            "ticker_atr": summary.get("ticker_atr", {}),
            "signal_gate_analysis": gate_analysis,
            "signals_passing": n_pass,
            "signals_blocked": n_fail,
            # H50 — Entry drought visibility (freeze-exempt diagnostic).
            # days_since_last_entry answers "how long has the bot been silent?"
            # probe_barrier explains WHY the Kelly-probation probe isn't firing.
            "last_entry_at": _last_entry_at.isoformat() if _last_entry_at else None,
            "days_since_last_entry": (
                round(
                    (datetime.now(timezone.utc) - (
                        _last_entry_at.replace(tzinfo=timezone.utc)
                        if _last_entry_at and not _last_entry_at.tzinfo
                        else _last_entry_at
                    )).total_seconds() / 86400,
                    1,
                )
                if _last_entry_at else None
            ),
            # probe_barrier: None when not in probation; otherwise the first
            # condition that prevents a probe from firing today.
            "probe_barrier": (
                None if not probation_active else
                "no_probe_budget" if not probe_budget_left else
                "no_probe_eligible_tickers" if not probe_eligible else
                "probe_eligible_no_qualifying_signal" if not any(
                    g["ticker"] in probe_eligible and g["passes_both_gates"]
                    for g in gate_analysis
                ) else "ready_to_probe"
            ),
        }

    primary_label = getattr(_signal_loop, "_pipeline_id", "pipeline_a")
    result[primary_label] = _pipeline_diagnostics(_signal_loop, primary_label)
    if _ab_runner is not None and _signal_loop_b is not None:
        result["pipeline_b"] = _pipeline_diagnostics(_signal_loop_b, "pipeline_b")

    return JSONResponse(content=result)


@app.post("/admin/resume-trading")
async def resume_trading(pipeline: str = "all", authorized_by: str = "admin") -> JSONResponse:
    """Resume trading after a circuit breaker halt. Requires authorization."""
    if not authorized_by:
        return JSONResponse(
            status_code=400,
            content={"error": "authorized_by parameter required"},
        )

    results: dict[str, str] = {}
    p = pipeline.lower().strip()
    if _signal_loop is not None and p in ("all", "a", "pipeline_a"):
        cb = _signal_loop._cb
        if cb.is_halted:
            cb.resume_trading(authorized_by=authorized_by)
            results["pipeline_a"] = "resumed"
        else:
            results["pipeline_a"] = "not_halted"

    if _signal_loop_b is not None and p in ("all", "b", "pipeline_b"):
        cb_b = _signal_loop_b._cb
        if cb_b.is_halted:
            cb_b.resume_trading(authorized_by=authorized_by)
            results["pipeline_b"] = "resumed"
        else:
            results["pipeline_b"] = "not_halted"

    # Persist immediately — do NOT wait for the next tick to snapshot it.
    # _persist_risk_state() runs late in _tick(), which returns early while the
    # market is closed, so a resume issued outside market hours would live only
    # in memory. Any redeploy before the open would then restore halted=True
    # (v0.5.4 re-applies a persisted halt by design) and silently undo a human
    # decision. A resume is exactly the state that must survive a restart.
    for loop_ref, key in ((_signal_loop, "pipeline_a"), (_signal_loop_b, "pipeline_b")):
        if loop_ref is not None and results.get(key) == "resumed":
            try:
                await loop_ref._persist_risk_state()
                results[key] = "resumed_and_persisted"
            except Exception as exc:
                logger.warning("resume_persist_failed", pipeline=key, error=str(exc))
                results[key] = "resumed_but_persist_failed"

    return JSONResponse(content={
        "action": "resume_trading",
        "authorized_by": authorized_by,
        "results": results,
    })


@app.get("/ab/status")
async def ab_status() -> JSONResponse:
    """Return side-by-side A/B pipeline comparison (active only when AB_TEST_ENABLED=true)."""
    if _ab_runner is None:
        return JSONResponse(
            content={"ab_test_active": False, "note": "A/B testing not enabled"},
        )
    return JSONResponse(content=_ab_runner.get_combined_status())


@app.get("/signals")
async def get_signals(limit: int = 50) -> JSONResponse:
    """Return the latest ensemble signals for each ticker in the universe."""
    if _signal_loop is None:
        return JSONResponse(content={
            "signals": [],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "note": "Signal loop not yet initialized",
        })

    signals = _signal_loop.get_latest_signals()[:limit]
    return JSONResponse(content={
        "signals": signals,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(signals),
    })


@app.get("/trades")
async def get_trades(limit: int = 100, mode: str = "paper") -> JSONResponse:
    """Return recent trade history with full signal attribution."""
    from sqlalchemy import select

    from src.data.db import Trade, get_session_factory

    try:
        sf = get_session_factory()
        async with sf() as session:
            rows = await session.execute(
                select(Trade)
                .where(Trade.mode == mode)
                .order_by(Trade.entry_time.desc())
                .limit(limit)
            )
            trades = rows.scalars().all()
            trade_list = [
                {
                    "id": t.id,
                    "ticker": t.ticker,
                    "side": t.side,
                    "entry_time": t.entry_time.isoformat() if t.entry_time else None,
                    "exit_time": t.exit_time.isoformat() if t.exit_time else None,
                    "entry_price": t.entry_price,
                    "exit_price": t.exit_price,
                    "shares": t.shares,
                    "pnl": t.pnl,
                    "pnl_pct": t.pnl_pct,
                    "exit_reason": t.exit_reason,
                    "ensemble_signal": t.ensemble_signal,
                    "transformer_confidence": t.transformer_confidence,
                    "tcn_confidence": t.tcn_confidence,
                    "sentiment_index": t.sentiment_index,
                }
                for t in trades
            ]
    except Exception as exc:
        logger.warning("trades_query_failed", error=str(exc))
        trade_list = []

    return JSONResponse(content={
        "trades": trade_list,
        "mode": mode,
        "count": len(trade_list),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    })


@app.get("/status")
async def get_status() -> JSONResponse:
    """Comprehensive system status — models, agents, weights, RL, circuit breakers."""
    import pathlib

    status: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": get_settings().alpaca_mode,
    }

    # ── Signal loop ───────────────────────────────────────────────────────────
    if _signal_loop is not None:
        status["signal_loop"] = {
            "active": True,
            "universe_size": len(_signal_loop._universe),
            "universe": _signal_loop._universe,
            "feature_cols": len(_signal_loop._feature_cols),
            "consecutive_losses": _signal_loop._consecutive_losses,
            "open_positions": len(_signal_loop._pm._positions),
            "portfolio_value": round(_signal_loop._pm.portfolio_value, 2),
            "portfolio_heat": round(_signal_loop._pm.portfolio_heat, 4),
            "daily_start_value": round(_signal_loop._daily_start_value, 2),
            "daily_pnl_pct": round(
                (_signal_loop._pm.portfolio_value / max(_signal_loop._daily_start_value, 1) - 1) * 100, 3
            ),
        }

        # ── Ensemble weights & model status ───────────────────────────────────
        ens = _signal_loop._ensemble
        status["ensemble"] = {
            "weights": {
                "lgbm": ens.weights.lgbm,
                "transformer": ens.weights.transformer,
                "tcn": ens.weights.tcn,
                "sentiment": ens.weights.sentiment,
            },
            "lgbm_loaded": ens._lgbm is not None,
            "transformer_loaded": ens._transformer is not None,
            "tcn_loaded": ens._tcn is not None,
            "sentiment_loaded": ens._sentiment is not None,
            "finbert_active": bool(os.environ.get("HUGGINGFACE_API_TOKEN")),
            "sentiment_note": (
                "FinBERT active via HF Inference API"
                if os.environ.get("HUGGINGFACE_API_TOKEN")
                else "Sentiment disabled — set HUGGINGFACE_API_TOKEN"
            ),
        }

        # ── Circuit breakers ──────────────────────────────────────────────────
        cb = _signal_loop._cb
        status["circuit_breakers"] = {
            "pipeline_a": {
                "halted": cb.is_halted,
                "halt_reason": cb.halt_reason,
            },
        }
        if _signal_loop_b is not None:
            cb_b = _signal_loop_b._cb
            status["circuit_breakers"]["pipeline_b"] = {
                "halted": cb_b.is_halted,
                "halt_reason": cb_b.halt_reason,
            }

        # ── RL agent ──────────────────────────────────────────────────────────
        rl = _signal_loop._rl_agent
        status["rl_agent"] = {
            "loaded": rl is not None,
            "steps_trained": 500_000,
            "target_steps": 2_000_000,
            "ready_for_live": False,  # needs 2M+ steps + Sharpe ≥ 0.5
            "note": "500k steps trained (Sharpe=-9.7). Threshold fallback active. Retrain trigger: ≥500 paper trades logged.",
        }
        if rl is not None:
            status["rl_agent"]["policy"] = type(rl.policy).__name__
    else:
        status["signal_loop"] = {"active": False}

    # ── Model checkpoints (read filenames for Sharpe scores) ──────────────────
    def _best_checkpoint(glob_pattern: str) -> dict[str, Any]:
        files = sorted(pathlib.Path(".").glob(glob_pattern), reverse=True)
        if not files:
            return {"found": False}
        best = files[0]
        parts = best.stem.split("sharpe_")
        sharpe = float(parts[1]) if len(parts) > 1 else None
        step_parts = best.stem.split("step_")
        step = int(step_parts[1].split("_")[0]) if len(step_parts) > 1 else None
        return {"found": True, "file": best.name, "sharpe": sharpe, "step": step}

    status["model_checkpoints"] = {
        "transformer": _best_checkpoint("models/transformer/step_*_sharpe_*.pt"),
        "tcn":         _best_checkpoint("models/tcn/step_*_sharpe_*.pt"),
        # Check both best_ppo_* (trainer output) and periodic/ppo_* (S3 download)
        "rl_agent":    (
            _best_checkpoint("models/rl_agent/best_ppo_*.zip")
            or _best_checkpoint("models/rl_agent/periodic/ppo_*.zip")
        ),
    }

    # ── FFSA feature selection ────────────────────────────────────────────────
    ffsa_files = sorted(pathlib.Path("reports/drift").glob("ffsa_*.json"), reverse=True)
    _ffsa_fallback = pathlib.Path("config/ffsa_features.json")
    if ffsa_files:
        ffsa_source = ffsa_files[0]
    elif _ffsa_fallback.exists():
        ffsa_source = _ffsa_fallback
    else:
        ffsa_source = None

    if ffsa_source:
        with open(ffsa_source) as f:
            ffsa_data = json.load(f)
        status["ffsa"] = {
            "report": ffsa_source.name,
            "source": "drift_report" if ffsa_files else "committed_fallback",
            "n_features": len(ffsa_data.get("selected_features", [])),
            "validation_ic": ffsa_data.get("validation_ic", ffsa_data.get("ic", None)),
            "features": ffsa_data.get("selected_features", []),
        }
    else:
        status["ffsa"] = {"report": None, "note": "No FFSA report — run scripts/run_ffsa.py"}

    # ── Sub-agent last reports ────────────────────────────────────────────────
    def _latest_report(folder: str) -> dict[str, Any]:
        files = sorted(pathlib.Path(f"reports/{folder}").glob("*.json"), reverse=True)
        if not files:
            return {"last_run": None, "file": None}
        with open(files[0]) as f:
            data = json.load(f)
        return {"last_run": files[0].name, "data": data}

    # Screener last run
    screener_files = sorted(
        pathlib.Path("reports/opportunities").glob("screener_*.json"), reverse=True
    )
    screener_status: dict[str, Any] = {"last_run": None}
    if screener_files:
        with open(screener_files[0]) as f:
            sc = json.load(f)
        screener_status = {
            "last_run": screener_files[0].name,
            "date": sc.get("date"),
            "universe_size": len(sc.get("universe", [])),
            "top_5_momentum": sc.get("top_50_by_score", [])[:5],
        }

    status["sub_agents"] = {
        "risk_agent":    _latest_report("risk"),
        "latency_agent": _latest_report("latency"),
        "profit_agent":  _latest_report("opportunities"),
        "screener_agent": screener_status,
    }

    # ── Staging proposals (Profit Agent suggestions) ──────────────────────────
    staging = pathlib.Path("config/staging/profit_suggestions.json")
    if staging.exists():
        with open(staging) as f:
            status["staging_proposals"] = json.load(f)
    else:
        status["staging_proposals"] = None

    return JSONResponse(content=status)


@app.get("/reports/{report_name}")
async def get_report(report_name: str) -> JSONResponse:
    """Return the latest JSON report by name (risk, latency, drift, opportunities)."""
    import pathlib

    valid = {"risk", "latency", "drift", "opportunities"}
    if report_name not in valid:
        return JSONResponse(
            status_code=404, content={"error": f"Unknown report: {report_name}"}
        )

    report_dir = pathlib.Path(f"reports/{report_name}")
    files = sorted(report_dir.glob("*.json"), reverse=True)
    if not files:
        return JSONResponse(
            content={"report": report_name, "data": None, "note": "No reports yet"}
        )

    with open(files[0]) as f:
        data = json.load(f)
    return JSONResponse(
        content={"report": report_name, "file": files[0].name, "data": data}
    )


# ─── Mobile API Endpoints ────────────────────────────────────────────────────


@app.get("/positions/detail")
async def positions_detail() -> JSONResponse:
    """Enriched position data with stop loss, take profit, trailing stop levels."""
    if _signal_loop is None:
        return JSONResponse(content={"positions": [], "error": "Signal loop not active"})
    return JSONResponse(content={
        "positions": _signal_loop.get_positions_detail(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


@app.get("/signals/actionable")
async def signals_actionable() -> JSONResponse:
    """Signals that pass LightGBM entry gate with recommended sizing."""
    if _signal_loop is None:
        return JSONResponse(content={"signals": [], "error": "Signal loop not active"})
    return JSONResponse(content={
        "signals": _signal_loop.get_actionable_signals(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


@app.get("/portfolio/summary")
async def portfolio_summary() -> JSONResponse:
    """Aggregated portfolio summary for mobile dashboard."""
    if _signal_loop is None:
        return JSONResponse(content={"error": "Signal loop not active"})
    return JSONResponse(content=_signal_loop.get_portfolio_summary())


@app.get("/account")
async def get_account_info() -> JSONResponse:
    """Alpaca account info: equity, cash, buying power, DTBP."""
    if _signal_loop is None:
        return JSONResponse(content={"error": "Signal loop not active"})
    try:
        account = await _signal_loop._alpaca.get_account()
        return JSONResponse(content=account)
    except Exception as exc:
        return JSONResponse(content={"error": str(exc)}, status_code=500)


@app.get("/portfolio/history")
async def portfolio_history(period: str = "1M", timeframe: str = "1D") -> JSONResponse:
    """Equity time series from Alpaca portfolio history (free).

    period: 1D | 1W | 1M | 3M | 1A ; timeframe: 1Min | 15Min | 1H | 1D
    Feeds the dashboard's equity-curve chart.
    """
    import httpx

    settings = get_settings()
    base = settings.alpaca_paper_base_url if settings.alpaca_mode == "paper" \
        else settings.alpaca_live_base_url
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                f"{base}/v2/account/portfolio/history",
                params={"period": period, "timeframe": timeframe},
                headers={
                    "APCA-API-KEY-ID": settings.alpaca_api_key,
                    "APCA-API-SECRET-KEY": settings.alpaca_secret_key,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        # Compact: drop nulls, pair timestamps with equity
        points = [
            {"t": t, "equity": e}
            for t, e in zip(data.get("timestamp", []), data.get("equity", []))
            if e is not None
        ]
        # Append a LIVE "now" point from broker equity. Alpaca's portfolio
        # history only returns COMPLETED sessions — on evenings/weekends the
        # curve otherwise ends days in the past ("stalled" chart, 2026-07-13).
        try:
            if _signal_loop is not None:
                account = await _signal_loop._alpaca.get_account()
                live_equity = float(account.get("equity", 0.0))
                now_ts = int(datetime.now(timezone.utc).timestamp())
                if live_equity > 0 and (not points or now_ts > points[-1]["t"]):
                    points.append({"t": now_ts, "equity": live_equity, "live": True})
        except Exception:
            pass  # history without the live point is still useful
        return JSONResponse(content={
            "period": period, "timeframe": timeframe,
            "points": points,
            "base_value": data.get("base_value"),
        })
    except Exception as exc:
        return JSONResponse(content={"error": str(exc)}, status_code=500)


# ─── WebSocket Dashboard ──────────────────────────────────────────────────────

_ws_clients: list[WebSocket] = []


@app.websocket("/ws/dashboard")
async def dashboard_ws(websocket: WebSocket) -> None:
    """Push live signals, PnL, and risk metrics to the React dashboard."""
    await websocket.accept()
    _ws_clients.append(websocket)
    logger.info("dashboard_ws_connected", clients=len(_ws_clients))

    try:
        while True:
            # Send heartbeat; real pushes come from signal_loop via broadcast_dashboard
            await websocket.send_json({
                "type": "heartbeat",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            await asyncio.sleep(30)
    except WebSocketDisconnect:
        _ws_clients.remove(websocket)
        logger.info("dashboard_ws_disconnected", clients=len(_ws_clients))


async def broadcast_dashboard(payload: dict[str, Any]) -> None:
    """Broadcast a payload to all connected dashboard WebSocket clients."""
    disconnected = []
    for ws in _ws_clients:
        try:
            await ws.send_json(payload)
        except Exception:
            disconnected.append(ws)
    for ws in disconnected:
        if ws in _ws_clients:
            _ws_clients.remove(ws)


# ─── Logging setup ────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
# Suppress httpx request logging — it leaks API keys in query params
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    logger_factory=structlog.stdlib.LoggerFactory(),
)
