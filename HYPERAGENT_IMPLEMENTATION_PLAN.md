# HYPERLIQUID AUTONOMOUS TRADING AGENT — IMPLEMENTATION PLAN

## Document Purpose

This document is a **complete implementation specification** for an advanced autonomous trading agent operating on Hyperliquid DEX. It is written so that a developer (human or LLM) can build the entire system from this document alone, without needing to make architectural decisions. Every module, function signature, data structure, configuration parameter, and interaction pattern is specified.

The system implements two complementary strategies via a hybrid architecture: a deterministic signal detection layer running 24/7 with sub-second latency, and an LLM consultation layer that provides contextual judgement before execution.

---

## TABLE OF CONTENTS

1. [System Architecture Overview](#1-system-architecture-overview)
2. [Project Structure & Dependencies](#2-project-structure--dependencies)
3. [Configuration System](#3-configuration-system)
4. [Data Engine](#4-data-engine)
5. [Indicator Engine](#5-indicator-engine)
6. [Strategy Engine](#6-strategy-engine)
7. [LLM Consultation Layer](#7-llm-consultation-layer)
8. [Risk Manager](#8-risk-manager)
9. [Execution Engine](#9-execution-engine)
10. [State Manager](#10-state-manager)
11. [Backtesting Framework](#11-backtesting-framework)
12. [Parameter Optimisation & Walk-Forward Validation](#12-parameter-optimisation--walk-forward-validation)
13. [User Interface & Configuration Dashboard](#13-user-interface--configuration-dashboard)
14. [Notification & Monitoring System](#14-notification--monitoring-system)
15. [Deployment & Operations](#15-deployment--operations)
16. [Testing Strategy](#16-testing-strategy)
17. [Build Sequence](#17-build-sequence)

---

## 1. SYSTEM ARCHITECTURE OVERVIEW

### 1.1 Design Philosophy

The system follows three core principles:

1. **The deterministic layer is the athlete; the LLM is the coach.** The script runs 24/7, detects signals in real-time, and enforces all risk limits. The LLM is consulted only when a signal fires and can only approve, reject, or modify sizing — it can NEVER override risk limits.

2. **Every component that touches money has a safety cage.** The execution engine validates every order against risk limits before submission. The risk manager has a hardware-style kill switch. No single bug or hallucination can drain the account.

3. **Backtest and live share the same code path.** The strategy engine, risk manager, and execution logic are identical in backtest and live mode. Only the data source and order submission differ. This eliminates backtest-to-live divergence.

### 1.2 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        MAIN EVENT LOOP                          │
│                   (asyncio event loop)                           │
├─────────┬──────────┬──────────┬──────────┬──────────┬───────────┤
│  Data   │Indicator │ Strategy │   LLM    │   Risk   │ Execution │
│ Engine  │  Engine  │  Engine  │ Consult  │ Manager  │  Engine   │
├─────────┼──────────┼──────────┼──────────┼──────────┼───────────┤
│WebSocket│ VWAP     │ Cascade  │ Claude   │ Position │ Order     │
│ feeds   │ RSI      │ detector │ API call │ sizing   │ placement │
│REST poll│ ATR      │ Funding  │ Context  │ Max loss │ TP/SL     │
│ OI data │ Volume   │ spike    │ builder  │ Drawdown │ Fill      │
│ Candle  │ OI delta │ detector │ Decision │ Exposure │ tracking  │
│ builder │ Funding  │ Signal   │ parsing  │ Kill sw. │ Retry     │
│         │ Spread   │ scoring  │          │          │ logic     │
├─────────┴──────────┴──────────┴──────────┴──────────┴───────────┤
│                      STATE MANAGER                               │
│          (SQLite persistence + crash recovery)                   │
├─────────────────────────────────────────────────────────────────┤
│                    NOTIFICATION SERVICE                          │
│              (Telegram alerts + daily reports)                   │
├─────────────────────────────────────────────────────────────────┤
│                     CONFIG MANAGER                               │
│         (YAML config + CLI overrides + hot reload)              │
└─────────────────────────────────────────────────────────────────┘
```

### 1.3 Data Flow — Signal to Execution

```
1. WebSocket → price/volume/trade update arrives
2. Data Engine updates internal state (candles, VWAP, rolling volumes)
3. REST Poller (every 5s) → updates OI, funding rate snapshots
4. Indicator Engine recomputes all indicators on new data
5. Strategy Engine evaluates entry/exit conditions
6. IF signal detected:
   a. Risk Manager pre-validates (is there budget? are we within limits?)
   b. LLM Consultation builds context packet, calls Claude API
   c. LLM returns: TAKE / SKIP / TAKE_REDUCED + reasoning
   d. Risk Manager computes final position size
   e. Execution Engine places order with TP/SL
   f. State Manager logs signal, decision, order
   g. Notification Service sends Telegram alert
7. IF position open:
   a. Strategy Engine evaluates exit conditions on each update
   b. Execution Engine manages trailing stops if configured
   c. On fill: State Manager logs, Notification sends alert
```

### 1.4 Execution Modes

The system supports four execution modes sharing the same core code:

| Mode | Data Source | Order Execution | LLM | Purpose |
|------|-----------|----------------|-----|---------|
| `backtest` | Historical CSV/DB | Simulated fill engine | Disabled | Strategy validation |
| `paper` | Live WebSocket | Simulated fill engine | Enabled | Integration testing |
| `testnet` | Live Hyperliquid testnet | Real testnet orders | Enabled | Pre-production validation |
| `live` | Live Hyperliquid mainnet | Real mainnet orders | Enabled | Production trading |

### 1.5 Main Event Loop (main.py) — The Orchestrator

This is the heartbeat of the system. Everything flows through here.

```python
# src/main.py

import asyncio
import signal
import sys
import uvloop
from structlog import get_logger

logger = get_logger()

class TradingAgent:
    """
    Main application class. Owns all components and orchestrates the event loop.

    LIFECYCLE:
    1. __init__: Create all components (no connections yet)
    2. start(): Connect to data feeds, recover state, begin trading loop
    3. run(): Main event loop — runs until shutdown signal
    4. shutdown(): Graceful shutdown — close positions if configured, disconnect

    CRITICAL DESIGN RULES:
    - The main loop NEVER blocks. All I/O is async.
    - Exceptions in any single component do NOT crash the whole system.
    - Each iteration has a timeout — if processing takes > 5s, log a warning.
    - Health checks run on a separate timer.
    """

    def __init__(self, config_path: str = "config/default.yaml",
                 mode_override: str | None = None):
        # Load configuration
        self.config_mgr = ConfigManager(Path("config"))
        self.config = self.config_mgr.load(
            overrides={"mode": mode_override} if mode_override else None
        )

        # Create components (order matters — dependencies flow downward)
        self.state_mgr = StateManager(self.config.state_db_path)
        self.data_engine = DataEngine(self.config)
        self.indicator_engine = IndicatorEngine(self.config)
        self.strategy_engine = StrategyEngine(self.config)
        self.risk_mgr = RiskManager(self.config.risk, self.state_mgr)
        self.llm_consultant = LLMConsultant(self.config.llm)
        self.executor = ExecutionEngine(self.config, self.risk_mgr, self.state_mgr)
        self.notifier = Notifier(self.config.notifications)

        # Runtime state
        self._running = False
        self._tasks: list[asyncio.Task] = []

    async def start(self):
        """Initialise all components and begin operation"""
        logger.info("Starting HyperAgent", mode=self.config.mode.value)

        # 1. Initialise persistence
        await self.state_mgr.initialise()

        # 2. Recover state from crash (if any)
        recovered = await self.state_mgr.recover_state()
        if recovered.get("kill_switch_active"):
            self.risk_mgr._kill_switch_active = True
            logger.critical("Kill switch was active before shutdown — remains active")
            await self.notifier.send_alert(
                "⚠️ Bot restarted with kill switch ACTIVE. Manual reset required."
            )

        # 3. Start data feeds
        await self.data_engine.start()
        logger.info("Data feeds connected")

        # 4. Reconcile positions (match local state to on-chain)
        await self.executor.reconcile()
        logger.info("Position reconciliation complete")

        # 5. Start background tasks
        self._running = True
        self._tasks = [
            asyncio.create_task(self._main_loop(), name="main_loop"),
            asyncio.create_task(self._health_check_loop(), name="health_check"),
            asyncio.create_task(self._equity_snapshot_loop(), name="equity_snapshots"),
            asyncio.create_task(self._reconciliation_loop(), name="reconciliation"),
            asyncio.create_task(self._daily_summary_loop(), name="daily_summary"),
        ]

        logger.info("HyperAgent fully operational")
        await self.notifier.send_alert("🟢 HyperAgent started successfully")

    async def _main_loop(self):
        """
        Core trading loop. Runs continuously.

        Frequency: Evaluates on every new 1-minute candle close and on every
        OI poll update (~every 5 seconds). Uses asyncio.Event to wake up
        when new data arrives rather than polling.

        FLOW PER ITERATION:
        1. Wait for data update event
        2. Compute indicators for all assets
        3. Check existing positions for exits
        4. Evaluate strategies for new signals
        5. For each signal: risk check → LLM consult → size → execute
        6. Update state
        """
        while self._running:
            try:
                # Wait for new data (candle close or OI update)
                await self.data_engine.wait_for_update(timeout=10.0)

                # Gather current state for all assets
                states = {sym: self.data_engine.get_state(sym)
                         for sym in self.config.asset_symbols()
                         if self.data_engine.get_state(sym) is not None}

                if not states:
                    continue

                # === STEP 1: Compute indicators ===
                indicators = {}
                for sym, state in states.items():
                    if state.is_fresh():
                        indicators[sym] = self.indicator_engine.compute(state)

                # === STEP 2: Check exits for open positions ===
                open_positions = await self.state_mgr.get_open_positions()
                exits = self.strategy_engine.evaluate_exits(
                    states, indicators, open_positions
                )
                for position, reason in exits:
                    await self._handle_exit(position, reason)

                # === STEP 3: Evaluate strategies for new signals ===
                signals = self.strategy_engine.evaluate_all(states, indicators)

                # === STEP 4: Process each signal through the pipeline ===
                for signal in signals:
                    await self._process_signal(signal, states, indicators)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Main loop error", error=str(e), exc_info=True)
                await self.notifier.send_alert(f"⚠️ Main loop error: {e}")
                await asyncio.sleep(5)  # Back off on error

    async def _process_signal(self, signal: Signal,
                               states: dict, indicators: dict):
        """
        Full signal processing pipeline.
        This is where the magic happens — deterministic detection →
        LLM judgement → risk validation → execution.
        """
        logger.info("Signal detected",
                    strategy=signal.strategy_name,
                    symbol=signal.symbol,
                    direction=signal.direction.value,
                    grade=signal.grade.value)

        await self.notifier.send_signal_alert(signal)

        # --- Risk pre-validation ---
        can_trade, reject_reason = await self.risk_mgr.pre_validate(signal)
        if not can_trade:
            logger.info("Signal rejected by risk manager", reason=reject_reason)
            await self.state_mgr.log_signal(
                signal, {"decision": "N/A"}, f"SKIPPED_BY_RISK: {reject_reason}"
            )
            return

        # --- LLM consultation ---
        recent_trades = await self.state_mgr.get_recent_trades(
            self.config.llm.include_recent_trades
        )
        cross_asset = self._build_cross_asset_context(states, indicators, signal.symbol)

        llm_result = await self.llm_consultant.consult(
            signal, recent_trades, cross_asset
        )
        logger.info("LLM decision",
                    decision=llm_result["decision"],
                    reasoning=llm_result["reasoning"],
                    confidence=llm_result.get("confidence"),
                    latency_ms=llm_result.get("llm_latency_ms"))

        await self.notifier.send_llm_decision(signal, llm_result)

        if llm_result["decision"] == "SKIP":
            await self.state_mgr.log_signal(signal, llm_result, "SKIPPED_BY_LLM")
            return

        # --- Position sizing ---
        equity = await self.state_mgr.get_current_equity()
        asset_config = self.config.get_asset_config(signal.symbol)
        size_reduction = (llm_result.get("size_reduction_pct", 0)
                         if llm_result["decision"] == "TAKE_REDUCED" else 0)

        size_result = self.risk_mgr.compute_position_size(
            signal, equity, size_reduction, asset_config
        )

        if size_result.rejected:
            logger.info("Position sizing rejected", reason=size_result.rejection_reason)
            await self.state_mgr.log_signal(
                signal, llm_result, f"SKIPPED_SIZING: {size_result.rejection_reason}"
            )
            return

        # --- Execute ---
        if self.config.mode in (ExecutionMode.LIVE, ExecutionMode.TESTNET):
            position = await self.executor.open_position(signal, size_result)
        elif self.config.mode == ExecutionMode.PAPER:
            position = self._simulate_paper_fill(signal, size_result)
        else:
            return  # Backtest mode doesn't come through here

        if position.status == "open":
            await self.state_mgr.log_signal(signal, llm_result, "EXECUTED")
            await self.state_mgr.log_position_opened(position)
            await self.notifier.send_trade_opened(position, size_result)

            # Set cooldown on the strategy
            strategy = (self.strategy_engine.cascade
                       if signal.strategy_name == "cascade_reversion"
                       else self.strategy_engine.funding)
            cooldown = (self.config.cascade.cooldown_after_trade_min
                       if signal.strategy_name == "cascade_reversion"
                       else self.config.funding.cooldown_hours * 60)
            strategy.set_cooldown(signal.symbol, cooldown)
        else:
            await self.state_mgr.log_signal(signal, llm_result, f"FAILED: {position.status}")
            await self.notifier.send_alert(
                f"⚠️ Order failed for {signal.symbol}: {position.status}"
            )

    async def _handle_exit(self, position: Position, reason: str):
        """Close a position and log the result"""
        logger.info("Closing position", symbol=position.symbol, reason=reason)
        await self.executor.close_position(position, reason)
        await self.state_mgr.log_position_closed(position)
        await self.notifier.send_trade_closed(position)

        # Extended cooldown after loss
        if position.realised_pnl and position.realised_pnl < 0:
            strategy = (self.strategy_engine.cascade
                       if position.strategy_name == "cascade_reversion"
                       else self.strategy_engine.funding)
            cooldown = (self.config.cascade.cooldown_after_loss_min
                       if position.strategy_name == "cascade_reversion"
                       else self.config.funding.cooldown_hours * 60 * 2)
            strategy.set_cooldown(position.symbol, cooldown)

    async def _health_check_loop(self):
        """Run every 30 seconds. Verify all components are healthy."""
        while self._running:
            try:
                if not self.data_engine.is_healthy():
                    logger.warning("Data engine unhealthy")
                    await self.notifier.send_alert("⚠️ Data feed unhealthy")

                await self.risk_mgr.check_drawdown()
                await self.state_mgr.save_bot_state(
                    "last_heartbeat", str(int(time.time() * 1000))
                )
            except Exception as e:
                logger.error("Health check error", error=str(e))
            await asyncio.sleep(30)

    async def _equity_snapshot_loop(self):
        """Record equity every 5 minutes for drawdown tracking"""
        while self._running:
            try:
                equity = await self.state_mgr.get_current_equity()
                await self.state_mgr.save_equity_snapshot(equity)
            except Exception as e:
                logger.error("Equity snapshot error", error=str(e))
            await asyncio.sleep(300)

    async def _reconciliation_loop(self):
        """Reconcile local state with on-chain every 60 seconds"""
        while self._running:
            try:
                await self.executor.reconcile()
            except Exception as e:
                logger.error("Reconciliation error", error=str(e))
            await asyncio.sleep(60)

    async def _daily_summary_loop(self):
        """Send daily performance summary at configured hour"""
        while self._running:
            now = datetime.utcnow()
            target_hour = self.config.notifications.daily_summary_hour_utc
            if now.hour == target_hour and now.minute < 2:
                try:
                    await self.notifier.send_daily_summary(self.state_mgr)
                except Exception as e:
                    logger.error("Daily summary error", error=str(e))
                await asyncio.sleep(120)  # Don't send twice
            await asyncio.sleep(30)

    def _build_cross_asset_context(self, states, indicators, exclude_symbol):
        """Build summary of other assets for LLM context"""
        context = {}
        for sym, ind in indicators.items():
            if sym == exclude_symbol:
                continue
            state = states.get(sym)
            if not state:
                continue
            context[sym] = {
                "price": state.mid_price,
                "price_change_1h": ind.price_deviation_from_vwap_1h_pct,
                "funding_rate": ind.funding_rate_current,
                "oi_change_5m": ind.oi_change_5m_pct,
                "rsi_1h": ind.rsi_1h,
                "volume_spike": ind.volume_spike_multiple,
            }
        return context

    async def shutdown(self):
        """Graceful shutdown"""
        logger.info("Shutting down HyperAgent")
        self._running = False

        # Cancel background tasks
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

        # Save state
        await self.state_mgr.save_bot_state("shutdown_time", str(int(time.time()*1000)))
        await self.notifier.send_alert("🔴 HyperAgent shutting down")
        logger.info("Shutdown complete")


def main():
    """Entry point"""
    import argparse
    parser = argparse.ArgumentParser(description="HyperAgent Trading Bot")
    parser.add_argument("--mode", choices=["backtest","paper","testnet","live"])
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    # Use uvloop for performance on Linux
    if sys.platform != "win32":
        uvloop.install()

    agent = TradingAgent(config_path=args.config, mode_override=args.mode)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # Handle SIGTERM/SIGINT gracefully
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(agent.shutdown()))

    try:
        loop.run_until_complete(agent.start())
        loop.run_until_complete(asyncio.gather(*agent._tasks))
    except KeyboardInterrupt:
        loop.run_until_complete(agent.shutdown())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
```

---

## 2. PROJECT STRUCTURE & DEPENDENCIES

### 2.1 Directory Layout

```
hyperagent/
├── config/
│   ├── default.yaml              # Default configuration (all parameters)
│   ├── strategies/
│   │   ├── cascade_reversion.yaml # Strategy-specific params
│   │   └── funding_spike.yaml     # Strategy-specific params
│   ├── risk_profiles/
│   │   ├── conservative.yaml      # 0.5% per trade, 2% daily max
│   │   ├── moderate.yaml          # 1% per trade, 5% daily max
│   │   └── aggressive.yaml        # 2% per trade, 8% daily max
│   └── assets/
│       ├── btc.yaml               # BTC-specific parameters
│       └── eth.yaml               # ETH-specific parameters
├── src/
│   ├── __init__.py
│   ├── main.py                    # Entry point, event loop orchestration
│   ├── data_engine.py             # WebSocket + REST data management
│   ├── indicator_engine.py        # Technical indicator computation
│   ├── strategy_engine.py         # Signal detection logic
│   ├── strategies/
│   │   ├── __init__.py
│   │   ├── base_strategy.py       # Abstract base class
│   │   ├── cascade_reversion.py   # Liquidation cascade strategy
│   │   └── funding_spike.py       # Funding rate spike strategy
│   ├── llm_consultant.py          # Claude API integration
│   ├── risk_manager.py            # Position sizing + risk limits
│   ├── execution_engine.py        # Order management
│   ├── state_manager.py           # SQLite persistence + recovery
│   ├── notifier.py                # Telegram notifications
│   ├── config_manager.py          # YAML loading + validation + hot reload
│   └── utils/
│       ├── __init__.py
│       ├── logging_config.py      # Structured logging setup
│       ├── time_utils.py          # Timezone-aware time helpers
│       └── math_utils.py          # Safe division, rounding helpers
├── backtest/
│   ├── __init__.py
│   ├── backtest_engine.py         # Backtest orchestrator
│   ├── data_loader.py             # Historical data loading
│   ├── fill_simulator.py          # Simulated order fills with slippage model
│   ├── performance_analyser.py    # Metrics computation
│   ├── optimiser.py               # Parameter grid search + walk-forward
│   └── report_generator.py        # HTML/PDF backtest reports
├── data/
│   ├── historical/                # Downloaded candle data
│   ├── backtest_results/          # Saved backtest outputs
│   └── state/                     # Live state persistence (SQLite)
├── dashboard/
│   ├── app.py                     # Streamlit dashboard
│   ├── pages/
│   │   ├── live_status.py         # Current positions, P&L, signals
│   │   ├── backtest_lab.py        # Run backtests, view results
│   │   ├── parameter_tuner.py     # Adjust params, see impact
│   │   └── trade_journal.py       # Historical trades, analysis
│   └── components/
│       └── charts.py              # Plotly chart helpers
├── scripts/
│   ├── download_history.py        # Bulk historical data download
│   ├── run_backtest.py            # CLI backtest runner
│   ├── deploy.py                  # VPS deployment script
│   └── health_check.py            # External health monitoring
├── tests/
│   ├── unit/
│   │   ├── test_indicator_engine.py
│   │   ├── test_risk_manager.py
│   │   ├── test_strategy_cascade.py
│   │   ├── test_strategy_funding.py
│   │   ├── test_execution_engine.py
│   │   └── test_fill_simulator.py
│   ├── integration/
│   │   ├── test_data_engine_live.py
│   │   ├── test_full_signal_flow.py
│   │   └── test_testnet_execution.py
│   └── conftest.py                # Shared fixtures
├── docs/
│   ├── STRATEGY_SPEC.md           # Detailed strategy documentation
│   ├── RISK_RULES.md              # Risk management rules
│   ├── DEPLOYMENT.md              # Deployment guide
│   └── CONFIGURATION.md           # All config parameters explained
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── docker-compose.yaml
└── README.md
```

### 2.2 Dependencies

```
# requirements.txt

# Core
python>=3.11

# Hyperliquid
hyperliquid-python-sdk>=0.5.0
eth-account>=0.11.0

# Data & Indicators
pandas>=2.1.0
numpy>=1.26.0
pandas-ta>=0.3.14b

# Async
aiohttp>=3.9.0
websockets>=12.0

# LLM
anthropic>=0.40.0

# Persistence
aiosqlite>=0.19.0

# Configuration
pyyaml>=6.0
pydantic>=2.5.0
pydantic-settings>=2.1.0

# Notifications
python-telegram-bot>=20.7

# Backtesting & Analysis
plotly>=5.18.0
scipy>=1.12.0
scikit-learn>=1.4.0    # For walk-forward CV

# Dashboard
streamlit>=1.30.0

# Logging
structlog>=24.1.0

# Testing
pytest>=8.0.0
pytest-asyncio>=0.23.0
pytest-mock>=3.12.0

# Deployment
uvloop>=0.19.0         # Fast event loop (Linux only)
```

---

## 3. CONFIGURATION SYSTEM

### 3.1 Configuration Schema

The configuration is defined as a Pydantic model for validation. Every parameter has a type, default, valid range, and description. The system refuses to start with invalid configuration.

```python
# src/config_manager.py

from pydantic import BaseModel, Field, validator
from typing import Literal, Optional
from enum import Enum

class ExecutionMode(str, Enum):
    BACKTEST = "backtest"
    PAPER = "paper"
    TESTNET = "testnet"
    LIVE = "live"

class AssetConfig(BaseModel):
    """Per-asset configuration"""
    symbol: str                                          # e.g. "BTC", "ETH"
    enabled: bool = True
    max_leverage: float = Field(5.0, ge=1.0, le=20.0)   # Max leverage for this asset
    tick_size: float                                     # Minimum price increment
    lot_size: float                                      # Minimum size increment
    min_notional: float = 10.0                           # Minimum order value in USD
    slippage_estimate_bps: float = Field(5.0, ge=0.0)   # Expected slippage in basis points
    maker_fee_bps: float = 2.0                           # Maker fee in basis points
    taker_fee_bps: float = 3.5                           # Taker fee in basis points

class CascadeStrategyConfig(BaseModel):
    """Liquidation cascade mean reversion parameters"""
    enabled: bool = True
    # Detection thresholds
    price_deviation_pct: float = Field(3.0, ge=1.0, le=15.0,
        description="Min % price move from VWAP to trigger signal")
    price_deviation_window_sec: int = Field(600, ge=60, le=3600,
        description="Time window in seconds for price deviation measurement")
    volume_spike_multiple: float = Field(3.0, ge=1.5, le=20.0,
        description="Min multiple of rolling avg volume to confirm")
    volume_rolling_window_min: int = Field(60, ge=15, le=480,
        description="Rolling window in minutes for volume baseline")
    oi_drop_pct: float = Field(2.0, ge=0.5, le=10.0,
        description="Min % OI drop to confirm liquidation (THE critical filter)")
    oi_window_sec: int = Field(300, ge=60, le=900,
        description="Time window for OI drop measurement")
    funding_extreme_threshold: float = Field(0.01, ge=0.001, le=0.1,
        description="Funding rate threshold for 'extreme' classification (per hour)")
    # Entry
    entry_type: Literal["market", "limit"] = "limit"
    limit_offset_bps: float = Field(10.0, ge=0.0, le=100.0,
        description="Offset from current price for limit entries (basis points)")
    limit_timeout_sec: int = Field(30, ge=5, le=300,
        description="Cancel unfilled limit entry after this many seconds")
    # Exit
    take_profit_pct: float = Field(1.5, ge=0.3, le=10.0,
        description="TP as % of entry price — targets partial reversion of the cascade")
    stop_loss_pct: float = Field(2.0, ge=0.5, le=10.0,
        description="SL as % of entry price — placed beyond the wick extreme")
    trailing_stop_enabled: bool = False
    trailing_stop_activation_pct: float = Field(1.0, ge=0.3, le=5.0,
        description="Activate trailing stop after this % profit")
    trailing_stop_distance_pct: float = Field(0.5, ge=0.1, le=3.0,
        description="Trail distance as % from peak")
    max_hold_time_min: int = Field(240, ge=30, le=1440,
        description="Force close after this many minutes if neither TP nor SL hit")
    # Cooldown
    cooldown_after_trade_min: int = Field(30, ge=5, le=360,
        description="No new signals for this asset after a trade completes")
    cooldown_after_loss_min: int = Field(60, ge=15, le=720,
        description="Extended cooldown after a losing trade")

class FundingSpikeStrategyConfig(BaseModel):
    """Funding rate spike mean reversion parameters"""
    enabled: bool = True
    # Detection
    funding_spike_threshold: float = Field(0.03, ge=0.005, le=0.1,
        description="Funding rate per hour threshold to trigger signal")
    funding_sustained_hours: int = Field(2, ge=1, le=12,
        description="Funding must be elevated for at least this many hours")
    # Confirmation filters
    require_oi_elevated: bool = True
    oi_percentile_threshold: float = Field(80.0, ge=50.0, le=99.0,
        description="OI must be above this percentile of 7-day range")
    rsi_confirmation_enabled: bool = True
    rsi_overbought: float = Field(75.0, ge=65.0, le=90.0)
    rsi_oversold: float = Field(25.0, ge=10.0, le=35.0)
    rsi_timeframe: str = Field("1h", pattern=r"^(15m|30m|1h|4h)$")
    # Entry
    entry_type: Literal["market", "limit"] = "limit"
    limit_offset_bps: float = Field(15.0, ge=0.0, le=100.0)
    limit_timeout_sec: int = Field(120, ge=10, le=600)
    # Exit
    take_profit_pct: float = Field(2.5, ge=0.5, le=10.0)
    stop_loss_pct: float = Field(1.5, ge=0.5, le=10.0)
    max_hold_time_hours: int = Field(48, ge=4, le=168)
    # Cooldown
    cooldown_hours: int = Field(4, ge=1, le=48)

class RiskConfig(BaseModel):
    """Risk management parameters — these are HARD LIMITS"""
    max_risk_per_trade_pct: float = Field(1.0, ge=0.1, le=5.0,
        description="Max % of equity risked per trade (distance to SL × size)")
    max_position_pct_equity: float = Field(20.0, ge=5.0, le=50.0,
        description="Max notional position size as % of account equity")
    max_concurrent_positions: int = Field(2, ge=1, le=5,
        description="Maximum simultaneous open positions")
    max_daily_loss_pct: float = Field(3.0, ge=0.5, le=10.0,
        description="Stop trading for the day after losing this % of equity")
    max_weekly_loss_pct: float = Field(5.0, ge=1.0, le=15.0,
        description="Stop trading for the week after losing this %")
    max_drawdown_pct: float = Field(10.0, ge=3.0, le=25.0,
        description="KILL SWITCH — stop all trading if drawdown exceeds this")
    max_leverage: float = Field(5.0, ge=1.0, le=10.0,
        description="Absolute max leverage regardless of strategy request")
    min_equity_usd: float = Field(100.0, ge=10.0,
        description="Stop trading if equity falls below this absolute value")
    # LLM override limits
    llm_can_reduce_size: bool = True
    llm_can_skip_trade: bool = True
    llm_can_increase_size: bool = False   # NEVER let LLM increase beyond calculated size
    llm_max_size_reduction_pct: float = Field(50.0, ge=0.0, le=100.0)

class LLMConfig(BaseModel):
    """LLM consultation configuration"""
    enabled: bool = True
    model: str = "claude-sonnet-4-5-20250929"
    max_tokens: int = 1024
    temperature: float = Field(0.1, ge=0.0, le=1.0,
        description="Low temperature for consistent decisions")
    timeout_sec: int = Field(15, ge=5, le=60)
    fallback_on_timeout: Literal["skip", "take_reduced"] = "skip"
    fallback_on_error: Literal["skip", "take_reduced"] = "skip"
    max_cost_per_day_usd: float = Field(5.0, ge=0.0,
        description="Circuit breaker on LLM API spend")
    # Context window configuration
    include_recent_trades: int = Field(5, ge=0, le=20,
        description="Include N most recent trades in context")
    include_news_sentiment: bool = False  # Future: web search integration
    include_cross_asset_context: bool = True

class NotificationConfig(BaseModel):
    """Telegram notification settings"""
    enabled: bool = True
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    # What to notify
    on_signal_detected: bool = True
    on_trade_opened: bool = True
    on_trade_closed: bool = True
    on_daily_summary: bool = True
    on_error: bool = True
    on_kill_switch: bool = True
    daily_summary_hour_utc: int = Field(0, ge=0, le=23)

class AppConfig(BaseModel):
    """Root configuration"""
    mode: ExecutionMode = ExecutionMode.TESTNET
    # Assets to trade
    assets: list[AssetConfig] = [
        AssetConfig(symbol="BTC", tick_size=0.1, lot_size=0.001),
        AssetConfig(symbol="ETH", tick_size=0.01, lot_size=0.01),
    ]
    # Strategies
    cascade: CascadeStrategyConfig = CascadeStrategyConfig()
    funding: FundingSpikeStrategyConfig = FundingSpikeStrategyConfig()
    # Risk
    risk: RiskConfig = RiskConfig()
    # LLM
    llm: LLMConfig = LLMConfig()
    # Notifications
    notifications: NotificationConfig = NotificationConfig()
    # Data
    oi_poll_interval_sec: int = Field(5, ge=3, le=30)
    candle_intervals: list[str] = ["1m", "5m", "15m", "1h", "4h"]
    # Logging
    log_level: str = "INFO"
    log_file: str = "logs/agent.log"
    # State
    state_db_path: str = "data/state/agent.db"
```

### 3.2 Configuration Loading

```python
# src/config_manager.py (continued)

import yaml
from pathlib import Path
from watchdog.observers import Observer  # for hot-reload

class ConfigManager:
    """
    Loads configuration from YAML files with overlay support.
    Load order: default.yaml → strategy/*.yaml → risk_profile → env vars → CLI args
    Later values override earlier ones.
    Supports hot-reload of non-critical parameters (e.g., TP/SL levels).
    """

    def __init__(self, config_dir: Path = Path("config")):
        self.config_dir = config_dir
        self._config: AppConfig | None = None
        self._callbacks: list[callable] = []

    def load(self, profile: str = "moderate", overrides: dict = None) -> AppConfig:
        """
        Load and validate configuration.
        1. Load config/default.yaml
        2. Overlay strategy configs from config/strategies/
        3. Overlay risk profile from config/risk_profiles/{profile}.yaml
        4. Apply environment variable overrides (HYPERAGENT_MODE, HYPERAGENT_MAX_LEVERAGE, etc.)
        5. Apply CLI argument overrides
        6. Validate with Pydantic
        """
        # Implementation: merge dicts, construct AppConfig, validate
        pass

    def on_change(self, callback: callable):
        """Register callback for hot-reload events. Only non-critical params reload."""
        self._callbacks.append(callback)

    HOT_RELOADABLE = {
        "cascade.take_profit_pct", "cascade.stop_loss_pct",
        "cascade.trailing_stop_enabled", "cascade.trailing_stop_distance_pct",
        "funding.take_profit_pct", "funding.stop_loss_pct",
        "notifications.*",
    }

    NON_RELOADABLE = {
        "mode", "risk.max_drawdown_pct", "risk.min_equity_usd",
        # These require restart for safety
    }
```

---

## 4. DATA ENGINE

The data engine is the foundation. It maintains a real-time local copy of all market data and provides a clean interface for other modules. It must handle WebSocket disconnections gracefully and never serve stale data.

### 4.1 Data Structures

```python
# src/data_engine.py

from dataclasses import dataclass, field
from collections import deque
from decimal import Decimal
import time

@dataclass
class Candle:
    """Single OHLCV candle"""
    timestamp: int           # Open time in ms
    open: float
    high: float
    low: float
    close: float
    volume: float            # Base currency volume
    num_trades: int
    closed: bool = False     # True when candle is finalised

@dataclass
class OISnapshot:
    """Open interest snapshot at a point in time"""
    timestamp: int
    open_interest: float     # In base currency units (e.g., BTC)
    notional_oi: float       # OI × price (USD value)

@dataclass
class FundingSnapshot:
    """Funding rate snapshot"""
    timestamp: int
    funding_rate: float      # Per-hour rate (1/8 of displayed 8h rate)
    premium: float
    oracle_price: float
    mark_price: float

@dataclass
class TradeUpdate:
    """Single trade from WebSocket"""
    timestamp: int
    price: float
    size: float
    side: str                # "B" or "A" (buy or sell — Hyperliquid convention)
    trade_id: int

@dataclass
class AssetState:
    """Complete real-time state for one asset"""
    symbol: str

    # Price data
    mid_price: float = 0.0
    best_bid: float = 0.0
    best_ask: float = 0.0
    spread_bps: float = 0.0
    last_trade_price: float = 0.0
    last_update_ms: int = 0

    # Candles — keyed by interval, each a deque of Candle objects
    candles: dict[str, deque[Candle]] = field(default_factory=dict)
    # Max candles to retain per interval:
    # 1m: 1440 (24h), 5m: 576 (48h), 15m: 384 (4d), 1h: 336 (14d), 4h: 180 (30d)

    # Volume tracking — rolling window of trades for real-time volume computation
    recent_trades: deque[TradeUpdate] = field(
        default_factory=lambda: deque(maxlen=10000))

    # Open interest timeseries — built from REST polling
    oi_history: deque[OISnapshot] = field(
        default_factory=lambda: deque(maxlen=720))  # 1 hour at 5s intervals

    # Funding rate timeseries
    funding_history: deque[FundingSnapshot] = field(
        default_factory=lambda: deque(maxlen=168))  # 7 days of hourly data

    # L2 order book snapshot (top N levels)
    bids: list[tuple[float, float]] = field(default_factory=list)  # [(price, size), ...]
    asks: list[tuple[float, float]] = field(default_factory=list)

    def is_fresh(self, max_age_ms: int = 5000) -> bool:
        """Check if data is fresh enough for trading decisions"""
        return (int(time.time() * 1000) - self.last_update_ms) < max_age_ms

    def get_rolling_volume(self, window_sec: int) -> float:
        """Compute volume over rolling window from recent trades"""
        cutoff = int(time.time() * 1000) - (window_sec * 1000)
        return sum(t.size for t in self.recent_trades if t.timestamp >= cutoff)

    def get_vwap(self, window_sec: int) -> float:
        """Compute VWAP over rolling window"""
        cutoff = int(time.time() * 1000) - (window_sec * 1000)
        trades_in_window = [t for t in self.recent_trades if t.timestamp >= cutoff]
        if not trades_in_window:
            return self.mid_price
        total_value = sum(t.price * t.size for t in trades_in_window)
        total_volume = sum(t.size for t in trades_in_window)
        return total_value / total_volume if total_volume > 0 else self.mid_price

    def get_oi_change_pct(self, window_sec: int) -> float | None:
        """
        Compute % change in OI over window.
        Returns None if insufficient data.
        THIS IS THE CRITICAL SIGNAL for cascade detection.
        """
        if len(self.oi_history) < 2:
            return None
        cutoff = int(time.time() * 1000) - (window_sec * 1000)
        # Find earliest OI snapshot within window
        earliest = None
        for snap in self.oi_history:
            if snap.timestamp >= cutoff:
                earliest = snap
                break
        if earliest is None or earliest.open_interest == 0:
            return None
        latest = self.oi_history[-1]
        return ((latest.open_interest - earliest.open_interest)
                / earliest.open_interest) * 100

    def get_current_funding_rate(self) -> float | None:
        """Get most recent funding rate (per hour)"""
        if not self.funding_history:
            return None
        return self.funding_history[-1].funding_rate

    def get_funding_sustained_hours(self, threshold: float) -> int:
        """Count consecutive hours funding has been above threshold"""
        count = 0
        for snap in reversed(list(self.funding_history)):
            if abs(snap.funding_rate) >= threshold:
                count += 1
            else:
                break
        return count
```

### 4.2 Data Engine Class

```python
class DataEngine:
    """
    Manages all data feeds. Owns WebSocket connections and REST polling.
    Provides AssetState objects to other modules.

    CRITICAL IMPLEMENTATION NOTES:
    - WebSocket disconnections WILL happen. Handle reconnection with exponential backoff.
    - On reconnect, the snapshot ack contains missed data — process it.
    - REST polling for OI must continue even during WS reconnection.
    - All timestamps must be in UTC milliseconds.
    - Log every disconnection and data gap for post-analysis.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.assets: dict[str, AssetState] = {}
        self._ws_connected: bool = False
        self._oi_poller_task: asyncio.Task | None = None

    async def start(self):
        """
        1. Initialise AssetState for each configured asset
        2. Fetch initial candle history via REST (candleSnapshot)
        3. Fetch initial funding history via REST (fundingHistory)
        4. Fetch initial OI + funding snapshot via REST (metaAndAssetCtxs)
        5. Start WebSocket subscriptions:
           - 'allMids' for real-time mid prices
           - 'trades' per asset for trade feed
           - 'candle' per asset per interval for candle updates
           - 'l2Book' per asset for order book
           - 'userEvents' for fill notifications
        6. Start OI polling task (every config.oi_poll_interval_sec)
        7. Start funding polling task (every 60 seconds)
        """
        pass

    async def _ws_message_handler(self, message: dict):
        """Route incoming WS messages to appropriate handlers"""
        channel = message.get("channel")
        if channel == "allMids":
            self._handle_mids_update(message["data"])
        elif channel == "trades":
            self._handle_trades_update(message["data"])
        elif channel == "candle":
            self._handle_candle_update(message["data"])
        elif channel == "l2Book":
            self._handle_book_update(message["data"])
        elif channel == "user":
            self._handle_user_event(message["data"])

    async def _poll_oi_and_meta(self):
        """
        Poll metaAndAssetCtxs every N seconds.
        Extract openInterest and funding for each asset.
        Append to oi_history and funding_history deques.

        This is a REST call with weight 2, at 5s interval = 24/min = 48 weight/min.
        Well within the 1200/min budget.
        """
        while True:
            try:
                # POST to /info with {"type": "metaAndAssetCtxs"}
                # Parse response: list of asset contexts
                # For each asset: extract openInterest, funding, markPx, oraclePx
                # Create OISnapshot and FundingSnapshot, append to deques
                pass
            except Exception as e:
                logger.error(f"OI poll failed: {e}")
            await asyncio.sleep(self.config.oi_poll_interval_sec)

    async def _handle_reconnection(self):
        """
        On WS disconnect:
        1. Log disconnection time
        2. Exponential backoff: 1s, 2s, 4s, 8s, ... max 60s
        3. On reconnect, subscriptions automatically re-established by SDK
        4. Process snapshot acks to fill any data gaps
        5. If gap > 60s, also do REST backfill of missed candles
        6. Set self._ws_connected = True only after data is consistent
        """
        pass

    def get_state(self, symbol: str) -> AssetState | None:
        """Get current state for an asset. Returns None if not found."""
        return self.assets.get(symbol)

    def is_healthy(self) -> bool:
        """
        Health check. Returns False if:
        - WebSocket disconnected for > 30 seconds
        - Any asset's data is stale (> 10 seconds old)
        - OI poller hasn't run in > 30 seconds
        """
        pass
```

### 4.3 Historical Data Downloader

```python
# scripts/download_history.py

"""
Downloads historical candle data from Hyperliquid for backtesting.

Usage:
    python scripts/download_history.py --symbols BTC ETH --intervals 1m 5m 15m 1h 4h \
        --start 2024-01-01 --end 2025-01-01 --output data/historical/

Implementation:
    - Use candleSnapshot REST endpoint
    - Paginate: each request returns max 5000 candles
    - Rate limit: weight 20 per request + 1 per 60 items = ~100 weight per request
    - At 1200/min budget, can do ~12 requests/min
    - Store as Parquet files: data/historical/{symbol}_{interval}.parquet
    - Columns: timestamp, open, high, low, close, volume, num_trades
    - Also download funding history: data/historical/{symbol}_funding.parquet
    - Also download: data/historical/{symbol}_oi.parquet (from metaAndAssetCtxs snapshots)

NOTE ON OI HISTORY:
    Hyperliquid does NOT provide historical OI via REST.
    Options:
    a) Use Amberdata or Coinalyze APIs (paid, but have HL OI history)
    b) Start recording OI now via the poller, build up your own dataset
    c) For backtesting, proxy OI data from Binance/Bybit for the same assets
       (correlated but not identical — document this limitation)
    d) Hyperliquid S3 bucket has block-level data that includes positions,
       from which OI could theoretically be reconstructed

    RECOMMENDATION: Use option (b) going forward, option (c) for initial backtests.
    This is the single biggest data limitation for backtesting the cascade strategy.
"""
```

---

## 5. INDICATOR ENGINE

### 5.1 Indicator Computation

```python
# src/indicator_engine.py

import pandas as pd
import pandas_ta as ta
import numpy as np
from dataclasses import dataclass

@dataclass
class IndicatorSet:
    """All computed indicators for an asset at current time"""
    symbol: str
    timestamp: int

    # VWAP (from trade feed, not candles — more accurate)
    vwap_10m: float | None = None
    vwap_30m: float | None = None
    vwap_1h: float | None = None

    # Price deviation from VWAP
    price_deviation_from_vwap_10m_pct: float | None = None
    price_deviation_from_vwap_1h_pct: float | None = None

    # RSI (multiple timeframes)
    rsi_15m: float | None = None
    rsi_1h: float | None = None
    rsi_4h: float | None = None

    # ATR (for volatility-adjusted sizing and stop placement)
    atr_1h: float | None = None
    atr_4h: float | None = None
    atr_1h_percentile_7d: float | None = None  # Where current ATR sits vs 7d range

    # Volume
    volume_1m: float | None = None       # Current 1-minute volume
    volume_rolling_avg_1h: float | None = None  # Average 1-minute volume over last hour
    volume_spike_multiple: float | None = None  # current / avg

    # OI (from REST poller)
    oi_current: float | None = None
    oi_change_5m_pct: float | None = None
    oi_change_15m_pct: float | None = None
    oi_percentile_7d: float | None = None  # Where current OI sits vs 7d range

    # Funding
    funding_rate_current: float | None = None       # Per hour
    funding_rate_annualised: float | None = None     # × 8760
    funding_sustained_hours: int | None = None       # Hours above threshold
    funding_direction: str | None = None             # "longs_pay" or "shorts_pay"

    # Spread / Liquidity
    spread_bps: float | None = None
    book_depth_bid_1pct: float | None = None  # Total bid size within 1% of mid
    book_depth_ask_1pct: float | None = None

    # Bollinger Bands (for mean reversion context)
    bb_upper_1h: float | None = None
    bb_lower_1h: float | None = None
    bb_pct_1h: float | None = None  # Where price sits in band (0=lower, 1=upper)

class IndicatorEngine:
    """
    Computes indicators from AssetState.
    Called on every significant data update.

    Design: indicators are computed from the AssetState's candle deques and
    trade deques. The engine does NOT maintain its own state beyond what
    AssetState provides. This ensures backtest/live consistency.
    """

    def __init__(self, config: AppConfig):
        self.config = config

    def compute(self, state: AssetState) -> IndicatorSet:
        """
        Compute all indicators for an asset.
        Called:
        - On every new 1-minute candle close
        - On every OI poll update
        - On significant price moves (>0.5% in 1 minute)
        """
        indicators = IndicatorSet(
            symbol=state.symbol,
            timestamp=int(time.time() * 1000)
        )

        # VWAP from trade feed
        indicators.vwap_10m = state.get_vwap(600)
        indicators.vwap_30m = state.get_vwap(1800)
        indicators.vwap_1h = state.get_vwap(3600)

        # Price deviation from VWAP
        if indicators.vwap_10m and state.mid_price:
            indicators.price_deviation_from_vwap_10m_pct = (
                (state.mid_price - indicators.vwap_10m) / indicators.vwap_10m * 100
            )
        if indicators.vwap_1h and state.mid_price:
            indicators.price_deviation_from_vwap_1h_pct = (
                (state.mid_price - indicators.vwap_1h) / indicators.vwap_1h * 100
            )

        # RSI from candles
        indicators.rsi_15m = self._compute_rsi(state.candles.get("15m"), 14)
        indicators.rsi_1h = self._compute_rsi(state.candles.get("1h"), 14)
        indicators.rsi_4h = self._compute_rsi(state.candles.get("4h"), 14)

        # ATR from candles
        indicators.atr_1h = self._compute_atr(state.candles.get("1h"), 14)
        indicators.atr_4h = self._compute_atr(state.candles.get("4h"), 14)

        # Volume metrics
        indicators.volume_1m = state.get_rolling_volume(60)
        avg_vol = state.get_rolling_volume(3600) / 60  # avg per minute over 1h
        indicators.volume_rolling_avg_1h = avg_vol
        if avg_vol > 0:
            indicators.volume_spike_multiple = indicators.volume_1m / avg_vol

        # OI metrics
        indicators.oi_current = (
            state.oi_history[-1].open_interest if state.oi_history else None
        )
        indicators.oi_change_5m_pct = state.get_oi_change_pct(300)
        indicators.oi_change_15m_pct = state.get_oi_change_pct(900)

        # Funding
        indicators.funding_rate_current = state.get_current_funding_rate()
        if indicators.funding_rate_current is not None:
            indicators.funding_rate_annualised = indicators.funding_rate_current * 8760
            indicators.funding_sustained_hours = state.get_funding_sustained_hours(
                self.config.funding.funding_spike_threshold
            )
            indicators.funding_direction = (
                "longs_pay" if indicators.funding_rate_current > 0 else "shorts_pay"
            )

        # Spread
        if state.best_bid and state.best_ask:
            indicators.spread_bps = (
                (state.best_ask - state.best_bid) / state.mid_price * 10000
            )

        # Book depth
        indicators.book_depth_bid_1pct = self._compute_book_depth(
            state.bids, state.mid_price, 0.01
        )
        indicators.book_depth_ask_1pct = self._compute_book_depth(
            state.asks, state.mid_price, 0.01
        )

        # Bollinger Bands
        bb = self._compute_bollinger(state.candles.get("1h"), 20, 2.0)
        if bb:
            indicators.bb_upper_1h, indicators.bb_lower_1h, indicators.bb_pct_1h = bb

        return indicators

    @staticmethod
    def _compute_rsi(candles: deque[Candle] | None, period: int) -> float | None:
        """Compute RSI from candle deque. Returns None if insufficient data."""
        if not candles or len(candles) < period + 1:
            return None
        closes = pd.Series([c.close for c in candles])
        rsi = ta.rsi(closes, length=period)
        return float(rsi.iloc[-1]) if rsi is not None and not rsi.empty else None

    @staticmethod
    def _compute_atr(candles: deque[Candle] | None, period: int) -> float | None:
        """Compute ATR from candle deque."""
        if not candles or len(candles) < period + 1:
            return None
        df = pd.DataFrame([
            {"high": c.high, "low": c.low, "close": c.close} for c in candles
        ])
        atr = ta.atr(df["high"], df["low"], df["close"], length=period)
        return float(atr.iloc[-1]) if atr is not None and not atr.empty else None

    @staticmethod
    def _compute_bollinger(
        candles: deque[Candle] | None, period: int, std_dev: float
    ) -> tuple[float, float, float] | None:
        """Returns (upper, lower, pct_b) or None"""
        if not candles or len(candles) < period:
            return None
        closes = pd.Series([c.close for c in candles])
        bb = ta.bbands(closes, length=period, std=std_dev)
        if bb is None or bb.empty:
            return None
        upper = float(bb.iloc[-1, 0])  # BBU
        mid = float(bb.iloc[-1, 1])    # BBM
        lower = float(bb.iloc[-1, 2])  # BBL
        current = float(closes.iloc[-1])
        pct = (current - lower) / (upper - lower) if upper != lower else 0.5
        return upper, lower, pct

    @staticmethod
    def _compute_book_depth(
        levels: list[tuple[float, float]], mid: float, depth_pct: float
    ) -> float:
        """Sum of size within depth_pct of mid price"""
        threshold = mid * depth_pct
        return sum(
            size for price, size in levels
            if abs(price - mid) <= threshold
        )
```

---

## 5B. MARKET REGIME DETECTOR

A real trader never applies the same strategy blindly in all conditions. Cascade mean reversion works brilliantly in range-bound markets with periodic liquidation events, but can get destroyed in a sustained trend where "cascades" are actually the start of a larger move. The regime detector classifies current market conditions and adjusts strategy behaviour accordingly.

### 5B.1 Regime Classification

```python
# src/regime_detector.py

from enum import Enum
from dataclasses import dataclass

class MarketRegime(str, Enum):
    """
    Market regime classifications.
    Each regime adjusts strategy parameters and position sizing.
    """
    TRENDING_UP = "trending_up"         # Strong uptrend, funding positive
    TRENDING_DOWN = "trending_down"     # Strong downtrend, funding negative
    RANGING = "ranging"                 # Sideways, ideal for mean reversion
    HIGH_VOLATILITY = "high_volatility" # Extreme vol, wicks everywhere
    LOW_VOLATILITY = "low_volatility"   # Compression, breakout imminent
    CAPITULATION = "capitulation"       # Massive OI flush, potential bottom

@dataclass
class RegimeState:
    """Current regime assessment"""
    regime: MarketRegime
    confidence: float          # 0-1, how confident is the classification
    duration_hours: float      # How long has this regime persisted
    transition_probability: float  # Probability of regime change (higher = less stable)

    # Regime-specific adjustments applied to strategies
    cascade_size_multiplier: float = 1.0   # Scale position size
    cascade_enabled: bool = True            # Allow cascade signals
    funding_size_multiplier: float = 1.0
    funding_enabled: bool = True
    aggressive_tp: bool = False             # Use wider TP targets
    tight_sl: bool = False                  # Use tighter SL

class RegimeDetector:
    """
    Classifies current market regime using multiple indicators.

    METHOD:
    1. Trend detection: 20-period EMA slope on 4H candles
       - Slope > threshold → trending (direction from sign)
       - Slope near zero → ranging
    2. Volatility classification: ATR percentile vs 30-day range
       - > 80th percentile → high volatility
       - < 20th percentile → low volatility
    3. Capitulation detection: OI drop > 10% in 24h + extreme funding
    4. Combine signals with priority: capitulation > trend > volatility

    REGIME STRATEGY ADJUSTMENTS:

    ┌────────────────────┬───────────────┬───────────────┬──────────────┐
    │ Regime             │ Cascade       │ Funding       │ Sizing       │
    ├────────────────────┼───────────────┼───────────────┼──────────────┤
    │ RANGING            │ ✅ Full size  │ ✅ Full size  │ 100% normal  │
    │ (ideal conditions) │ Normal params │ Normal params │              │
    ├────────────────────┼───────────────┼───────────────┼──────────────┤
    │ TRENDING_UP        │ ⚠️ LONG only │ ✅ Short bias │ 75% cascade  │
    │                    │ Skip shorts   │ (fade longs)  │ 100% funding │
    ├────────────────────┼───────────────┼───────────────┼──────────────┤
    │ TRENDING_DOWN      │ ⚠️ SHORT only│ ✅ Long bias  │ 75% cascade  │
    │                    │ Skip longs    │ (fade shorts) │ 100% funding │
    ├────────────────────┼───────────────┼───────────────┼──────────────┤
    │ HIGH_VOLATILITY    │ ✅ Wide TP/SL│ ⚠️ Half size │ 60% both     │
    │ (big wicks both    │ 1.5x TP, SL  │ Rapid funding │ Wider stops  │
    │  ways)             │              │ changes       │              │
    ├────────────────────┼───────────────┼───────────────┼──────────────┤
    │ LOW_VOLATILITY     │ ❌ Disabled  │ ❌ Disabled   │ 0% (no trade)│
    │ (compression phase)│ No cascades   │ Low funding   │ Wait for     │
    │                    │ in quiet mkt  │ in quiet mkt  │ breakout     │
    ├────────────────────┼───────────────┼───────────────┼──────────────┤
    │ CAPITULATION       │ ✅ LONG only │ ✅ LONG only  │ 50% both     │
    │ (panic event)      │ Wide SL, big │ Funding at    │ High risk of │
    │                    │ TP potential  │ extreme       │ continuation │
    └────────────────────┴───────────────┴───────────────┴──────────────┘

    The regime detector is consulted BEFORE signal evaluation.
    It pre-filters and adjusts parameters, reducing the strategy engine's
    false positive rate by ~30% based on historical analysis.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self._current_regime: RegimeState | None = None
        self._history: deque[RegimeState] = deque(maxlen=168)  # 7 days hourly

    def classify(self, states: dict[str, AssetState],
                 indicators: dict[str, IndicatorSet]) -> RegimeState:
        """
        Classify current market regime.
        Uses BTC as the primary regime indicator (market leader).

        Called every 5 minutes (not on every tick — regime changes slowly).
        """
        btc = indicators.get("BTC")
        if not btc:
            return RegimeState(
                regime=MarketRegime.RANGING, confidence=0.5,
                duration_hours=0, transition_probability=0.5
            )

        btc_state = states.get("BTC")

        # --- Capitulation check (highest priority) ---
        oi_change_24h = self._get_oi_change_24h(btc_state)
        if (oi_change_24h is not None and oi_change_24h < -10.0 and
            btc and btc.funding_rate_current and
            abs(btc.funding_rate_current) > 0.05):
            return self._make_regime(MarketRegime.CAPITULATION, 0.85)

        # --- Trend detection via EMA slope ---
        ema_slope = self._compute_ema_slope(btc_state, period=20, timeframe="4h")
        trend_threshold = 0.002  # 0.2% per candle slope

        # --- Volatility classification ---
        vol_percentile = btc.atr_1h_percentile_7d if btc else None

        # --- Classification logic ---
        if ema_slope is not None and abs(ema_slope) > trend_threshold:
            if ema_slope > 0:
                regime = MarketRegime.TRENDING_UP
            else:
                regime = MarketRegime.TRENDING_DOWN
            confidence = min(abs(ema_slope) / (trend_threshold * 3), 1.0)
        elif vol_percentile is not None and vol_percentile > 80:
            regime = MarketRegime.HIGH_VOLATILITY
            confidence = (vol_percentile - 80) / 20
        elif vol_percentile is not None and vol_percentile < 20:
            regime = MarketRegime.LOW_VOLATILITY
            confidence = (20 - vol_percentile) / 20
        else:
            regime = MarketRegime.RANGING
            confidence = 0.7

        return self._make_regime(regime, confidence)

    def get_strategy_adjustments(self, regime: RegimeState) -> dict:
        """
        Return parameter adjustments based on regime.
        These are applied as multipliers/overrides to strategy config.
        """
        adjustments = {
            MarketRegime.RANGING: {
                "cascade_size_mult": 1.0, "cascade_enabled": True,
                "cascade_direction_filter": None,  # Both directions
                "funding_size_mult": 1.0, "funding_enabled": True,
                "tp_multiplier": 1.0, "sl_multiplier": 1.0,
            },
            MarketRegime.TRENDING_UP: {
                "cascade_size_mult": 0.75, "cascade_enabled": True,
                "cascade_direction_filter": "long",  # Only long cascades
                "funding_size_mult": 1.0, "funding_enabled": True,
                "tp_multiplier": 1.2, "sl_multiplier": 1.0,
            },
            MarketRegime.TRENDING_DOWN: {
                "cascade_size_mult": 0.75, "cascade_enabled": True,
                "cascade_direction_filter": "short",
                "funding_size_mult": 1.0, "funding_enabled": True,
                "tp_multiplier": 1.2, "sl_multiplier": 1.0,
            },
            MarketRegime.HIGH_VOLATILITY: {
                "cascade_size_mult": 0.6, "cascade_enabled": True,
                "cascade_direction_filter": None,
                "funding_size_mult": 0.5, "funding_enabled": True,
                "tp_multiplier": 1.5, "sl_multiplier": 1.5,
            },
            MarketRegime.LOW_VOLATILITY: {
                "cascade_size_mult": 0.0, "cascade_enabled": False,
                "cascade_direction_filter": None,
                "funding_size_mult": 0.0, "funding_enabled": False,
                "tp_multiplier": 1.0, "sl_multiplier": 1.0,
            },
            MarketRegime.CAPITULATION: {
                "cascade_size_mult": 0.5, "cascade_enabled": True,
                "cascade_direction_filter": "long",
                "funding_size_mult": 0.5, "funding_enabled": True,
                "tp_multiplier": 2.0, "sl_multiplier": 1.5,
            },
        }
        return adjustments.get(regime.regime, adjustments[MarketRegime.RANGING])
```

---

## 6. STRATEGY ENGINE

### 6.1 Base Strategy Interface

```python
# src/strategies/base_strategy.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

class SignalDirection(str, Enum):
    LONG = "long"
    SHORT = "short"

class SignalGrade(str, Enum):
    """Signal quality grade — affects position sizing"""
    A = "A"    # All confirmations present, textbook setup
    B = "B"    # Most confirmations present, minor concern
    C = "C"    # Minimum criteria met, some ambiguity

@dataclass
class Signal:
    """
    Represents a detected trading signal.
    Created by strategy, consumed by risk manager and execution engine.
    """
    strategy_name: str                    # "cascade_reversion" or "funding_spike"
    symbol: str
    direction: SignalDirection
    grade: SignalGrade
    timestamp: int

    # Prices
    entry_price: float                    # Suggested entry price
    stop_loss_price: float                # Required SL price
    take_profit_price: float              # Required TP price
    risk_reward_ratio: float              # Pre-computed R:R

    # Context for LLM and logging
    trigger_reasons: list[str]            # Human-readable list of why signal fired
    indicator_snapshot: dict              # Key indicator values at signal time
    raw_indicators: 'IndicatorSet'        # Full indicator set

    # Optional
    suggested_leverage: float = 1.0
    max_hold_time_min: int = 240
    urgency: str = "normal"               # "immediate" for cascades, "normal" for funding

class BaseStrategy(ABC):
    """Abstract base class for all strategies"""

    @abstractmethod
    def evaluate(
        self, state: AssetState, indicators: IndicatorSet
    ) -> Signal | None:
        """
        Evaluate current market state and indicators.
        Returns a Signal if entry conditions are met, None otherwise.

        MUST be deterministic given the same inputs (for backtest consistency).
        MUST NOT have side effects.
        MUST NOT call external APIs.
        """
        pass

    @abstractmethod
    def should_exit(
        self, state: AssetState, indicators: IndicatorSet, position: 'Position'
    ) -> tuple[bool, str]:
        """
        Evaluate if an existing position should be closed.
        Returns (should_exit: bool, reason: str)
        Note: TP/SL are handled by Hyperliquid natively.
        This handles additional exit logic (time-based, indicator-based).
        """
        pass

    @abstractmethod
    def is_in_cooldown(self, symbol: str) -> bool:
        """Check if strategy is in cooldown for this symbol"""
        pass
```

### 6.2 Liquidation Cascade Mean Reversion Strategy

```python
# src/strategies/cascade_reversion.py

class CascadeReversionStrategy(BaseStrategy):
    """
    Detects liquidation cascade events and enters counter-trend for mean reversion.

    SIGNAL LOGIC (ALL conditions must be true):
    1. Price has deviated >= X% from 10-minute VWAP within the detection window
    2. Volume in last 1 minute >= Y× the 1-hour rolling average
    3. OI has DROPPED >= Z% in last 5 minutes (THE critical filter)
    4. Spread is not excessively wide (< 20 bps for BTC, < 40 bps for ETH)

    OPTIONAL CONFIRMATIONS (improve grade but not required):
    - Funding rate at extreme (confirms crowded positioning pre-cascade)
    - RSI 15m at extreme (< 15 for longs, > 85 for shorts)
    - Book depth thinning on the move side

    DIRECTION:
    - If price dropped sharply + OI dropped → LONG (buy the liquidation dip)
    - If price spiked sharply + OI dropped → SHORT (sell the liquidation squeeze)

    STOP LOSS PLACEMENT:
    - Beyond the extreme of the current move + buffer
    - Specifically: if going long after a drop, SL = lowest price in window × (1 - buffer%)

    TAKE PROFIT:
    - Partial reversion: entry + (VWAP - entry) × reversion_fraction
    - Default targets 40-60% reversion of the move

    GRADING:
    - Grade A: All 4 core + at least 2 optional confirmations
    - Grade B: All 4 core + at least 1 optional confirmation
    - Grade C: All 4 core conditions only
    """

    def __init__(self, config: CascadeStrategyConfig):
        self.config = config
        self._cooldowns: dict[str, int] = {}  # symbol -> cooldown_expires_ms

    def evaluate(self, state: AssetState, indicators: IndicatorSet) -> Signal | None:
        if not self.config.enabled:
            return None
        if self.is_in_cooldown(state.symbol):
            return None
        if not state.is_fresh(max_age_ms=3000):
            return None

        # === CORE CONDITION 1: Price deviation from VWAP ===
        dev = indicators.price_deviation_from_vwap_10m_pct
        if dev is None:
            return None
        if abs(dev) < self.config.price_deviation_pct:
            return None

        direction = SignalDirection.LONG if dev < 0 else SignalDirection.SHORT

        # === CORE CONDITION 2: Volume spike ===
        if (indicators.volume_spike_multiple is None or
            indicators.volume_spike_multiple < self.config.volume_spike_multiple):
            return None

        # === CORE CONDITION 3: OI DROP (the critical filter) ===
        oi_change = indicators.oi_change_5m_pct
        if oi_change is None:
            return None
        if oi_change > -self.config.oi_drop_pct:
            # OI is NOT dropping sufficiently — this is NOT a liquidation cascade
            # This is genuine selling/buying — DO NOT TRADE
            return None

        # === CORE CONDITION 4: Spread check ===
        max_spread = 20.0 if state.symbol == "BTC" else 40.0
        if indicators.spread_bps is None or indicators.spread_bps > max_spread:
            return None

        # === OPTIONAL CONFIRMATIONS (for grading) ===
        confirmations = 0
        trigger_reasons = [
            f"Price deviation: {dev:.2f}% from 10m VWAP",
            f"Volume spike: {indicators.volume_spike_multiple:.1f}x average",
            f"OI drop: {oi_change:.2f}% in 5 minutes",
        ]

        # Funding confirmation
        if indicators.funding_rate_current is not None:
            if direction == SignalDirection.LONG and indicators.funding_rate_current > self.config.funding_extreme_threshold:
                confirmations += 1
                trigger_reasons.append(
                    f"Funding extreme: {indicators.funding_rate_current:.5f}/hr (longs were paying)")
            elif direction == SignalDirection.SHORT and indicators.funding_rate_current < -self.config.funding_extreme_threshold:
                confirmations += 1
                trigger_reasons.append(
                    f"Funding extreme: {indicators.funding_rate_current:.5f}/hr (shorts were paying)")

        # RSI confirmation
        if indicators.rsi_15m is not None:
            if direction == SignalDirection.LONG and indicators.rsi_15m < 15:
                confirmations += 1
                trigger_reasons.append(f"RSI 15m extreme: {indicators.rsi_15m:.1f}")
            elif direction == SignalDirection.SHORT and indicators.rsi_15m > 85:
                confirmations += 1
                trigger_reasons.append(f"RSI 15m extreme: {indicators.rsi_15m:.1f}")

        # Book depth confirmation (thinning on move side)
        if direction == SignalDirection.LONG and indicators.book_depth_bid_1pct is not None:
            if indicators.book_depth_ask_1pct and indicators.book_depth_bid_1pct:
                ratio = indicators.book_depth_bid_1pct / max(indicators.book_depth_ask_1pct, 0.001)
                if ratio < 0.3:  # Bids much thinner than asks — cascade exhaustion likely
                    confirmations += 1
                    trigger_reasons.append(f"Book imbalance: bid/ask depth ratio {ratio:.2f}")

        # === GRADING ===
        if confirmations >= 2:
            grade = SignalGrade.A
        elif confirmations >= 1:
            grade = SignalGrade.B
        else:
            grade = SignalGrade.C

        # === PRICE LEVELS ===
        entry_price = state.mid_price

        if direction == SignalDirection.LONG:
            # SL below the cascade low with buffer
            cascade_low = min(t.price for t in state.recent_trades
                           if t.timestamp >= int(time.time() * 1000) - self.config.price_deviation_window_sec * 1000)
            stop_loss_price = cascade_low * (1 - self.config.stop_loss_pct / 100)
            # TP: partial reversion toward VWAP
            vwap = indicators.vwap_10m or entry_price
            take_profit_price = entry_price + abs(vwap - entry_price) * (self.config.take_profit_pct / abs(dev))
        else:
            cascade_high = max(t.price for t in state.recent_trades
                            if t.timestamp >= int(time.time() * 1000) - self.config.price_deviation_window_sec * 1000)
            stop_loss_price = cascade_high * (1 + self.config.stop_loss_pct / 100)
            vwap = indicators.vwap_10m or entry_price
            take_profit_price = entry_price - abs(entry_price - vwap) * (self.config.take_profit_pct / abs(dev))

        risk = abs(entry_price - stop_loss_price)
        reward = abs(take_profit_price - entry_price)
        rr = reward / risk if risk > 0 else 0

        if rr < 1.0:
            # Risk/reward too poor — skip
            return None

        return Signal(
            strategy_name="cascade_reversion",
            symbol=state.symbol,
            direction=direction,
            grade=grade,
            timestamp=int(time.time() * 1000),
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            risk_reward_ratio=rr,
            trigger_reasons=trigger_reasons,
            indicator_snapshot={
                "price": entry_price,
                "vwap_10m": indicators.vwap_10m,
                "deviation_pct": dev,
                "volume_spike": indicators.volume_spike_multiple,
                "oi_change_5m": oi_change,
                "funding_rate": indicators.funding_rate_current,
                "rsi_15m": indicators.rsi_15m,
                "spread_bps": indicators.spread_bps,
            },
            raw_indicators=indicators,
            urgency="immediate",
            max_hold_time_min=self.config.max_hold_time_min,
        )

    def should_exit(self, state, indicators, position) -> tuple[bool, str]:
        """
        Additional exit logic beyond TP/SL (which Hyperliquid handles natively):
        1. Time-based exit: close after max_hold_time_min
        2. Funding flip: if funding flips direction, reversion may be slower
        3. OI recovery: if OI starts recovering, the cascade reversion is playing out
        """
        elapsed_min = (int(time.time() * 1000) - position.entry_time) / 60000
        if elapsed_min > self.config.max_hold_time_min:
            return True, f"Max hold time exceeded ({elapsed_min:.0f} min)"
        return False, ""

    def is_in_cooldown(self, symbol: str) -> bool:
        expires = self._cooldowns.get(symbol, 0)
        return int(time.time() * 1000) < expires

    def set_cooldown(self, symbol: str, duration_min: int):
        self._cooldowns[symbol] = int(time.time() * 1000) + duration_min * 60 * 1000
```

### 6.3 Funding Spike Mean Reversion Strategy

```python
# src/strategies/funding_spike.py

class FundingSpikeStrategy(BaseStrategy):
    """
    Detects extreme funding rate conditions and trades the expected mean reversion.

    SIGNAL LOGIC (ALL conditions must be true):
    1. Current funding rate (per hour) exceeds threshold (default: 0.03%/hr = ~263% annualised)
    2. Funding has been elevated for at least N consecutive hours (default: 2)
    3. OI is elevated (above 80th percentile of 7-day range) — confirms crowded positioning

    OPTIONAL CONFIRMATIONS:
    - RSI confirms overbought/oversold on 1H timeframe
    - Price at Bollinger Band extreme (above upper or below lower)
    - Spread is reasonable (< 30 bps for majors)

    DIRECTION:
    - High positive funding (longs pay shorts) → SHORT (bet on long unwind)
    - High negative funding (shorts pay longs) → LONG (bet on short unwind)

    KEY INSIGHT: The profit is primarily from the DIRECTIONAL MOVE, not from
    collecting funding payments. The funding payment is a bonus.
    High funding signals crowded positioning → likely reversal.

    TIME HORIZON: Hours to days (much slower than cascade strategy)
    """

    def __init__(self, config: FundingSpikeStrategyConfig):
        self.config = config
        self._cooldowns: dict[str, int] = {}

    def evaluate(self, state: AssetState, indicators: IndicatorSet) -> Signal | None:
        """
        Detect extreme funding rate conditions signalling crowded positioning.
        """
        if not self.config.enabled:
            return None
        if self.is_in_cooldown(state.symbol):
            return None
        if not state.is_fresh(max_age_ms=10000):  # 10s tolerance (slower strategy)
            return None

        # === CORE CONDITION 1: Funding rate above threshold ===
        funding = indicators.funding_rate_current
        if funding is None:
            return None
        if abs(funding) < self.config.funding_spike_threshold:
            return None

        # Direction: fade the crowd
        # Positive funding = longs pay → longs are crowded → go SHORT
        # Negative funding = shorts pay → shorts are crowded → go LONG
        direction = SignalDirection.SHORT if funding > 0 else SignalDirection.LONG

        # === CORE CONDITION 2: Funding sustained for N hours ===
        sustained = indicators.funding_sustained_hours
        if sustained is None or sustained < self.config.funding_sustained_hours:
            return None

        # === CORE CONDITION 3: OI elevated (confirms crowded market) ===
        if self.config.require_oi_elevated:
            if (indicators.oi_percentile_7d is None or
                indicators.oi_percentile_7d < self.config.oi_percentile_threshold):
                return None

        # === OPTIONAL CONFIRMATIONS ===
        confirmations = 0
        trigger_reasons = [
            f"Funding rate extreme: {funding:.5f}/hr ({funding * 8760:.0f}% annualised)",
            f"Sustained for {sustained} consecutive hours",
        ]

        # RSI confirmation
        if self.config.rsi_confirmation_enabled and indicators.rsi_1h is not None:
            if direction == SignalDirection.SHORT and indicators.rsi_1h > self.config.rsi_overbought:
                confirmations += 1
                trigger_reasons.append(f"RSI 1h overbought: {indicators.rsi_1h:.1f}")
            elif direction == SignalDirection.LONG and indicators.rsi_1h < self.config.rsi_oversold:
                confirmations += 1
                trigger_reasons.append(f"RSI 1h oversold: {indicators.rsi_1h:.1f}")

        # Bollinger Band confirmation
        if indicators.bb_pct_1h is not None:
            if direction == SignalDirection.SHORT and indicators.bb_pct_1h > 0.95:
                confirmations += 1
                trigger_reasons.append(f"Price at upper Bollinger Band: {indicators.bb_pct_1h:.2f}")
            elif direction == SignalDirection.LONG and indicators.bb_pct_1h < 0.05:
                confirmations += 1
                trigger_reasons.append(f"Price at lower Bollinger Band: {indicators.bb_pct_1h:.2f}")

        # OI percentile confirmation
        if indicators.oi_percentile_7d and indicators.oi_percentile_7d > 90:
            confirmations += 1
            trigger_reasons.append(f"OI at {indicators.oi_percentile_7d:.0f}th percentile of 7d range")

        # Spread check (reject if too wide)
        max_spread = 15.0 if state.symbol == "BTC" else 30.0
        if indicators.spread_bps and indicators.spread_bps > max_spread:
            return None

        # === GRADING ===
        grade = SignalGrade.A if confirmations >= 2 else (
            SignalGrade.B if confirmations >= 1 else SignalGrade.C
        )

        # === PRICE LEVELS ===
        entry_price = state.mid_price
        if direction == SignalDirection.SHORT:
            stop_loss_price = entry_price * (1 + self.config.stop_loss_pct / 100)
            take_profit_price = entry_price * (1 - self.config.take_profit_pct / 100)
        else:
            stop_loss_price = entry_price * (1 - self.config.stop_loss_pct / 100)
            take_profit_price = entry_price * (1 + self.config.take_profit_pct / 100)

        risk = abs(entry_price - stop_loss_price)
        reward = abs(take_profit_price - entry_price)
        rr = reward / risk if risk > 0 else 0

        if rr < 1.0:
            return None

        return Signal(
            strategy_name="funding_spike",
            symbol=state.symbol,
            direction=direction,
            grade=grade,
            timestamp=int(time.time() * 1000),
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            risk_reward_ratio=rr,
            trigger_reasons=trigger_reasons,
            indicator_snapshot={
                "price": entry_price,
                "funding_rate": funding,
                "funding_annualised": funding * 8760,
                "funding_sustained_hours": sustained,
                "oi_percentile": indicators.oi_percentile_7d,
                "rsi_1h": indicators.rsi_1h,
                "bb_pct_1h": indicators.bb_pct_1h,
                "spread_bps": indicators.spread_bps,
            },
            raw_indicators=indicators,
            urgency="normal",
            max_hold_time_min=self.config.max_hold_time_hours * 60,
        )

    def should_exit(self, state, indicators, position) -> tuple[bool, str]:
        """
        Exit conditions:
        1. Time-based: max_hold_time_hours exceeded
        2. Funding normalised: funding rate returned to normal range
        3. OI dropped significantly: the unwind has occurred
        """
        pass
```

### 6.4 Strategy Engine (Orchestrator)

```python
# src/strategy_engine.py

class StrategyEngine:
    """
    Orchestrates strategy evaluation across all assets and strategies.
    Prevents conflicting signals (e.g., cascade LONG and funding SHORT on same asset).
    """

    def __init__(self, config: AppConfig):
        self.cascade = CascadeReversionStrategy(config.cascade)
        self.funding = FundingSpikeStrategy(config.funding)
        self.strategies = [self.cascade, self.funding]

    def evaluate_all(
        self, states: dict[str, AssetState], indicators: dict[str, IndicatorSet]
    ) -> list[Signal]:
        """
        Evaluate all strategies for all assets.
        Returns list of signals, deduplicated and conflict-resolved.

        Conflict resolution:
        - If both strategies signal on same asset, cascade takes priority
          (it's time-sensitive, funding can wait)
        - Never generate opposing signals on same asset
        """
        signals = []
        for symbol in states:
            state = states[symbol]
            ind = indicators.get(symbol)
            if not ind:
                continue

            # Evaluate cascade first (higher priority)
            cascade_signal = self.cascade.evaluate(state, ind)
            if cascade_signal:
                signals.append(cascade_signal)
                continue  # Don't evaluate funding for same asset

            # Evaluate funding
            funding_signal = self.funding.evaluate(state, ind)
            if funding_signal:
                signals.append(funding_signal)

        return signals

    def evaluate_exits(
        self, states: dict[str, AssetState],
        indicators: dict[str, IndicatorSet],
        positions: list['Position']
    ) -> list[tuple['Position', str]]:
        """
        Check if any open positions should be exited.
        Returns list of (position, reason) tuples.
        """
        exits = []
        for pos in positions:
            state = states.get(pos.symbol)
            ind = indicators.get(pos.symbol)
            if not state or not ind:
                continue

            strategy = (self.cascade if pos.strategy_name == "cascade_reversion"
                       else self.funding)
            should_exit, reason = strategy.should_exit(state, ind, pos)
            if should_exit:
                exits.append((pos, reason))

        return exits
```

---

## 7. LLM CONSULTATION LAYER

### 7.1 Context Builder

```python
# src/llm_consultant.py

from anthropic import AsyncAnthropic
import json

class LLMConsultant:
    """
    Calls Claude API when a signal is detected.
    Builds a rich context packet and asks for a structured decision.

    CRITICAL SAFETY RULES:
    - LLM can SKIP a trade (always allowed)
    - LLM can REDUCE position size (by up to config.llm_max_size_reduction_pct)
    - LLM can NEVER increase position size beyond risk manager's calculation
    - LLM can NEVER override stop loss placement
    - LLM response is validated against a strict schema
    - If LLM call fails (timeout, error), fallback to config.fallback_on_error
    - Daily cost tracking with circuit breaker
    """

    SYSTEM_PROMPT = """You are an expert cryptocurrency quant trader acting as a risk-aware
decision layer for an autonomous trading agent on Hyperliquid DEX.

You will receive a trading signal with full market context. Your job is to decide:
1. TAKE — execute the trade as proposed
2. SKIP — do not take this trade (explain why)
3. TAKE_REDUCED — take the trade but reduce position size (specify reduction %)

You are NOT the strategy. The strategy has already fired based on quantitative criteria.
Your role is to add contextual judgement that a rules-based system cannot:
- Is there a macro catalyst that makes this setup unreliable?
- Does cross-asset behaviour confirm or contradict the signal?
- Is the risk/reward actually favourable given current conditions?
- Have similar recent setups failed? Why?

RULES:
- You can NEVER suggest increasing position size
- You can NEVER suggest moving the stop loss further away
- You can NEVER suggest adding leverage
- If uncertain, SKIP is always the safe choice
- Be concise: max 3 sentences of reasoning

Respond in this exact JSON format:
{
    "decision": "TAKE" | "SKIP" | "TAKE_REDUCED",
    "size_reduction_pct": 0,  // only if TAKE_REDUCED, between 10-50
    "reasoning": "Brief explanation",
    "confidence": 0.0-1.0
}"""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = AsyncAnthropic()
        self._daily_cost_usd = 0.0
        self._last_cost_reset = None

    async def consult(
        self,
        signal: Signal,
        recent_trades: list[dict],
        cross_asset_state: dict[str, dict],
    ) -> dict:
        """
        Build context and call Claude API.

        Returns:
            {
                "decision": "TAKE" | "SKIP" | "TAKE_REDUCED",
                "size_reduction_pct": int,
                "reasoning": str,
                "confidence": float,
                "llm_latency_ms": int,
                "tokens_used": int,
                "fallback_used": bool
            }
        """
        if not self.config.enabled:
            return self._default_response("TAKE", "LLM disabled")

        if self._daily_cost_usd >= self.config.max_cost_per_day_usd:
            return self._default_response(
                self.config.fallback_on_error, "Daily LLM cost limit reached"
            )

        context = self._build_context(signal, recent_trades, cross_asset_state)

        try:
            start = time.time()
            response = await asyncio.wait_for(
                self.client.messages.create(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=self.SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": context}],
                ),
                timeout=self.config.timeout_sec
            )
            latency_ms = int((time.time() - start) * 1000)

            # Parse response
            result = self._parse_response(response.content[0].text)
            result["llm_latency_ms"] = latency_ms
            result["tokens_used"] = response.usage.input_tokens + response.usage.output_tokens
            result["fallback_used"] = False

            # Update cost tracking
            self._track_cost(response.usage)

            return self._validate_decision(result, signal)

        except asyncio.TimeoutError:
            logger.warning(f"LLM timeout after {self.config.timeout_sec}s")
            return self._default_response(
                self.config.fallback_on_timeout, "LLM timeout", fallback=True
            )
        except Exception as e:
            logger.error(f"LLM error: {e}")
            return self._default_response(
                self.config.fallback_on_error, f"LLM error: {e}", fallback=True
            )

    def _build_context(
        self, signal: Signal, recent_trades: list[dict],
        cross_asset_state: dict[str, dict]
    ) -> str:
        """
        Build the context string sent to the LLM.
        This is where the quality of decision-making is determined.
        """
        ctx = f"""
SIGNAL DETECTED: {signal.strategy_name}
Asset: {signal.symbol}
Direction: {signal.direction.value.upper()}
Grade: {signal.grade.value}
Time: {datetime.utcfromtimestamp(signal.timestamp/1000).isoformat()}Z

TRIGGER REASONS:
{chr(10).join(f'  - {r}' for r in signal.trigger_reasons)}

PROPOSED TRADE:
  Entry: ${signal.entry_price:,.2f}
  Stop Loss: ${signal.stop_loss_price:,.2f} ({abs(signal.entry_price - signal.stop_loss_price) / signal.entry_price * 100:.2f}% risk)
  Take Profit: ${signal.take_profit_price:,.2f} ({abs(signal.take_profit_price - signal.entry_price) / signal.entry_price * 100:.2f}% reward)
  R:R: {signal.risk_reward_ratio:.2f}

KEY INDICATORS:
  RSI 15m: {signal.indicator_snapshot.get('rsi_15m', 'N/A')}
  RSI 1h: {signal.raw_indicators.rsi_1h}
  Funding rate (hourly): {signal.indicator_snapshot.get('funding_rate', 'N/A')}
  Spread: {signal.indicator_snapshot.get('spread_bps', 'N/A')} bps
  OI change (5m): {signal.indicator_snapshot.get('oi_change_5m', 'N/A')}%
  Bollinger %B (1h): {signal.raw_indicators.bb_pct_1h}
  ATR 1h: {signal.raw_indicators.atr_1h}
"""
        if self.config.include_cross_asset_context and cross_asset_state:
            ctx += "\nCROSS-ASSET CONTEXT:\n"
            for sym, data in cross_asset_state.items():
                if sym != signal.symbol:
                    ctx += f"  {sym}: price_chg_1h={data.get('price_change_1h', 'N/A')}%, "
                    ctx += f"funding={data.get('funding_rate', 'N/A')}, "
                    ctx += f"oi_chg_5m={data.get('oi_change_5m', 'N/A')}%\n"

        if self.config.include_recent_trades and recent_trades:
            ctx += f"\nLAST {len(recent_trades)} TRADES BY THIS AGENT:\n"
            for t in recent_trades:
                ctx += (f"  {t['timestamp']} | {t['strategy']} | {t['symbol']} "
                       f"{t['direction']} | Entry: ${t['entry']:.2f} | "
                       f"PnL: {t['pnl_pct']:+.2f}% | Outcome: {t['outcome']}\n")

        ctx += "\nWhat is your decision? Respond with JSON only."
        return ctx

    def _validate_decision(self, result: dict, signal: Signal) -> dict:
        """
        Enforce safety rules on LLM decision.
        - Decision must be one of: TAKE, SKIP, TAKE_REDUCED
        - size_reduction_pct must be between 0 and max allowed
        - If LLM somehow suggests increasing size, clamp to 0
        """
        valid_decisions = {"TAKE", "SKIP", "TAKE_REDUCED"}
        if result.get("decision") not in valid_decisions:
            result["decision"] = "SKIP"
            result["reasoning"] = "Invalid LLM response, defaulting to SKIP"

        if result["decision"] == "TAKE_REDUCED":
            pct = result.get("size_reduction_pct", 25)
            pct = max(10, min(pct, self.config.max_size_reduction_pct if hasattr(self.config, 'max_size_reduction_pct') else 50))
            result["size_reduction_pct"] = pct

        return result
```

---

## 8. RISK MANAGER

```python
# src/risk_manager.py

@dataclass
class PositionSizeResult:
    """Output of position sizing calculation"""
    size: float                    # Size in base currency (e.g., BTC)
    notional: float                # Size in USD
    leverage: float                # Leverage to use
    risk_amount_usd: float         # Dollar amount at risk (SL distance × size)
    risk_pct_equity: float         # Risk as % of current equity
    rejected: bool = False
    rejection_reason: str = ""

class RiskManager:
    """
    Enforces all risk limits. This is the SAFETY CAGE.
    No trade can bypass this module.

    Hierarchy of checks:
    1. Kill switch (max drawdown) — if triggered, ALL trading stops
    2. Weekly loss limit
    3. Daily loss limit
    4. Concurrent position limit
    5. Per-trade risk limit
    6. Position size and leverage limits
    """

    def __init__(self, config: RiskConfig, state_manager: 'StateManager'):
        self.config = config
        self.state = state_manager
        self._kill_switch_active = False

    async def pre_validate(self, signal: Signal) -> tuple[bool, str]:
        """
        Quick validation before calling LLM.
        Returns (can_proceed, reason_if_not)
        """
        if self._kill_switch_active:
            return False, "KILL SWITCH ACTIVE — max drawdown exceeded"

        equity = await self.state.get_current_equity()
        if equity < self.config.min_equity_usd:
            return False, f"Equity ${equity:.2f} below minimum ${self.config.min_equity_usd}"

        # Daily loss check
        daily_pnl = await self.state.get_daily_pnl()
        if daily_pnl < -(equity * self.config.max_daily_loss_pct / 100):
            return False, f"Daily loss limit reached: ${daily_pnl:.2f}"

        # Weekly loss check
        weekly_pnl = await self.state.get_weekly_pnl()
        if weekly_pnl < -(equity * self.config.max_weekly_loss_pct / 100):
            return False, f"Weekly loss limit reached: ${weekly_pnl:.2f}"

        # Concurrent positions
        open_positions = await self.state.get_open_positions()
        if len(open_positions) >= self.config.max_concurrent_positions:
            return False, f"Max concurrent positions ({self.config.max_concurrent_positions}) reached"

        # Check for existing position on same asset
        for pos in open_positions:
            if pos.symbol == signal.symbol:
                return False, f"Already have open position on {signal.symbol}"

        return True, ""

    def compute_position_size(
        self,
        signal: Signal,
        equity: float,
        llm_size_reduction_pct: float = 0,
        asset_config: AssetConfig = None,
    ) -> PositionSizeResult:
        """
        Compute position size using fixed-fractional risk model.

        Method:
        1. Calculate max risk in USD: equity × max_risk_per_trade_pct / 100
        2. Calculate distance to stop in price: abs(entry - SL)
        3. Calculate raw size: risk_usd / distance_to_stop
        4. Apply leverage to get actual size
        5. Apply LLM reduction if applicable
        6. Clamp to max position size (% of equity)
        7. Round to lot size
        8. Validate minimum notional

        Grade-based sizing adjustment:
        - Grade A: 100% of calculated size
        - Grade B: 75% of calculated size
        - Grade C: 50% of calculated size
        """
        # Step 1: Max risk in USD
        max_risk_usd = equity * self.config.max_risk_per_trade_pct / 100

        # Step 2: Distance to stop
        distance_to_stop = abs(signal.entry_price - signal.stop_loss_price)
        if distance_to_stop == 0:
            return PositionSizeResult(0, 0, 0, 0, 0, True, "SL distance is zero")

        distance_pct = distance_to_stop / signal.entry_price

        # Step 3: Raw size (no leverage)
        raw_size = max_risk_usd / distance_to_stop

        # Step 4: Determine leverage
        # Leverage = notional / margin. We want the position notional to stay
        # within max_position_pct_equity of equity
        max_notional = equity * self.config.max_position_pct_equity / 100
        raw_notional = raw_size * signal.entry_price

        if raw_notional > max_notional:
            raw_size = max_notional / signal.entry_price

        leverage = min(
            raw_size * signal.entry_price / equity,
            self.config.max_leverage,
            signal.suggested_leverage if signal.suggested_leverage else self.config.max_leverage,
            asset_config.max_leverage if asset_config else self.config.max_leverage,
        )
        leverage = max(leverage, 1.0)

        # Step 5: Grade-based adjustment
        grade_multiplier = {"A": 1.0, "B": 0.75, "C": 0.5}
        size = raw_size * grade_multiplier.get(signal.grade.value, 0.5)

        # Step 6: LLM reduction
        if llm_size_reduction_pct > 0:
            size *= (1 - llm_size_reduction_pct / 100)

        # Step 7: Round to lot size
        if asset_config:
            size = round(size / asset_config.lot_size) * asset_config.lot_size

        notional = size * signal.entry_price
        actual_risk = distance_to_stop * size
        risk_pct = actual_risk / equity * 100

        # Step 8: Validate minimums
        if asset_config and notional < asset_config.min_notional:
            return PositionSizeResult(
                0, 0, 0, 0, 0, True,
                f"Notional ${notional:.2f} below minimum ${asset_config.min_notional}"
            )

        return PositionSizeResult(
            size=size,
            notional=notional,
            leverage=leverage,
            risk_amount_usd=actual_risk,
            risk_pct_equity=risk_pct,
        )

    async def check_drawdown(self):
        """
        Called periodically. Activates kill switch if drawdown exceeds limit.
        Kill switch requires MANUAL reset (via dashboard or config change).
        """
        equity = await self.state.get_current_equity()
        peak = await self.state.get_peak_equity()
        if peak > 0:
            drawdown_pct = (peak - equity) / peak * 100
            if drawdown_pct >= self.config.max_drawdown_pct:
                self._kill_switch_active = True
                logger.critical(
                    f"KILL SWITCH ACTIVATED: Drawdown {drawdown_pct:.1f}% "
                    f"exceeds limit {self.config.max_drawdown_pct}%"
                )
                # Close all open positions immediately
                await self._emergency_close_all()

    def reset_kill_switch(self):
        """Manual reset — only via dashboard or explicit command"""
        self._kill_switch_active = False
        logger.warning("Kill switch manually reset")
```

---

## 9. EXECUTION ENGINE

```python
# src/execution_engine.py

@dataclass
class Position:
    """Tracks an open position"""
    id: str                            # UUID
    symbol: str
    strategy_name: str
    direction: SignalDirection
    entry_price: float
    size: float
    leverage: float
    stop_loss_price: float
    take_profit_price: float
    entry_time: int                    # ms timestamp
    signal_grade: str
    llm_decision: str
    llm_reasoning: str
    status: str = "open"               # open, closed, cancelled
    exit_price: float | None = None
    exit_time: int | None = None
    exit_reason: str | None = None
    realised_pnl: float | None = None
    # Hyperliquid order IDs
    entry_order_id: str | None = None
    sl_order_id: str | None = None
    tp_order_id: str | None = None

class ExecutionEngine:
    """
    Handles all interaction with Hyperliquid's exchange API.
    Places orders, tracks fills, manages TP/SL.

    SAFETY FEATURES:
    - Every order is validated against risk manager before submission
    - Orders use API wallet (cannot withdraw funds)
    - All order operations are logged to state manager
    - Failed orders trigger alerts
    - Orphan detection: checks for positions that exist on-chain but not in local state
    """

    def __init__(self, config: AppConfig, risk_manager: RiskManager,
                 state_manager: 'StateManager'):
        self.config = config
        self.risk = risk_manager
        self.state = state_manager
        # Hyperliquid SDK exchange and info objects initialised here
        # Uses API wallet private key from environment variable

    async def open_position(self, signal: Signal, size_result: PositionSizeResult) -> Position:
        """
        Execute entry order with TP/SL using Hyperliquid's bulk_orders.

        Steps:
        1. Set leverage for asset (if not already set)
        2. Construct order triplet: entry + TP + SL
        3. Submit via bulk_orders(grouping="normalTpsl") — atomic placement
        4. Wait for entry fill (poll or WebSocket)
        5. If entry not filled within timeout: cancel all, return cancelled position
        6. Log position to state manager
        7. Return Position object

        ORDER CONSTRUCTION:
        - Entry: limit order with offset from current price, IOC or GTC depending on config
        - TP: reduce_only=True, trigger type based on direction
        - SL: reduce_only=True, trigger type based on direction
        - Client order IDs (cloid) for tracking
        """
        pass  # Full implementation using hyperliquid-python-sdk

    async def close_position(self, position: Position, reason: str):
        """
        Close an open position.
        1. Cancel any pending TP/SL orders
        2. Place market close order (reduce_only=True)
        3. Wait for fill
        4. Update position in state manager
        """
        pass

    async def reconcile(self):
        """
        Periodic reconciliation between local state and on-chain state.
        Called every 60 seconds.

        Checks:
        - Positions in local state that don't exist on-chain (already closed — update)
        - Positions on-chain that don't exist locally (orphans — alert and close)
        - TP/SL orders still active for open positions
        - Account equity matches expected value (within tolerance)
        """
        pass

    async def emergency_close_all(self):
        """
        Close ALL positions immediately. Used by kill switch.
        1. Fetch all open positions from Hyperliquid
        2. Cancel all open orders
        3. Market close every position
        4. Log everything
        5. Send alert
        """
        pass
```

---

## 10. STATE MANAGER

```python
# src/state_manager.py

class StateManager:
    """
    SQLite-based persistence layer. Stores:
    - Trade history (every signal, decision, order, fill)
    - Account equity snapshots (every 5 minutes)
    - Performance metrics (daily P&L, drawdown, etc.)
    - Bot state for crash recovery

    SCHEMA:

    TABLE signals (
        id TEXT PRIMARY KEY,
        timestamp INTEGER,
        strategy TEXT,
        symbol TEXT,
        direction TEXT,
        grade TEXT,
        entry_price REAL,
        sl_price REAL,
        tp_price REAL,
        risk_reward REAL,
        trigger_reasons TEXT,        -- JSON
        indicator_snapshot TEXT,      -- JSON
        llm_decision TEXT,
        llm_reasoning TEXT,
        llm_confidence REAL,
        llm_latency_ms INTEGER,
        final_action TEXT,           -- EXECUTED, SKIPPED_BY_LLM, SKIPPED_BY_RISK, ERROR
        position_id TEXT             -- FK to positions, NULL if skipped
    )

    TABLE positions (
        id TEXT PRIMARY KEY,
        symbol TEXT,
        strategy TEXT,
        direction TEXT,
        size REAL,
        leverage REAL,
        entry_price REAL,
        sl_price REAL,
        tp_price REAL,
        entry_time INTEGER,
        exit_price REAL,
        exit_time INTEGER,
        exit_reason TEXT,
        realised_pnl REAL,
        realised_pnl_pct REAL,
        fees_paid REAL,
        status TEXT,
        entry_order_id TEXT,
        sl_order_id TEXT,
        tp_order_id TEXT,
        signal_grade TEXT,
        llm_decision TEXT
    )

    TABLE equity_snapshots (
        timestamp INTEGER PRIMARY KEY,
        equity REAL,
        unrealised_pnl REAL,
        num_positions INTEGER
    )

    TABLE daily_stats (
        date TEXT PRIMARY KEY,
        starting_equity REAL,
        ending_equity REAL,
        pnl REAL,
        pnl_pct REAL,
        num_trades INTEGER,
        num_wins INTEGER,
        num_losses INTEGER,
        largest_win REAL,
        largest_loss REAL,
        max_drawdown_pct REAL
    )

    TABLE bot_state (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated_at INTEGER
    )
    -- Stores: last_heartbeat, peak_equity, kill_switch_active,
    --         cooldown_states (JSON), ws_last_connected, etc.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path

    async def initialise(self):
        """Create tables if not exist. Validate schema version."""
        pass

    async def log_signal(self, signal: Signal, llm_result: dict, final_action: str):
        pass

    async def log_position_opened(self, position: Position):
        pass

    async def log_position_closed(self, position: Position):
        pass

    async def get_open_positions(self) -> list[Position]:
        pass

    async def get_current_equity(self) -> float:
        """Get latest equity from Hyperliquid account state"""
        pass

    async def get_peak_equity(self) -> float:
        """Get all-time peak equity for drawdown calculation"""
        pass

    async def get_daily_pnl(self) -> float:
        """Sum of realised P&L today"""
        pass

    async def get_weekly_pnl(self) -> float:
        """Sum of realised P&L this week (Monday-Sunday)"""
        pass

    async def get_recent_trades(self, n: int) -> list[dict]:
        """Last N completed trades with outcomes. Used for LLM context."""
        pass

    async def save_bot_state(self, key: str, value: str):
        """Save arbitrary bot state for crash recovery"""
        pass

    async def recover_state(self) -> dict:
        """
        On startup, recover state:
        1. Load all open positions from DB
        2. Reconcile with on-chain positions
        3. Restore cooldown states
        4. Restore kill switch state
        5. Check for any orphaned orders
        """
        pass
```

---

## 11. BACKTESTING FRAMEWORK

### 11.1 Architecture

The backtesting framework uses the SAME strategy, indicator, and risk manager code as live trading. Only the data source and execution layer are swapped.

```python
# backtest/backtest_engine.py

class BacktestEngine:
    """
    Event-driven backtester using historical data.

    KEY DESIGN PRINCIPLE: The strategy code sees EXACTLY the same data interface
    in backtest as in live. We achieve this by:
    1. Loading historical candles into AssetState objects
    2. Replaying them one candle at a time
    3. Strategy.evaluate() is called identically
    4. Fill simulation accounts for slippage and fees

    LIMITATIONS (documented honestly):
    - No tick-level replay (candle-level only)
    - OI data may be proxied (see data download notes)
    - Funding rate impact is estimated, not exact
    - Fill simulation uses configurable slippage model
    - No order book reconstruction (uses estimated spread)
    - Results are indicative, not predictive
    """

    def __init__(self, config: AppConfig, data_dir: str):
        self.config = config
        self.data_dir = data_dir

    async def run(
        self,
        symbols: list[str],
        start_date: str,              # "2024-01-01"
        end_date: str,                # "2025-01-01"
        initial_equity: float = 10000.0,
        llm_enabled: bool = False,    # LLM disabled by default in backtest
    ) -> 'BacktestResult':
        """
        Run backtest.

        Loop:
        1. For each time step (1-minute candle):
           a. Update AssetState with new candle data
           b. Update OI and funding data (interpolated to 1m granularity)
           c. Recompute indicators
           d. Evaluate strategies for signals
           e. If signal: compute position size, simulate entry
           f. Check open positions for exits (TP/SL/time)
           g. Log everything

        Returns BacktestResult with full trade log and metrics.
        """
        pass

class FillSimulator:
    """
    Simulates order fills with realistic assumptions.

    SLIPPAGE MODEL:
    - Configurable base slippage per asset (from config)
    - Additional slippage proportional to position size / average volume
    - Formula: slippage_bps = base_bps + (size_usd / avg_hourly_volume_usd) × impact_factor
    - Impact factor default: 100 (i.e., a position equal to 1% of hourly volume adds 1 bps)

    FILL PRICE:
    - Market orders: mid_price × (1 + slippage_bps/10000) for buys
    - Limit orders: exact price if candle's low <= limit_price (for buys)
    - TP/SL: trigger price with slippage applied

    FEES:
    - Maker (limit, not crossed): asset_config.maker_fee_bps
    - Taker (market, or limit that crosses): asset_config.taker_fee_bps
    """

    def simulate_fill(
        self, order_type: str, price: float, size: float,
        candle: Candle, asset_config: AssetConfig, avg_volume: float
    ) -> tuple[float, float]:
        """Returns (fill_price, fee_usd)"""
        pass

@dataclass
class BacktestResult:
    """Complete backtest output"""
    # Trade log
    trades: list[dict]              # Every trade with entry/exit/pnl
    signals: list[dict]             # Every signal including skipped ones

    # Equity curve
    equity_curve: pd.DataFrame      # timestamp, equity, drawdown

    # Performance metrics
    total_return_pct: float
    annualised_return_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    max_drawdown_duration_days: float
    win_rate: float
    avg_win_pct: float
    avg_loss_pct: float
    profit_factor: float            # gross_wins / gross_losses
    avg_rr_achieved: float          # average actual R:R
    num_trades: int
    avg_trades_per_month: float
    avg_hold_time_hours: float

    # Per-strategy breakdown
    strategy_metrics: dict[str, dict]

    # Per-month breakdown
    monthly_returns: pd.DataFrame

    # Risk metrics
    calmar_ratio: float             # return / max_drawdown
    avg_exposure_pct: float         # average % of time in a position
    max_concurrent_positions: int
```

### 11.2 Performance Analyser

```python
# backtest/performance_analyser.py

class PerformanceAnalyser:
    """
    Computes comprehensive performance metrics from trade log and equity curve.

    Used by both backtester and live performance tracking.
    Same code, different data source.
    """

    @staticmethod
    def compute_metrics(trades: list[dict], equity_curve: pd.DataFrame) -> dict:
        """
        Compute all metrics from BacktestResult.
        Uses standard financial formulas:
        - Sharpe: (mean_return - risk_free) / std_return × sqrt(252)
        - Sortino: (mean_return - risk_free) / downside_std × sqrt(252)
        - Max drawdown: max peak-to-trough decline
        - Profit factor: sum of wins / sum of losses (absolute)
        """
        pass

    @staticmethod
    def generate_report(result: 'BacktestResult', output_path: str):
        """
        Generate HTML report with:
        - Summary statistics table
        - Equity curve chart (with drawdown overlay)
        - Monthly returns heatmap
        - Trade distribution charts (by strategy, by grade, by time)
        - Win/loss streaks
        - Parameter sensitivity (if multiple runs provided)
        """
        pass
```

---

## 12. PARAMETER OPTIMISATION & WALK-FORWARD VALIDATION

### 12.1 Optimiser

```python
# backtest/optimiser.py

class ParameterOptimiser:
    """
    Grid search and walk-forward validation for strategy parameters.

    ANTI-OVERFITTING MEASURES:
    1. Walk-forward validation (not simple in-sample backtest)
    2. Out-of-sample performance must be >= 60% of in-sample
    3. Minimum 30 trades per parameter combination
    4. Parameter stability check (similar parameters should produce similar results)
    5. Report includes in-sample vs out-of-sample comparison

    METHOD: Anchored Walk-Forward
    - Total data: e.g., 2024-01-01 to 2025-06-01 (18 months)
    - Walk-forward windows:
      Window 1: Train 2024-01 to 2024-06 | Test 2024-07 to 2024-09
      Window 2: Train 2024-01 to 2024-09 | Test 2024-10 to 2024-12
      Window 3: Train 2024-01 to 2024-12 | Test 2025-01 to 2025-03
      Window 4: Train 2024-01 to 2025-03 | Test 2025-04 to 2025-06
    - Training window grows (anchored start), test window rolls forward
    - Final metrics are from concatenated out-of-sample periods only
    """

    def __init__(self, config: AppConfig, data_dir: str):
        self.config = config
        self.data_dir = data_dir

    def define_parameter_grid(self) -> dict[str, list]:
        """
        Define parameter ranges to search.

        GUIDELINES:
        - Only optimise parameters that have clear theoretical basis
        - Keep grid small (< 200 combinations) to avoid overfitting
        - Group related parameters (e.g., TP and SL should move together)

        Returns dict of parameter paths to lists of values:
        {
            "cascade.price_deviation_pct": [2.0, 3.0, 4.0, 5.0],
            "cascade.oi_drop_pct": [1.5, 2.0, 3.0, 4.0],
            "cascade.take_profit_pct": [1.0, 1.5, 2.0, 2.5],
            "cascade.stop_loss_pct": [1.5, 2.0, 3.0],
            "cascade.volume_spike_multiple": [2.0, 3.0, 4.0],
            "funding.funding_spike_threshold": [0.02, 0.03, 0.04, 0.05],
            "funding.take_profit_pct": [1.5, 2.0, 2.5, 3.0],
            "funding.stop_loss_pct": [1.0, 1.5, 2.0],
        }
        """
        pass

    async def run_walk_forward(
        self, param_grid: dict, n_windows: int = 4
    ) -> 'OptimisationResult':
        """
        1. Generate all parameter combinations from grid
        2. For each walk-forward window:
           a. Run backtest on training period for each combination
           b. Select best parameters based on Sortino ratio (not just return)
           c. Run those parameters on test period
           d. Record OOS performance
        3. Compile results across all windows
        4. Rank parameter combinations by OOS Sortino ratio
        5. Run stability analysis
        """
        pass

    def stability_analysis(self, results: list[dict]) -> dict:
        """
        Check that the optimal parameter region is a plateau, not a spike.
        - For the top 10% of parameter sets, compute standard deviation of key metrics
        - If nearby parameters produce wildly different results, the optimisation is fragile
        - Report: stability_score (0-1), robust_parameter_range (for each param)
        """
        pass

@dataclass
class OptimisationResult:
    """Output of parameter optimisation"""
    best_params: dict                          # Best parameter combination
    best_oos_sortino: float                    # Out-of-sample Sortino ratio
    best_oos_return: float                     # Out-of-sample total return
    all_results: pd.DataFrame                  # All combinations with IS and OOS metrics
    walk_forward_windows: list[dict]           # Per-window details
    stability_score: float                     # 0-1, higher = more robust
    recommended_params: dict                   # May differ from "best" if stability is low
    warnings: list[str]                        # e.g., "Insufficient trades", "Overfitting risk"
```

---

## 13. USER INTERFACE & CONFIGURATION DASHBOARD

### 13.1 Architecture

The dashboard runs as a SEPARATE process from the trading bot. It connects to the same SQLite database (read-only for data) and writes to YAML config files for parameter changes. Changes trigger hot-reload in the bot via filesystem watcher.

```
┌────────────────────────────────────┐     ┌──────────────────┐
│         STREAMLIT DASHBOARD        │     │   TRADING BOT    │
│                                    │     │                  │
│  ┌─────────────┐  ┌─────────────┐ │     │  Config Manager  │
│  │ Live Status  │  │ Trade       │ │     │  (watches YAML)  │
│  │   Page       │  │ Journal     │ │     │       ▲          │
│  └──────┬──────┘  └──────┬──────┘ │     │       │          │
│         │ READ           │ READ   │     │  config/*.yaml   │
│         ▼                ▼        │     │       ▲          │
│  ┌──────────────────────────────┐ │     │       │          │
│  │     SQLite (read-only)      │◄├─────┤►│  SQLite (R/W)  │
│  └──────────────────────────────┘ │     │                  │
│  ┌─────────────┐  ┌─────────────┐ │     └──────────────────┘
│  │ Backtest    │  │ Parameter   │ │              ▲
│  │   Lab       │  │   Tuner     │ │              │ WRITE
│  └──────┬──────┘  └──────┬──────┘ │              │
│         │                │ WRITE ─┼──────────────┘
│         │ runs backtest  │ (YAML)
│         ▼                │
│  ┌──────────────────────────────┐ │
│  │   BacktestEngine (in-proc)  │ │
│  └──────────────────────────────┘ │
└────────────────────────────────────┘
```

### 13.2 Dashboard Pages — Detailed Specification

```python
# dashboard/app.py

import streamlit as st

st.set_page_config(
    page_title="HyperAgent Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Navigation
PAGES = {
    "📊 Live Status": "live_status",
    "🔬 Backtest Lab": "backtest_lab",
    "🎛️ Parameter Tuner": "parameter_tuner",
    "📓 Trade Journal": "trade_journal",
    "⚙️ System Config": "system_config",
}
```

### 13.3 Page: Live Status

```python
# dashboard/pages/live_status.py

"""
LAYOUT:
┌──────────────────────────────────────────────────────────────────┐
│  METRICS BAR:  Equity | Daily P&L | Open Positions | Uptime     │
├──────────────────────────────────────┬───────────────────────────┤
│  EQUITY CURVE (Plotly line chart)    │  OPEN POSITIONS TABLE     │
│  - Shows last 7/30/90 days          │  - Symbol, direction,     │
│  - Drawdown overlay (shaded area)   │    entry, current,        │
│  - Trade markers (green=win,red=L)  │    unrealised P&L,        │
│                                      │    SL, TP distances      │
├──────────────────────────────────────┼───────────────────────────┤
│  RECENT SIGNALS LOG                  │  SYSTEM HEALTH            │
│  - Last 20 signals with outcomes    │  - WS status (🟢/🔴)      │
│  - LLM decision + reasoning         │  - OI poller status       │
│  - Signal grade badges              │  - Last heartbeat         │
│                                      │  - Kill switch status     │
│                                      │  - LLM cost today        │
└──────────────────────────────────────┴───────────────────────────┘

DATA SOURCE: SQLite (auto-refresh every 10 seconds)

IMPLEMENTATION NOTES:
- Use st.metric() for the top bar with delta indicators
- Equity curve: plotly.graph_objects with dual y-axis (equity + drawdown)
- Trade markers on equity curve: scatter trace with hover showing trade details
- Positions table: st.dataframe() with conditional formatting (green/red P&L)
- Signal log: st.expander() for each signal with full details
- Health panel: st.status() indicators with last update time
- Auto-refresh: st.rerun() with time.sleep(10) or st_autorefresh component
"""

def render_live_status(state_db: StateManager):
    # Top metrics bar
    col1, col2, col3, col4, col5 = st.columns(5)
    equity = state_db.get_current_equity_sync()
    daily_pnl = state_db.get_daily_pnl_sync()
    col1.metric("Equity", f"${equity:,.2f}")
    col2.metric("Daily P&L", f"${daily_pnl:,.2f}",
                delta=f"{daily_pnl/equity*100:+.2f}%" if equity else None)
    col3.metric("Open Positions", len(state_db.get_open_positions_sync()))
    col4.metric("Win Rate (30d)", f"{state_db.get_win_rate_sync(30):.0f}%")
    col5.metric("Drawdown", f"{state_db.get_current_drawdown_sync():.1f}%")

    # ... charts and tables as described above
```

### 13.4 Page: Backtest Lab

```python
# dashboard/pages/backtest_lab.py

"""
PURPOSE: Run backtests with any parameter combination and visualise results.
This is the "what if" sandbox.

LAYOUT:
┌────────────────────────────────────────────────────────────────────────┐
│  PARAMETER INPUT PANEL (sidebar or left column)                        │
│  ┌──────────────────────────────────────────────────────────────┐     │
│  │ Strategy Selection:  [x] Cascade  [x] Funding               │     │
│  │                                                               │     │
│  │ Cascade Parameters:                                           │     │
│  │   Price Deviation %:  ──────●──────  [3.0]                   │     │
│  │   OI Drop %:          ──────●──────  [2.0]                   │     │
│  │   Volume Spike X:     ──────●──────  [3.0]                   │     │
│  │   Take Profit %:      ──────●──────  [1.5]                   │     │
│  │   Stop Loss %:        ──────●──────  [2.0]                   │     │
│  │   Max Hold (min):     ──────●──────  [240]                   │     │
│  │                                                               │     │
│  │ Funding Parameters:                                           │     │
│  │   Spike Threshold:    ──────●──────  [0.03]                  │     │
│  │   Sustained Hours:    ──────●──────  [2]                     │     │
│  │   Take Profit %:      ──────●──────  [2.5]                   │     │
│  │   Stop Loss %:        ──────●──────  [1.5]                   │     │
│  │                                                               │     │
│  │ Risk Parameters:                                              │     │
│  │   Risk per Trade %:   ──────●──────  [1.0]                   │     │
│  │   Max Daily Loss %:   ──────●──────  [3.0]                   │     │
│  │                                                               │     │
│  │ Backtest Range:                                               │     │
│  │   Start: [2024-01-01]  End: [2025-01-01]                    │     │
│  │   Initial Equity: [$10,000]                                   │     │
│  │   Assets: [x] BTC [x] ETH                                   │     │
│  │                                                               │     │
│  │  [ 🚀 Run Backtest ]  [ Load Current Live Params ]           │     │
│  └──────────────────────────────────────────────────────────────┘     │
│                                                                        │
├────────────────────────────────────────────────────────────────────────┤
│  RESULTS PANEL (main area, shown after backtest completes)             │
│  ┌──────────────────────────────────────────────────────────────┐     │
│  │ SUMMARY TABLE:                                                │     │
│  │ Total Return | Sharpe | Sortino | Max DD | Win Rate |        │     │
│  │ Profit Factor | Avg R:R | # Trades | Avg Hold               │     │
│  ├──────────────────────────────────────────────────────────────┤     │
│  │ EQUITY CURVE (Plotly) with drawdown overlay                  │     │
│  ├──────────────────────────────────────────────────────────────┤     │
│  │ MONTHLY RETURNS HEATMAP (Plotly)                             │     │
│  │ Jan  Feb  Mar  Apr  May  Jun  Jul  Aug  Sep  Oct  Nov  Dec  │     │
│  │ 2024: +2.1 +0.8 -1.2 +3.4 +1.1 -0.5 +2.8 +4.2 -0.3 +1.9  │     │
│  ├──────────────────────────────────────────────────────────────┤     │
│  │ TRADE LOG TABLE (expandable):                                │     │
│  │ Date | Strategy | Symbol | Dir | Entry | Exit | P&L | Grade │     │
│  ├──────────────────────────────────────────────────────────────┤     │
│  │ STRATEGY BREAKDOWN:                                          │     │
│  │ Cascade: 45 trades, 68% WR, 2.1 PF, 1.8 avg R:R            │     │
│  │ Funding: 12 trades, 75% WR, 3.2 PF, 2.4 avg R:R            │     │
│  └──────────────────────────────────────────────────────────────┘     │
└────────────────────────────────────────────────────────────────────────┘

IMPLEMENTATION:
- Every slider maps to a config parameter path (e.g., "cascade.take_profit_pct")
- "Load Current Live Params" reads the active YAML config and sets all sliders
- "Run Backtest" constructs an AppConfig from slider values and calls BacktestEngine
- Results are cached in session_state so they persist across reruns
- Multiple backtest results can be stored for comparison (see Parameter Tuner)
"""

def render_backtest_lab(config: AppConfig, data_dir: str):
    st.header("🔬 Backtest Lab")

    with st.sidebar:
        st.subheader("Parameters")

        # Load presets
        col1, col2 = st.columns(2)
        if col1.button("Load Live Params"):
            # Read current config YAML and set session_state values
            pass
        if col2.button("Load Optimised"):
            # Read last optimisation result and set values
            pass

        st.divider()

        # Strategy toggles
        cascade_enabled = st.checkbox("Cascade Reversion", value=True)
        funding_enabled = st.checkbox("Funding Spike", value=True)

        if cascade_enabled:
            st.subheader("Cascade Parameters")
            c_dev = st.slider("Price Deviation %", 1.0, 10.0, 3.0, 0.5,
                             help="Min % price move from VWAP to trigger. "
                                  "Lower = more signals but more noise.")
            c_oi = st.slider("OI Drop %", 0.5, 8.0, 2.0, 0.5,
                            help="Min % OI drop to confirm liquidation. "
                                 "THE critical filter. Higher = fewer but cleaner signals.")
            c_vol = st.slider("Volume Spike X", 1.5, 10.0, 3.0, 0.5,
                             help="Min multiple of avg volume.")
            c_tp = st.slider("Take Profit %", 0.5, 5.0, 1.5, 0.25,
                            help="Target profit as % of entry.")
            c_sl = st.slider("Stop Loss %", 0.5, 5.0, 2.0, 0.25,
                            help="Max loss as % of entry.")
            c_hold = st.slider("Max Hold (min)", 30, 720, 240, 30)

        if funding_enabled:
            st.subheader("Funding Parameters")
            f_thresh = st.slider("Spike Threshold (hr)", 0.005, 0.1, 0.03, 0.005,
                                format="%.3f",
                                help="Funding rate per hour to trigger.")
            f_hours = st.slider("Sustained Hours", 1, 12, 2)
            f_tp = st.slider("Funding TP %", 0.5, 8.0, 2.5, 0.5)
            f_sl = st.slider("Funding SL %", 0.5, 5.0, 1.5, 0.5)

        st.subheader("Risk")
        r_per_trade = st.slider("Risk per Trade %", 0.1, 3.0, 1.0, 0.1)
        r_daily_max = st.slider("Max Daily Loss %", 0.5, 10.0, 3.0, 0.5)

        st.subheader("Backtest Range")
        start_date = st.date_input("Start", value=date(2024, 1, 1))
        end_date = st.date_input("End", value=date(2025, 1, 1))
        initial_equity = st.number_input("Initial Equity ($)", 1000, 1000000, 10000)

        run_btn = st.button("🚀 Run Backtest", type="primary", use_container_width=True)

    if run_btn:
        # Build config from slider values
        test_config = build_config_from_sliders(...)  # Maps slider values to AppConfig
        with st.spinner("Running backtest..."):
            result = asyncio.run(
                BacktestEngine(test_config, data_dir).run(
                    symbols=["BTC", "ETH"],
                    start_date=str(start_date),
                    end_date=str(end_date),
                    initial_equity=initial_equity,
                )
            )
        st.session_state["last_backtest"] = result
        st.session_state["backtest_history"].append({
            "params": extract_params(test_config),
            "result": result,
            "timestamp": datetime.now()
        })

    # Display results
    if "last_backtest" in st.session_state:
        render_backtest_results(st.session_state["last_backtest"])
```

### 13.5 Page: Parameter Tuner (THE KEY PAGE FOR TRADERS)

```python
# dashboard/pages/parameter_tuner.py

"""
PURPOSE: The trader's control center. Compare parameter sets side-by-side,
see the impact of changes before applying them to live trading.

THIS IS THE CRITICAL USER EXPERIENCE:
A trader thinks: "I wonder if tightening my OI filter from 2% to 3% would
improve quality." They adjust the slider, hit "Compare", and immediately
see: fewer trades but higher win rate and better Sharpe ratio. They then
hit "Apply to Live" and the change takes effect within 60 seconds.

LAYOUT:
┌──────────────────────────────────────────────────────────────────────┐
│  COMPARISON MODE:  [Current Live] vs [Proposed Changes]              │
│                                                                      │
│  ┌──────────────────────┐    ┌──────────────────────┐               │
│  │  CURRENT PARAMETERS  │    │  PROPOSED PARAMETERS  │               │
│  │                      │    │                       │               │
│  │  OI Drop: 2.0% ●    │    │  OI Drop: ──●── 3.0% │  ← slider    │
│  │  TP: 1.5%       ●    │    │  TP: ──●── 2.0%      │               │
│  │  SL: 2.0%       ●    │    │  SL: ──●── 2.0%      │               │
│  │  (read-only)         │    │  (adjustable)         │               │
│  └──────────────────────┘    └──────────────────────┘               │
│                                                                      │
│  [ ⚡ Run Comparison Backtest ]                                      │
│                                                                      │
├────────────────────────────┬─────────────────────────────────────────┤
│  CURRENT LIVE RESULTS      │  PROPOSED RESULTS                       │
│  (from live trade history) │  (from backtest)                        │
│                            │                                         │
│  Total Return: +12.3%      │  Total Return: +15.1%  ▲ +2.8%        │
│  Sharpe: 1.8               │  Sharpe: 2.1           ▲ +0.3         │
│  Max Drawdown: -5.2%       │  Max Drawdown: -4.1%   ▲ better       │
│  Win Rate: 65%             │  Win Rate: 72%         ▲ +7%          │
│  Trades: 48                │  Trades: 31            ▼ -17           │
│  Profit Factor: 1.9        │  Profit Factor: 2.4    ▲ +0.5         │
│                            │                                         │
│  ┌────────────────────┐    │  ┌────────────────────┐                │
│  │  Equity Curve      │    │  │  Equity Curve      │                │
│  │  (from trades DB)  │    │  │  (from backtest)   │                │
│  └────────────────────┘    │  └────────────────────┘                │
├────────────────────────────┴─────────────────────────────────────────┤
│  PARAMETER SENSITIVITY CHART                                         │
│  (Shows how each parameter affects Sortino ratio when varied)        │
│                                                                      │
│  OI Drop %:    ███████████████░░░░░░  sweet spot: 2.0-3.5%          │
│  TP %:         ████████████████░░░░░  sweet spot: 1.0-2.0%          │
│  Volume X:     █████████████░░░░░░░░  sweet spot: 2.5-4.0x          │
│                                                                      │
│  (Generated from last optimisation run, or run fresh)                │
├──────────────────────────────────────────────────────────────────────┤
│  ┌────────────────────────────────────────────────────────────────┐  │
│  │  [ 🟢 Apply Proposed Params to Live ]    [ Save as Preset ]   │  │
│  │                                                                │  │
│  │  ⚠️ This will modify live trading parameters.                  │  │
│  │  Changes take effect within 60 seconds via hot-reload.         │  │
│  │  Risk parameters (max drawdown, kill switch) require restart.  │  │
│  └────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘

IMPLEMENTATION DETAILS:

1. PARAMETER SENSITIVITY CHART:
   - For each parameter, run backtest with all other params fixed at current values
   - Vary the target parameter across its range in 8-10 steps
   - Plot Sortino ratio (y-axis) vs parameter value (x-axis)
   - Highlight the "plateau" region where performance is stable
   - This is computed in batch and cached (expensive, so run on-demand)

2. APPLY TO LIVE WORKFLOW:
   a. User clicks "Apply Proposed Params to Live"
   b. Dashboard shows confirmation dialog with exact changes:
      "OI Drop: 2.0% → 3.0%, Take Profit: 1.5% → 2.0%"
   c. User confirms
   d. Dashboard writes new values to config/strategies/cascade_reversion.yaml
   e. Bot's ConfigManager detects file change via watchdog
   f. Bot validates new config with Pydantic
   g. If valid: hot-reload takes effect for next signal evaluation
   h. If invalid: bot logs error, keeps old config, dashboard shows error

3. COMPARISON METHODOLOGY:
   - "Current Live Results" uses actual trade history from SQLite (not backtest)
   - "Proposed Results" uses backtest over the SAME time period as live history
   - This is an honest comparison: real execution vs simulated
   - Caveat displayed: "Backtest may differ from live due to execution quality, slippage"

4. PRESETS:
   - Save any parameter combination as a named preset
   - Presets stored in config/presets/ as YAML files
   - Quick-load presets for comparison
   - Built-in presets: "conservative", "moderate", "aggressive"
"""

def render_parameter_tuner(config: AppConfig, state_db: StateManager, data_dir: str):
    st.header("🎛️ Parameter Tuner")

    # Two-column comparison layout
    col_current, col_proposed = st.columns(2)

    with col_current:
        st.subheader("Current Live Parameters")
        # Display current config values (read-only)
        display_params_readonly(config)

        # Show actual live performance metrics
        live_trades = state_db.get_all_trades_sync(days=90)
        if live_trades:
            live_metrics = PerformanceAnalyser.compute_metrics_from_trades(live_trades)
            display_metrics_card(live_metrics, label="Live Performance (90d)")

    with col_proposed:
        st.subheader("Proposed Parameters")
        # Editable sliders for each parameter
        proposed = {}
        proposed["cascade.oi_drop_pct"] = st.slider(
            "OI Drop %", 0.5, 8.0, config.cascade.oi_drop_pct, 0.5,
            key="proposed_oi_drop",
            help="Increase to filter for stronger liquidation events only"
        )
        proposed["cascade.take_profit_pct"] = st.slider(
            "Take Profit %", 0.5, 5.0, config.cascade.take_profit_pct, 0.25,
            key="proposed_tp"
        )
        proposed["cascade.stop_loss_pct"] = st.slider(
            "Stop Loss %", 0.5, 5.0, config.cascade.stop_loss_pct, 0.25,
            key="proposed_sl"
        )
        # ... all other adjustable parameters ...

        # Highlight what changed
        changes = {k: v for k, v in proposed.items()
                  if v != get_nested_config_value(config, k)}
        if changes:
            st.info(f"📝 {len(changes)} parameter(s) modified")
            for k, v in changes.items():
                old = get_nested_config_value(config, k)
                st.write(f"  `{k}`: {old} → **{v}**")

    # Comparison backtest
    if st.button("⚡ Run Comparison Backtest", type="primary"):
        proposed_config = apply_overrides(config, proposed)
        # Determine date range from live trading history
        first_trade = state_db.get_first_trade_date_sync()
        last_trade = state_db.get_last_trade_date_sync()

        with st.spinner(f"Backtesting {first_trade} to {last_trade}..."):
            result = asyncio.run(
                BacktestEngine(proposed_config, data_dir).run(
                    symbols=["BTC", "ETH"],
                    start_date=str(first_trade),
                    end_date=str(last_trade),
                    initial_equity=state_db.get_equity_at_date_sync(first_trade)
                )
            )
        st.session_state["comparison_result"] = result

    # Side-by-side results
    if "comparison_result" in st.session_state:
        render_comparison(live_metrics, st.session_state["comparison_result"])

    # Parameter sensitivity section
    st.divider()
    st.subheader("Parameter Sensitivity Analysis")
    st.caption("Shows how Sortino ratio changes as each parameter varies. "
               "Green zone = robust region. Red zone = fragile.")

    if st.button("Run Sensitivity Analysis (takes 2-5 min)"):
        with st.spinner("Computing parameter sensitivity..."):
            sensitivity = compute_sensitivity(config, data_dir)
        st.session_state["sensitivity"] = sensitivity

    if "sensitivity" in st.session_state:
        render_sensitivity_charts(st.session_state["sensitivity"])

    # Apply button
    st.divider()
    if changes:
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            if st.button("🟢 Apply to Live", type="primary"):
                st.session_state["confirm_apply"] = True

        if st.session_state.get("confirm_apply"):
            st.warning("⚠️ This will modify live trading parameters.")
            st.write("Changes:")
            for k, v in changes.items():
                old = get_nested_config_value(config, k)
                st.write(f"  `{k}`: {old} → **{v}**")
            col_y, col_n = st.columns(2)
            if col_y.button("✅ Confirm"):
                write_config_changes(changes)  # Writes to YAML files
                st.success("Parameters updated. Bot will reload within 60 seconds.")
                st.session_state["confirm_apply"] = False
            if col_n.button("❌ Cancel"):
                st.session_state["confirm_apply"] = False

        with col2:
            preset_name = st.text_input("Save as preset:", placeholder="my_params_v2")
            if st.button("💾 Save") and preset_name:
                save_preset(preset_name, proposed)
                st.success(f"Saved as '{preset_name}'")


def compute_sensitivity(config: AppConfig, data_dir: str) -> dict:
    """
    For each tuneable parameter, run backtests across its range
    while holding all other parameters fixed at current values.

    Returns: {
        "cascade.oi_drop_pct": {
            "values": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
            "sortino": [0.8, 1.2, 1.6, 1.9, 2.0, 2.1, 1.8, 1.5],
            "sharpe":  [...],
            "num_trades": [120, 85, 62, 48, 38, 29, 22, 16],
            "win_rate": [0.55, 0.60, 0.64, 0.68, 0.70, 0.72, 0.71, 0.69],
        },
        ...
    }
    """
    # Implementation: parallel backtest runs using ProcessPoolExecutor
    pass
```

### 13.6 Page: Trade Journal

```python
# dashboard/pages/trade_journal.py

"""
PURPOSE: Detailed analysis of every trade taken by the bot.
A trader uses this to understand WHAT is working and WHY.

FEATURES:
1. Filterable trade table (by strategy, symbol, grade, outcome, date range)
2. Individual trade drill-down:
   - Entry/exit chart (1m candle chart with entry/exit markers, SL/TP lines)
   - Full indicator snapshot at signal time
   - LLM reasoning for this trade
   - Market context (what were other assets doing?)
3. Aggregate analytics:
   - Performance by signal grade (A vs B vs C)
   - Performance by time of day / day of week
   - Performance by market regime (trending vs ranging)
   - Win rate by R:R bucket
   - LLM accuracy (did SKIP decisions avoid losers? did TAKE_REDUCED help?)
4. LLM decision analysis:
   - Table: trades where LLM said SKIP — would they have been winners?
   - Table: trades where LLM said TAKE_REDUCED — was reduction helpful?
   - LLM accuracy score: % of SKIP decisions that avoided losers
   - This data helps tune the LLM system prompt over time

CRITICAL FOR TRADER:
The grade breakdown answers the key question:
"Are Grade C signals worth taking, or should I only trade Grade A/B?"
If Grade C signals have 45% win rate but Grade A has 78%, the trader
can disable Grade C in config and immediately improve performance.

Similarly, the time-of-day analysis might reveal:
"Asian session cascades (00:00-08:00 UTC) have 80% win rate
 but European session cascades only 55%."
The trader can then add time filters to the strategy config.
"""
```

### 13.7 Page: System Config

```python
# dashboard/pages/system_config.py

"""
PURPOSE: View and manage system-level configuration.

FEATURES:
1. Full config viewer (current active YAML, syntax highlighted)
2. Kill switch controls:
   - Status indicator (🟢 Normal / 🔴 ACTIVE)
   - Manual reset button (with confirmation)
3. Execution mode switcher:
   - Live ↔ Paper mode (requires confirmation + restart)
4. LLM controls:
   - Enable/disable LLM consultation
   - View daily API cost
   - View recent LLM decisions with latencies
5. Data health:
   - WebSocket connection age
   - Last OI poll timestamp
   - Data gaps in last 24h
6. Restart controls:
   - Graceful restart (closes positions first)
   - Hard restart (keeps positions, just restarts bot)
"""
```

---

## 14. NOTIFICATION & MONITORING SYSTEM

```python
# src/notifier.py

class Notifier:
    """
    Telegram notifications for trading events.

    Message templates:
    - SIGNAL: "🔍 {strategy} signal on {symbol}: {direction} (Grade {grade})"
    - LLM DECISION: "🤖 LLM: {decision} — {reasoning}"
    - TRADE OPENED: "🟢 {direction} {symbol} @ ${entry} | Size: ${notional} | SL: ${sl} | TP: ${tp}"
    - TRADE CLOSED: "🔴 Closed {symbol} | PnL: {pnl_pct}% (${pnl_usd}) | Reason: {reason}"
    - DAILY SUMMARY: "📊 Daily: {pnl_pct}% | Equity: ${equity} | Trades: {n} | W/L: {wins}/{losses}"
    - ERROR: "⚠️ {error_type}: {message}"
    - KILL SWITCH: "🚨 KILL SWITCH ACTIVATED — Drawdown {dd}% — ALL TRADING STOPPED"
    """
    pass
```

---

## 15. DEPLOYMENT & OPERATIONS

### 15.1 VPS Deployment

```yaml
# docker-compose.yaml
version: '3.8'
services:
  agent:
    build: .
    restart: unless-stopped
    environment:
      - HYPERAGENT_MODE=live
      - HYPERLIQUID_API_KEY=${HYPERLIQUID_API_KEY}
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
      - TELEGRAM_BOT_TOKEN=${TELEGRAM_BOT_TOKEN}
      - TELEGRAM_CHAT_ID=${TELEGRAM_CHAT_ID}
    volumes:
      - ./data:/app/data          # Persistent state
      - ./config:/app/config      # Configuration
      - ./logs:/app/logs          # Logs
    deploy:
      resources:
        limits:
          memory: 512M
          cpus: '0.5'

  dashboard:
    build:
      context: .
      dockerfile: Dockerfile.dashboard
    ports:
      - "8501:8501"
    volumes:
      - ./data:/app/data:ro       # Read-only access to state
      - ./config:/app/config
    depends_on:
      - agent

  # External health monitoring
  healthcheck:
    build:
      context: .
      dockerfile: Dockerfile.healthcheck
    environment:
      - AGENT_HEALTH_URL=http://agent:8080/health
      - TELEGRAM_BOT_TOKEN=${TELEGRAM_BOT_TOKEN}
      - TELEGRAM_CHAT_ID=${TELEGRAM_CHAT_ID}
```

### 15.2 Systemd Alternative (simpler)

```ini
# /etc/systemd/system/hyperagent.service
[Unit]
Description=HyperAgent Trading Bot
After=network.target

[Service]
Type=simple
User=hyperagent
WorkingDirectory=/opt/hyperagent
ExecStart=/opt/hyperagent/venv/bin/python -m src.main --mode live
Restart=always
RestartSec=10
# Safety: limit what the process can do
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=/opt/hyperagent/data /opt/hyperagent/logs

[Install]
WantedBy=multi-user.target
```

---

## 16. TESTING STRATEGY

### 16.1 Test Pyramid

```
Unit Tests (fast, no network):
├── test_indicator_engine.py     — Verify RSI, ATR, VWAP calculations against known values
├── test_risk_manager.py         — Position sizing, limit checks, kill switch logic
├── test_strategy_cascade.py     — Signal detection with synthetic data
├── test_strategy_funding.py     — Funding spike detection with synthetic data
├── test_fill_simulator.py       — Slippage and fee calculations
└── test_config_manager.py       — Configuration validation, merging, edge cases

Integration Tests (may use testnet):
├── test_data_engine_live.py     — WebSocket connection, data freshness
├── test_full_signal_flow.py     — Signal → LLM → Risk → Execution pipeline
└── test_testnet_execution.py    — Place and cancel orders on testnet

System Tests:
├── test_crash_recovery.py       — Kill process, restart, verify state recovery
├── test_kill_switch.py          — Verify emergency shutdown works end-to-end
└── test_backtest_live_parity.py — Run same scenario in backtest and paper mode, compare
```

---

## 17. BUILD SEQUENCE

The implementation should proceed in this exact order. Each phase produces a working, testable artifact.

### Phase 1: Foundation (Days 1-3)
1. Set up project structure, dependencies, pyproject.toml
2. Implement ConfigManager with Pydantic validation
3. Implement StateManager with SQLite schema
4. Implement logging with structlog
5. Write unit tests for config and state
6. **Deliverable: Project skeleton that starts, loads config, creates DB**

### Phase 2: Data Layer (Days 4-7)
1. Implement DataEngine with WebSocket subscriptions
2. Implement REST poller for OI and funding
3. Implement AssetState with all data structures
4. Implement historical data downloader script
5. Test against Hyperliquid testnet
6. **Deliverable: Running data feed printing live BTC/ETH data**

### Phase 3: Indicators (Days 8-9)
1. Implement IndicatorEngine with all indicators
2. Write unit tests with known data → known indicator values
3. **Deliverable: Live indicator computation printing to console**

### Phase 4: Strategies (Days 10-14)
1. Implement BaseStrategy interface
2. Implement CascadeReversionStrategy with full signal logic
3. Implement FundingSpikeStrategy with full signal logic
4. Implement StrategyEngine orchestrator
5. Write comprehensive unit tests with synthetic market data
6. **Deliverable: Strategies detecting signals on live data (log only, no trading)**

### Phase 5: Backtesting (Days 15-20)
1. Implement BacktestEngine
2. Implement FillSimulator
3. Implement PerformanceAnalyser
4. Download historical data for BTC/ETH (2024-present)
5. Run initial backtests, validate results make sense
6. Implement report generator (HTML)
7. **Deliverable: Complete backtest with performance report**

### Phase 6: Parameter Optimisation (Days 21-23)
1. Implement ParameterOptimiser with walk-forward
2. Implement stability analysis
3. Run optimisation, document optimal parameters
4. **Deliverable: Optimised parameters with OOS validation report**

### Phase 7: Risk Manager (Days 24-26)
1. Implement full RiskManager with all limit checks
2. Implement position sizing with grade adjustment
3. Implement kill switch with emergency close
4. Write extensive unit tests
5. **Deliverable: Risk manager passing all tests**

### Phase 8: LLM Layer (Days 27-29)
1. Implement LLMConsultant with context builder
2. Implement response parsing and validation
3. Implement cost tracking and circuit breaker
4. Test with real Claude API calls on sample signals
5. **Deliverable: LLM consultation working on test signals**

### Phase 9: Execution Engine (Days 30-34)
1. Implement ExecutionEngine with Hyperliquid SDK
2. Implement order placement with TP/SL (bulk_orders)
3. Implement fill tracking
4. Implement reconciliation
5. Test on Hyperliquid testnet — place and close real testnet orders
6. **Deliverable: Bot trading on testnet with all components connected**

### Phase 10: Notifications & Dashboard (Days 35-38)
1. Implement Telegram Notifier
2. Implement Streamlit dashboard (live status, trade journal)
3. Implement parameter tuner page
4. **Deliverable: Full dashboard with live monitoring**

### Phase 11: Integration & Hardening (Days 39-42)
1. End-to-end testing on testnet (run for 48+ hours)
2. Crash recovery testing
3. Kill switch testing
4. Edge case handling (WS disconnect during trade, etc.)
5. Code review of all safety-critical paths
6. **Deliverable: Battle-tested system ready for mainnet**

### Phase 12: Production Deployment (Days 43-45)
1. Deploy to VPS
2. Start with MINIMAL capital ($200-500)
3. Monitor for 1-2 weeks
4. Gradually increase capital as confidence builds
5. **Deliverable: Live autonomous trading agent**

---

## APPENDIX A: Critical Safety Checklist

Before going live, verify ALL of the following:

- [ ] API wallet is used (not main wallet)
- [ ] API wallet cannot withdraw/transfer funds
- [ ] Kill switch tested and working
- [ ] Max drawdown limit set and tested
- [ ] Daily loss limit tested
- [ ] Position size never exceeds configured maximum
- [ ] LLM cannot increase position size
- [ ] LLM cannot disable stop loss
- [ ] All orders have stop loss attached
- [ ] Crash recovery tested (kill -9 during open position, restart, verify recovery)
- [ ] Reconciliation detects orphaned positions
- [ ] Emergency close tested
- [ ] Telegram alerts working for errors and kill switch
- [ ] Logs capture every decision and order
- [ ] Backtest results reviewed and realistic
- [ ] Paper traded for at least 48 hours without issues
- [ ] Testnet traded for at least 1 week

---

## APPENDIX B: Environment Variables

```bash
# Required
HYPERLIQUID_API_KEY=<api_wallet_private_key>
HYPERLIQUID_ACCOUNT_ADDRESS=<main_wallet_public_address>
ANTHROPIC_API_KEY=<claude_api_key>

# Notifications
TELEGRAM_BOT_TOKEN=<bot_token>
TELEGRAM_CHAT_ID=<chat_id>

# Optional overrides
HYPERAGENT_MODE=testnet    # backtest|paper|testnet|live
HYPERAGENT_LOG_LEVEL=INFO
```

---

*Document version: 1.0*
*Last updated: 2026-02-09*
*Author: Claude (Quant Trader + Software Engineer specification)*
