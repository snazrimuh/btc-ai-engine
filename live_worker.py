"""
BTC AI Engine v2 - Live Hourly Inference Worker & Webhook Pusher for CryptoSpotter.

Usage:
  python live_worker.py --dry-run          # Test inference on live closed 1H bar without webhook push
  python live_worker.py                    # Run once, log locally + push to CRYPTOSPOTTER_WEBHOOK_URL
  python live_worker.py --loop             # Run continuously at every closed 1H boundary (+8s)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from live_engine import BtcAiV2Predictor


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _append_local_audit_log(log_dir: Path, payload: dict, push_result: dict | None) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "btc_ai_inference_audit.jsonl"
    record = {
        "loggedAtUtc": datetime.now(timezone.utc).isoformat(),
        "barOpenTime": payload["barOpenTime"],
        "barCloseTime": payload["barCloseTime"],
        "closePrice": payload["closePrice"],
        "entryPrice": payload["entryPrice"],
        "decision": payload["decision"],
        "decisionReason": payload["decisionReason"],
        "pLongEff": payload["pLongEff"],
        "pShortEff": payload["pShortEff"],
        "probMargin": payload["probMargin"],
        "thresholdUsed": payload["thresholdUsed"],
        "atrPct1h": payload["atrPct1h"],
        "tpPrice": payload["tpPrice"],
        "slPrice": payload["slPrice"],
        "recommendedRiskPct": payload["recommendedRiskPct"],
        "recommendedPosSize": payload["recommendedPosSize"],
        "confidenceTier": payload["confidenceTier"],
        "macroRegime": payload["macroRegime"],
        "lowVolGuardActive": payload["lowVolGuardActive"],
        "rawContext": payload["rawContext"],
        "webhookPush": push_result,
    }
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_file


def _push_to_webhook(webhook_url: str, secret: str, payload: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    if secret:
        headers["Authorization"] = f"Bearer {secret}"
    last_err = None
    for attempt in range(3):
        try:
            resp = requests.post(webhook_url, json=payload, headers=headers, timeout=25)
            resp.raise_for_status()
            return {"ok": True, "statusCode": resp.status_code, "response": resp.json()}
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))
    return {"ok": False, "error": last_err}


def _run_single_predictor(predictor: BtcAiV2Predictor, dry_run: bool = False) -> int:
    payload = predictor.run_live_inference()
    webhook_url = (
        os.environ.get("CRYPTOSPOTTER_WEBHOOK_URL", "").strip()
        or os.environ.get("IDXSPOTTER_WEBHOOK_URL", "").strip()
    )
    cron_secret = os.environ.get("CRON_SECRET", "").strip()
    log_dir = Path(os.environ.get("BTC_AI_LOG_DIR", "logs"))

    push_res = None
    if not dry_run:
        if not webhook_url:
            print("[WARN] CRYPTOSPOTTER_WEBHOOK_URL belum diset — hanya menulis log lokal.", file=sys.stderr)
            push_res = {"ok": False, "skipped": True, "reason": "CRYPTOSPOTTER_WEBHOOK_URL_MISSING"}
        else:
            push_res = _push_to_webhook(webhook_url, cron_secret, payload)
    else:
        push_res = {"ok": True, "dryRun": True}

    log_path = _append_local_audit_log(log_dir, payload, push_res)

    summary = {k: v for k, v in payload.items() if k != "recentBars1h"}
    summary["recentBarsCount"] = len(payload.get("recentBars1h", []))
    summary["logFile"] = str(log_path.resolve())
    summary["webhookPush"] = push_res
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not dry_run and webhook_url and not (push_res or {}).get("ok"):
        return 1
    return 0


def run_once(predictors: list[BtcAiV2Predictor] | BtcAiV2Predictor, dry_run: bool = False) -> int:
    items = predictors if isinstance(predictors, list) else [predictors]
    rc = 0
    for pred in items:
        if _run_single_predictor(pred, dry_run=dry_run) != 0:
            rc = 1
    return rc


def _seconds_until_next_hour(offset_sec: int = 8) -> float:
    now = datetime.now(timezone.utc)
    nxt = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)) + timedelta(seconds=offset_sec)
    return max((nxt - now).total_seconds(), 5.0)


def main() -> int:
    root = Path(__file__).resolve().parent
    _load_dotenv(root / ".env")

    parser = argparse.ArgumentParser(description="BTC AI Engine v3 Live Hourly Worker")
    parser.add_argument("--dry-run", action="store_true", help="Run inference & print output without pushing webhook")
    parser.add_argument("--loop", action="store_true", help="Keep running at every closed 1H candle boundary (+8s UTC)")
    parser.add_argument("--artifacts", default=str(root / "artifacts_v5_multiscale"), help="Path to artifacts directory")
    args = parser.parse_args()

    art_path = Path(args.artifacts)
    predictors = [BtcAiV2Predictor(art_path)]
    eth_cfg = art_path / "inference_config_eth.json"
    if eth_cfg.exists():
        predictors.append(BtcAiV2Predictor(art_path, config_filename="inference_config_eth.json"))

    if not args.loop:
        return run_once(predictors, dry_run=args.dry_run)

    print("[Worker] Mode --loop aktif. Menjalankan siklus awal lalu menunggu penutupan candle 1H UTC berikutnya...")
    while True:
        try:
            run_once(predictors, dry_run=args.dry_run)
        except Exception as exc:
            print(f"[Worker Error] {datetime.now(timezone.utc).isoformat()} - {exc}", file=sys.stderr)
        wait_s = _seconds_until_next_hour(8)
        print(f"[Worker] Tidur {wait_s:.0f} detik sampai penutupan candle 1H UTC berikutnya...", flush=True)
        time.sleep(wait_s)


if __name__ == "__main__":
    raise SystemExit(main())
