import os
import time
import re
import shutil
import logging
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import MetaTrader5 as mt5
import pandas as pd
import pytz
from tqdm import tqdm


# ================= CONFIGURATION =================
BASE_DIR = r"C:\MT5 Data"
PEPPERSTONE_TERMINAL = r"c:\Program Files\Pepperstone MetaTrader 5\terminal64.exe"
TIMEZONE = pytz.utc
MAX_RETRIES = 5
RETRY_DELAY = 2
MAX_WORKERS = 8  # adjust based on CPU cores

MERGED_DAILY = os.path.join(BASE_DIR, "merged_data", "daily_data")
MERGED_WEEKLY = os.path.join(BASE_DIR, "merged_data", "weekly_data")
BACKUP_DIR = os.path.join(BASE_DIR, "backup")

# ==================================================


# ---------------- LOGGING ----------------
def setup_logging():
    os.makedirs(BASE_DIR, exist_ok=True)
    log_file = os.path.join(BASE_DIR, "pipeline_log.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("PipelineLogger")


logger = setup_logging()


# ---------------- BACKUP & CLEAN ----------------
def backup_and_clean():
    """Backup existing data folders to backup dir and clear them."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_subdir = os.path.join(BACKUP_DIR, timestamp)
    os.makedirs(backup_subdir, exist_ok=True)

    folders_to_backup = [
        MERGED_DAILY,
        MERGED_WEEKLY,
    ]

    for folder in folders_to_backup:
        if os.path.exists(folder):
            dest = os.path.join(backup_subdir, Path(folder).name)
            try:
                shutil.move(folder, dest)
                logger.info(f"Backed up {folder} -> {dest}")
            except Exception as e:
                logger.warning(f"Could not back up {folder}: {e}")

    os.makedirs(MERGED_DAILY, exist_ok=True)
    os.makedirs(MERGED_WEEKLY, exist_ok=True)


# ---------------- UTILS ----------------
def sanitize_broker_name(broker_name: str) -> str:
    sanitized = re.sub(r'[^\w\-]', '_', broker_name)
    sanitized = re.sub(r'_+', '_', sanitized)
    return sanitized.strip('_')


def initialize_mt5(terminal_path: str) -> bool:
    for attempt in range(1, MAX_RETRIES + 1):
        if mt5.initialize(path=terminal_path):
            info = mt5.terminal_info()
            if info and info.connected:
                return True
            else:
                logger.warning("MT5 initialized but not connected.")
        else:
            logger.error(f"MT5 init failed: {mt5.last_error()}")

        logger.info(f"Retrying MT5 connection ({attempt}/{MAX_RETRIES})...")
        time.sleep(RETRY_DELAY)

    return False


def get_broker_info():
    terminal_info = mt5.terminal_info()
    account_info = mt5.account_info()
    if terminal_info and account_info:
        return terminal_info.company, account_info.server
    return "Unknown", "Unknown"


def get_timeframes():
    return {
        "W1": mt5.TIMEFRAME_W1,
        "D1": mt5.TIMEFRAME_D1
    }


def get_symbol_data(symbol, timeframe) -> pd.DataFrame:
    try:
        mt5.symbol_select(symbol.name, True)
    except Exception as e:
        logger.warning(f"Failed to select symbol {symbol.name}: {e}")
        return pd.DataFrame()

    utc_from = datetime(1980, 1, 1, tzinfo=TIMEZONE)

    for attempt in range(MAX_RETRIES):
        try:
            rates = mt5.copy_rates_range(
                symbol.name, timeframe, utc_from, datetime.now(TIMEZONE)
            )
            if rates is not None and len(rates) > 0:
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
                df["symbol"] = symbol.name
                df.rename(columns={"tick_volume": "volume"}, inplace=True)
                df = df[["symbol", "time", "open", "high", "low", "close", "volume"]]
                df['time'] = df['time'].apply(lambda x: int(x.timestamp()))
                return df
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                logger.error(f"Failed to fetch {symbol.name} {timeframe} after {MAX_RETRIES} attempts: {e}")

        time.sleep(RETRY_DELAY)

    return pd.DataFrame()


# ---------------- DATA COLLECTION ----------------
def download_symbol(symbol, tf_name, tf_const, folder_path):
    """Download data for a single symbol + timeframe."""
    try:
        df = get_symbol_data(symbol, tf_const)
        if not df.empty:
            file_name = f"{symbol.name}_{tf_name}.csv"
            file_path = os.path.join(folder_path, file_name)
            df.to_csv(file_path, index=False)
            logger.info(f"Completed download for {symbol.name} {tf_name}, saved to {file_path}")
            return True
        else:
            logger.warning(f"No data for {symbol.name} {tf_name}")
    except Exception as e:
        logger.warning(f"Failed {symbol.name} {tf_name}: {e}")
    logger.info(f"Finished processing {symbol.name} {tf_name}")
    return False


def process_broker_data(terminal_path: str, broker_label: str):
    logger.info(f"Processing broker: {broker_label}")

    if not initialize_mt5(terminal_path):
        logger.error(f"Failed to connect to {broker_label}")
        return

    broker_name, server = get_broker_info()
    logger.info(f"Connected to {broker_name} ({server})")

    symbols = mt5.symbols_get()
    logger.info(f"Found {len(symbols)} symbols in {broker_label}")

    timeframes = get_timeframes()

    for tf_name, tf_const in timeframes.items():
        folder_path = MERGED_DAILY if tf_name == "D1" else MERGED_WEEKLY

        logger.info(f"Saving {tf_name} data to {folder_path}")

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(download_symbol, symbol, tf_name, tf_const, folder_path): symbol.name
                for symbol in symbols
            }
            for f in tqdm(as_completed(futures), total=len(futures), desc=f"{broker_label} {tf_name}", ncols=100):
                pass  # progress bar only

    mt5.shutdown()




# ---------------- CLEANING ----------------
def remove_files_with_pattern(directory: str, pattern: str):
    for filename in os.listdir(directory):
        if filename.endswith('.csv') and pattern in filename:
            try:
                os.remove(os.path.join(directory, filename))
                logger.info(f"Removed {filename}")
            except Exception as e:
                logger.warning(f"Could not remove {filename}: {e}")


def delete_csv_with_dash(directory: str):
    """Delete CSVs that contain '-' in their name."""
    for filename in os.listdir(directory):
        if filename.endswith('.csv') and '-' in filename:
            file_path = os.path.join(directory, filename)
            try:
                os.remove(file_path)
                logger.info(f"Deleted {filename}")
            except Exception as e:
                logger.warning(f"Could not delete {filename}: {e}")


# ---------------- MAIN PIPELINE ----------------
def main():
    start = time.time()
    logger.info("=== Starting Full Data Pipeline ===")

    backup_and_clean()

    process_broker_data(PEPPERSTONE_TERMINAL, "Pepperstone")

    for pattern in ["-24", "-f"]:
        remove_files_with_pattern(MERGED_WEEKLY, pattern)
        remove_files_with_pattern(MERGED_DAILY, pattern)

    delete_csv_with_dash(MERGED_WEEKLY)
    delete_csv_with_dash(MERGED_DAILY)

    logger.info(f"Pipeline completed in {timedelta(seconds=int(time.time() - start))}")


if __name__ == "__main__":
    main()
