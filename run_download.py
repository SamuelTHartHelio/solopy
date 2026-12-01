"""Edit the settings below, then run: python run_download.py."""

from download_solo import download_solo


START_DATE = "2024-05-01"
STOP_DATE = "2026-06-30"
PRODUCTS = ["mag_1min", "sis_30min","ept_1min"]
DATA_DIR = '/Users/shart/Nextcloud/Shared/NC_Hart/solo/Data/'


if __name__ == "__main__":
    files = download_solo(START_DATE, STOP_DATE, PRODUCTS, data_dir=DATA_DIR)
    print(f"Downloaded {len(files)} new file(s).")
    for file in files:
        print(file)
