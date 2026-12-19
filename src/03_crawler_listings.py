import os
import time
import requests
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(ROOT, "data", "acquisition_new", "nhatot_listings_raw.csv")
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)


def crawl_nhatot_hcm(target_rows=4500):
    """Thu thập tin rao bán nhà đất tại TP.HCM từ API công khai của Nhà Tốt."""
    url = "https://gateway.chotot.com/v1/public/ad-listing"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    records = []
    offset = 0
    limit = 50  # Mỗi lần gọi lấy 50 tin

    print(f"Bắt đầu thu thập mục tiêu {target_rows} tin từ Nhà Tốt...")
    consecutive_errors = 0
    max_pages = 150
    seen = set()
    while len(records) < target_rows and offset < limit * max_pages:
        params = {
            "cg": "1000",         # Danh mục Bất động sản
            "region_v2": "13000", # TP.HCM
            "st": "s,k",          # Tin cần bán
            "limit": limit,
            "o": offset,
        }
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            if resp.status_code != 200:
                print(f"Cảnh báo HTTP {resp.status_code} tại offset {offset}, tạm dừng 3s...")
                consecutive_errors += 1
                if resp.status_code in (401, 403) or consecutive_errors >= 3:
                    break
                time.sleep(3 * consecutive_errors)
                continue

            consecutive_errors = 0
            data = resp.json()
            ads = data.get("ads", [])
            if not ads:
                print("Đã hết tin rao để lấy.")
                break

            for ad in ads:
                listing_id = str(ad.get("list_id") or "")
                if not listing_id or listing_id in seen:
                    continue
                seen.add(listing_id)
                records.append({
                    "listing_id": str(ad.get("list_id", "")),
                    "title": ad.get("subject", ""),
                    "property_type": ad.get("category_name", ""),
                    "district": ad.get("area_name", ""),
                    "ward": ad.get("ward_name", ""),
                    "region": ad.get("region_name", "TP.HCM"),
                    "area_m2": ad.get("size", None),
                    "bedrooms": ad.get("rooms", None),
                    "toilets": ad.get("toilets", None),
                    "floors": ad.get("floors", None),
                    "legal_status": ad.get("property_legal_document", None),
                    "price_vnd": ad.get("price", None),
                    "price_text": ad.get("price_string", ""),
                    "list_time": ad.get("date", ""),
                    "url": f"https://www.nhatot.com/{ad.get('list_id')}.htm",
                    "source": "nhatot.com",
                })

                if len(records) >= target_rows:
                    break
            offset += limit
            print(f"Đã lấy: {len(records)}/{target_rows} dòng...")
            time.sleep(0.5)
        except Exception as e:
            print(f"Lỗi tại offset {offset}: {e}")
            break

    df = pd.DataFrame(records).drop_duplicates(subset=["listing_id"])
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nHoàn tất! Đã lưu {len(df)} dòng sạch trùng lặp vào: {OUTPUT_PATH}")


if __name__ == "__main__":
    crawl_nhatot_hcm(target_rows=4500)