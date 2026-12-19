
import csv
import hashlib
import json
import os
import re
import time
from datetime import datetime
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(BASE_DIR, "data", "raw", "cafeland_projects.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "acquisition_new", "cafeland")
LOG_DIR = os.path.join(BASE_DIR, "data", "acquisition_new", "cafeland", "logs")

PROJECTS_CSV = os.path.join(OUTPUT_DIR, "projects.csv")
PROJECTS_JSONL = os.path.join(OUTPUT_DIR, "projects.jsonl")
IMAGES_CSV = os.path.join(OUTPUT_DIR, "images.csv")
CRAWL_LOG = os.path.join(LOG_DIR, "crawl_log.csv")

REQUEST_DELAY = 1.0
REQUEST_TIMEOUT = 20

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/150.0.0.0 Safari/537.36"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# ============================================================
# HEADERS
# ============================================================

PROJECT_HEADERS = [
    "project_id",
    "project_name",
    "project_url",
    "location",
    "property_type",
    "investor",
    "contractor",
    "total_area",
    "construction_area",
    "floor_area",
    "construction_density",
    "public_facilities",
    "start_date",
    "completion_date",
    "investment_capital",
    "updated_date",
    "description",
    "legal",
    "progress",
    "amenities",
]

IMAGE_HEADERS = [
    "project_id",
    "image_id",
    "image_url",
]

LOG_HEADERS = [
    "crawl_time",
    "url",
    "project_id",
    "status",
    "http_status",
    "error",
]


# ============================================================
# HTTP SESSION
# ============================================================

def create_session():
    retry_strategy = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)

    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
    })

    return session


# ============================================================
# TEXT / URL UTILITIES
# ============================================================

def clean_text(text):
    if text is None:
        return ""

    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_url(url):
    if not url:
        return ""

    return url.strip().rstrip("/")


def generate_project_id(url):
    """
    Ưu tiên lấy ID từ URL CafeLand.

    Ví dụ:
        ...-516.html -> 516

    Nếu URL không chứa ID:
        dùng MD5 để tạo ID ổn định.
    """

    match = re.search(r"-(\d+)\.html?$", url, re.IGNORECASE)

    if match:
        return match.group(1)

    return hashlib.md5(
        url.encode("utf-8")
    ).hexdigest()[:10]


# ============================================================
# LOAD URLS
# ============================================================

def load_urls():
    urls = []
    seen = set()

    with open(INPUT_FILE, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            url = normalize_url(row.get("url", ""))

            if not url or url in seen:
                continue

            seen.add(url)
            urls.append(url)

    return urls


# ============================================================
# LOAD SUCCESSFUL URLS
# ============================================================

def load_successful_urls():
    successful_urls = set()

    if not os.path.exists(CRAWL_LOG):
        return successful_urls

    with open(CRAWL_LOG, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row.get("status", "").strip().lower() != "success":
                continue

            url = normalize_url(row.get("url", ""))

            if url:
                successful_urls.add(url)

    return successful_urls


# ============================================================
# BUILD PROJECT INFO DICTIONARY
# ============================================================

def build_info_dict(soup):
    """
    Quét DOM một lần để tạo dictionary:

        {
            "dự án": "...",
            "vị trí": "...",
            "loại hình": "...",
            ...
        }

    Điều này giúp parse_project không phải
    gọi find_value_by_label 15 lần.
    """

    info = {}

    # --------------------------------------------------------
    # CASE 1: TABLE
    # --------------------------------------------------------

    for row in soup.find_all("tr"):
        cells = row.find_all(["td", "th"])

        if len(cells) < 2:
            continue

        label = clean_text(
            cells[0].get_text(" ", strip=True)
        ).rstrip(":").lower()

        value = clean_text(
            cells[1].get_text(" ", strip=True)
        )

        if label and value and label not in info:
            info[label] = value

    # --------------------------------------------------------
    # CASE 2: LI
    # --------------------------------------------------------

    for li in soup.find_all("li"):
        if li.find("li"):
            continue

        text = clean_text(
            li.get_text(" ", strip=True)
        )

        if ":" not in text:
            continue

        label, value = text.split(":", 1)

        label = clean_text(label).lower()
        value = clean_text(value)

        if label and value and label not in info:
            info[label] = value

    # --------------------------------------------------------
    # CASE 3: LABEL + SIBLING
    # --------------------------------------------------------

    candidates = soup.find_all(
        ["span", "strong", "b", "label", "a", "p"]
    )

    for element in candidates:
        label = clean_text(
            element.get_text(" ", strip=True)
        ).rstrip(":").lower()

        if not label or label in info:
            continue

        sibling = element.find_next_sibling([
            "span",
            "strong",
            "b",
            "label",
            "a",
            "p",
            "div",
            "td",
        ])

        if sibling:
            value = clean_text(
                sibling.get_text(" ", strip=True)
            )

            if value and value.lower() != label:
                info[label] = value

    return info


# ============================================================
# GET VALUE FROM INFO DICTIONARY
# ============================================================

def get_info(info, *labels):
    """
    Tìm field bằng nhiều label thay thế.

    Ví dụ:

        get_info(info, "ngày khởi công", "năm khởi công")
    """

    for label in labels:
        value = info.get(
            clean_text(label).rstrip(":").lower(),
            ""
        )

        if value:
            return value

    return ""


# ============================================================
# SECTION TEXT
# ============================================================

def find_section_text(soup, section_name):
    target = clean_text(section_name).lower()

    for heading in soup.find_all(["h1", "h2", "h3", "h4"]):
        heading_text = clean_text(
            heading.get_text(" ", strip=True)
        ).lower()

        if target not in heading_text:
            continue

        collected = []
        seen = set()

        for element in heading.find_all_next():
            if element.name in ["h1", "h2", "h3", "h4"]:
                break

            if element.name in ["div", "section", "article", "li"]:
                if element.find(["p", "li"]):
                    continue

            if element.name not in [
                "p",
                "span",
                "strong",
                "b",
                "li",
            ]:
                continue

            text = clean_text(
                element.get_text(" ", strip=True)
            )

            if text and text not in seen:
                seen.add(text)
                collected.append(text)

        return " ".join(collected)

    return ""


# ============================================================
# IMAGE EXTRACTION
# ============================================================

def extract_image_urls(soup, base_url):
    """
    Lấy URL ảnh và chuyển relative URL thành absolute URL.

    Hiện tại quét toàn bộ img trên trang.
    """

    image_urls = []
    seen = set()

    for img in soup.find_all("img"):

        for attr in [
            "src",
            "data-src",
            "data-original",
            "data-lazy-src",
        ]:
            url = clean_text(img.get(attr, ""))

            if not url:
                continue

            if url.startswith("//"):
                url = "https:" + url
            elif not url.startswith(("http://", "https://")):
                url = urljoin(base_url, url)

            if url not in seen:
                seen.add(url)
                image_urls.append(url)

        # ----------------------------------------------------
        # SRCSET
        # ----------------------------------------------------

        srcset = img.get("srcset", "")

        if srcset:
            for item in srcset.split(","):
                item = item.strip()

                if not item:
                    continue

                url = item.split()[0]

                if url.startswith("//"):
                    url = "https:" + url
                elif not url.startswith(("http://", "https://")):
                    url = urljoin(base_url, url)

                if url not in seen:
                    seen.add(url)
                    image_urls.append(url)

    return image_urls


# ============================================================
# PARSE PROJECT
# ============================================================

def parse_project(url, html):
    """
    BeautifulSoup chỉ parse HTML một lần.

    Sau đó:
    - build_info_dict() quét DOM một lần
    - section extraction xử lý riêng
    - image extraction dùng lại soup
    """

    soup = BeautifulSoup(html, "html.parser")

    project_id = generate_project_id(url)
    info = build_info_dict(soup)

    project = {
        "project_id": project_id,
        "project_name": get_info(info, "dự án"),
        "project_url": url,
        "location": get_info(info, "vị trí"),
        "property_type": get_info(info, "loại hình"),
        "investor": get_info(info, "chủ đầu tư"),
        "contractor": get_info(info, "nhà thầu"),
        "total_area": get_info(info, "tổng diện tích"),
        "construction_area": get_info(info, "diện tích xây dựng"),
        "floor_area": get_info(info, "diện tích sàn"),
        "construction_density": get_info(info, "mật độ xây dựng"),
        "public_facilities": get_info(
            info,
            "tiện ích công cộng",
        ),
        "start_date": get_info(
            info,
            "ngày khởi công",
            "năm khởi công",
        ),
        "completion_date": get_info(
            info,
            "năm hoàn thành",
            "ngày hoàn thành",
        ),
        "investment_capital": get_info(
            info,
            "tổng vốn đầu tư",
        ),
        "updated_date": get_info(
            info,
            "ngày cập nhật",
        ),
        "description": find_section_text(
            soup,
            "giới thiệu",
        ),
        "legal": find_section_text(
            soup,
            "pháp lý",
        ),
        "progress": find_section_text(
            soup,
            "tiến độ",
        ),
        "amenities": find_section_text(
            soup,
            "tiện ích",
        ),
    }

    image_urls = extract_image_urls(
        soup,
        url,
    )

    return project, image_urls


# ============================================================
# CSV INITIALIZATION
# ============================================================

def initialize_csv(file_path, headers):
    """
    Tạo file + header nếu file chưa tồn tại hoặc đang rỗng.
    """

    if not os.path.exists(file_path):
        with open(
            file_path,
            "w",
            encoding="utf-8",
            newline="",
        ) as f:
            csv.DictWriter(
                f,
                fieldnames=headers,
            ).writeheader()

        return

    if os.path.getsize(file_path) == 0:
        with open(
            file_path,
            "w",
            encoding="utf-8",
            newline="",
        ) as f:
            csv.DictWriter(
                f,
                fieldnames=headers,
            ).writeheader()


# ============================================================
# JSONL
# ============================================================

def append_jsonl(jsonl_file, project):
    """
    JSON Lines:

        {"project_id": "...", ...}
        {"project_id": "...", ...}

    Mỗi project là một dòng độc lập.
    Không cần load toàn bộ JSON vào RAM.
    """

    jsonl_file.write(
        json.dumps(
            project,
            ensure_ascii=False,
        )
        + "\n"
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("CAFELAND PROJECT CRAWLER")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD INPUT
    # --------------------------------------------------------

    urls = load_urls()

    print(f"📌 Tổng URL hợp lệ: {len(urls)}")

    successful_urls = load_successful_urls()

    print(
        f"✅ URL đã crawl thành công: "
        f"{len(successful_urls)}"
    )

    # --------------------------------------------------------
    # INITIALIZE FILES
    # --------------------------------------------------------

    initialize_csv(
        PROJECTS_CSV,
        PROJECT_HEADERS,
    )

    initialize_csv(
        IMAGES_CSV,
        IMAGE_HEADERS,
    )

    initialize_csv(
        CRAWL_LOG,
        LOG_HEADERS,
    )

    # --------------------------------------------------------
    # OPEN FILES ONCE
    # --------------------------------------------------------

    project_file = open(
        PROJECTS_CSV,
        "a",
        encoding="utf-8",
        newline="",
    )

    image_file = open(
        IMAGES_CSV,
        "a",
        encoding="utf-8",
        newline="",
    )

    log_file = open(
        CRAWL_LOG,
        "a",
        encoding="utf-8",
        newline="",
    )

    jsonl_file = open(
        PROJECTS_JSONL,
        "a",
        encoding="utf-8",
    )

    project_writer = csv.DictWriter(
        project_file,
        fieldnames=PROJECT_HEADERS,
    )

    image_writer = csv.DictWriter(
        image_file,
        fieldnames=IMAGE_HEADERS,
    )

    log_writer = csv.DictWriter(
        log_file,
        fieldnames=LOG_HEADERS,
    )

    session = create_session()

    # --------------------------------------------------------
    # COUNTERS
    # --------------------------------------------------------

    success_count = 0
    failed_count = 0
    skipped_count = 0

    # --------------------------------------------------------
    # CRAWL
    # --------------------------------------------------------

    try:

        for index, url in enumerate(urls, start=1):

            print()
            print(f"[{index}/{len(urls)}] {url}")

            project_id = generate_project_id(url)

            # ------------------------------------------------
            # RESUME
            # ------------------------------------------------

            if url in successful_urls:
                print("⏭️ Đã crawl thành công → SKIP")
                skipped_count += 1
                continue

            http_status = ""

            try:

                # --------------------------------------------
                # REQUEST
                # --------------------------------------------

                response = session.get(
                    url,
                    timeout=REQUEST_TIMEOUT,
                )

                http_status = response.status_code

                if response.status_code != 200:

                    print(
                        f"❌ HTTP {response.status_code}"
                    )

                    log_writer.writerow({
                        "crawl_time": datetime.now().isoformat(
                            timespec="seconds"
                        ),
                        "url": url,
                        "project_id": project_id,
                        "status": "http_error",
                        "http_status": http_status,
                        "error": f"HTTP {response.status_code}",
                    })

                    log_file.flush()

                    failed_count += 1

                    time.sleep(REQUEST_DELAY)
                    continue

                # --------------------------------------------
                # ENCODING
                # --------------------------------------------

                response.encoding = "utf-8"

                # --------------------------------------------
                # PARSE
                # --------------------------------------------

                project, image_urls = parse_project(
                    url,
                    response.text,
                )

                # --------------------------------------------
                # SAVE PROJECT
                # --------------------------------------------

                project_writer.writerow(project)

                # --------------------------------------------
                # SAVE IMAGES
                # --------------------------------------------

                for image_index, image_url in enumerate(
                    image_urls,
                    start=1,
                ):
                    image_writer.writerow({
                        "project_id": project_id,
                        "image_id": f"{project_id}_{image_index}",
                        "image_url": image_url,
                    })

                # --------------------------------------------
                # SAVE JSONL
                # --------------------------------------------

                append_jsonl(
                    jsonl_file,
                    project,
                )

                # --------------------------------------------
                # LOG SUCCESS
                # --------------------------------------------

                log_writer.writerow({
                    "crawl_time": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "url": url,
                    "project_id": project_id,
                    "status": "success",
                    "http_status": http_status,
                    "error": "",
                })

                # --------------------------------------------
                # FLUSH
                # --------------------------------------------

                project_file.flush()
                image_file.flush()
                jsonl_file.flush()
                log_file.flush()

                successful_urls.add(url)

                success_count += 1

                print(
                    f"✅ Success: "
                    f"{project.get('project_name', '')}"
                )

                print(
                    f"🖼️ Images: {len(image_urls)}"
                )

            # ------------------------------------------------
            # REQUEST ERROR
            # ------------------------------------------------

            except requests.RequestException as e:

                print(f"❌ Request error: {e}")

                log_writer.writerow({
                    "crawl_time": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "url": url,
                    "project_id": project_id,
                    "status": "request_error",
                    "http_status": http_status,
                    "error": str(e),
                })

                log_file.flush()

                failed_count += 1

            # ------------------------------------------------
            # PARSE ERROR
            # ------------------------------------------------

            except Exception as e:

                print(
                    f"❌ Unexpected error: {e}"
                )

                log_writer.writerow({
                    "crawl_time": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "url": url,
                    "project_id": project_id,
                    "status": "parse_error",
                    "http_status": http_status,
                    "error": str(e),
                })

                log_file.flush()

                failed_count += 1

            # ------------------------------------------------
            # DELAY
            # ------------------------------------------------

            time.sleep(REQUEST_DELAY)

    except KeyboardInterrupt:

        print()
        print("⚠️ Crawler interrupted by user.")

    finally:

        # ----------------------------------------------------
        # FINAL FLUSH
        # ----------------------------------------------------

        project_file.flush()
        image_file.flush()
        jsonl_file.flush()
        log_file.flush()

        # ----------------------------------------------------
        # CLOSE FILES
        # ----------------------------------------------------

        project_file.close()
        image_file.close()
        jsonl_file.close()
        log_file.close()

        session.close()

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("CRAWLER FINISHED")
        print("=" * 70)

        print(f"✅ Success : {success_count}")
        print(f"❌ Failed  : {failed_count}")
        print(f"⏭️ Skipped : {skipped_count}")
        print(f"📊 Total   : {len(urls)}")

        print()
        print(f"📁 Project CSV : {PROJECTS_CSV}")
        print(f"📁 Project JSONL: {PROJECTS_JSONL}")
        print(f"📁 Images CSV  : {IMAGES_CSV}")
        print(f"📁 Crawl Log   : {CRAWL_LOG}")

        print("=" * 70)


if __name__ == "__main__":
    main()

