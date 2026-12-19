# BÀI TẬP 3 - EDA trên bds_organized (CafeLand + Nhà Tốt, tách theo cột source)
# Cài trước: pip install pandas numpy matplotlib seaborn plotly pyarrow
from pathlib import Path
import argparse
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import plotly.express as px
except ImportError:
    px = None

# %% 1. THỐNG KÊ MÔ TẢ
THU_MUC = Path(__file__).resolve().parent
ROOT = THU_MUC.parent
parser = argparse.ArgumentParser(description="Bài 3: làm sạch và phân tích dữ liệu")
parser.add_argument("--input", type=Path, default=ROOT / "data/processed/bds_organized.csv")
args = parser.parse_args()
duong_dan = args.input
THU_MUC_DATA = THU_MUC / "data"
THU_MUC_BIEU_DO = THU_MUC / "bieu_do"
THU_MUC_BANG = THU_MUC / "tables"
THU_MUC_CHUNG = ROOT / "data/cleaned"
for thu_muc in [THU_MUC_DATA, THU_MUC_BIEU_DO, THU_MUC_BANG, THU_MUC_CHUNG]:
    thu_muc.mkdir(parents=True, exist_ok=True)

du_lieu = pd.read_csv(duong_dan, low_memory=False, dtype={"listing_id": str})
print(du_lieu["source"].value_counts())
la_nha_tot = du_lieu["source"] == "nhatot.com"          # phân tích giá - diện tích ở cấp từng căn
cafeland = du_lieu[du_lieu["source"] == "cafeland.vn"].copy()                  # cấp dự án, phân tích riêng
nha_tot = du_lieu[la_nha_tot].copy()
nha_tot["price_billion"] = pd.to_numeric(nha_tot["price_billion"], errors="coerce")
nha_tot["area_m2"] = pd.to_numeric(nha_tot["area_m2"], errors="coerce")
nha_tot = nha_tot[nha_tot["price_billion"].gt(0) & nha_tot["area_m2"].gt(0)].copy()
nha_tot = nha_tot.drop_duplicates(subset=["source", "listing_id"]).copy()

# Đầu vào Bài 4 giữ giá gốc và ô thiếu; điền thiếu trong Pipeline, không
# bỏ tin chỉ vì giá nằm ngoài ngưỡng EDA tính trên toàn bộ tập dữ liệu.
# Giữ bản mốc nếu mã tin, 6 biến và mục tiêu giống nhau để không làm lệch mô hình đã lưu.
cot_mo_hinh = ["listing_id", "area_m2", "bedrooms", "toilets", "district",
               "property_type", "legal_status", "price_billion"]
du_lieu_mo_hinh = nha_tot.copy().reset_index(drop=True)
def chuan_hoa_de_so_sanh(df):
    x = df[cot_mo_hinh].copy().reset_index(drop=True)
    for cot in ["area_m2", "bedrooms", "toilets", "price_billion"]:
        x[cot] = pd.to_numeric(x[cot], errors="coerce").astype(float)
    for cot in ["listing_id", "district", "property_type", "legal_status"]:
        x[cot] = x[cot].astype("string").str.strip()
    x["legal_status"] = x["legal_status"].str.replace(r"\.0$", "", regex=True)
    return x

file_model = THU_MUC_CHUNG / "bds_model_input.csv"
giu_ban_moc = False
if file_model.exists():
    cu = pd.read_csv(file_model, dtype={"listing_id": str}, low_memory=False)
    giu_ban_moc = chuan_hoa_de_so_sanh(cu).equals(chuan_hoa_de_so_sanh(du_lieu_mo_hinh))
if not giu_ban_moc:
    du_lieu_mo_hinh.to_csv(file_model, index=False, encoding="utf-8-sig")
    print("Đầu vào mô hình thay đổi; cần huấn luyện lại Bài 4.")
else:
    print("Đầu vào Bài 4 không đổi; giữ mô hình và kết quả bản mốc.")
shutil.copyfile(file_model, THU_MUC_DATA / "bds_model_input.csv")
print("Mẫu mô hình:", len(du_lieu_mo_hinh))

cac_cot_so = ["area_m2", "bedrooms", "toilets", "legal_status", "price_billion", "price_per_m2_million"]
for ten_cot in cac_cot_so:
    cot_dang_so = pd.to_numeric(nha_tot[ten_cot], errors="coerce")   # chữ lạ -> NaN
    nha_tot[ten_cot] = cot_dang_so

nha_tot.info()
print(nha_tot.describe().round(2))
ty_le_thieu_truoc = nha_tot.isna().mean() * 100
print(ty_le_thieu_truoc.round(1))
print(nha_tot["property_type"].value_counts())
print(nha_tot["district"].value_counts())

# %% 2a. BỎ TIN TRÙNG
so_dong_ban_dau = len(nha_tot)
cot_xet_trung = ["title", "area_m2", "price_billion", "district"]
nha_tot = nha_tot.drop_duplicates(subset=cot_xet_trung).copy()
so_dong_trung = so_dong_ban_dau - len(nha_tot)

# %% 2b. XỬ LÝ THIẾU
# Số phòng: chỉ điền cho nhà ở và căn hộ (đất, mặt bằng không áp dụng nên để trống)
co_phong = nha_tot["property_type"].isin(["Nhà ở", "Căn hộ/Chung cư"])
for ten_cot in ["bedrooms", "toilets"]:
    bi_thieu = nha_tot[ten_cot].isna()
    nha_tot[ten_cot + "_da_dien"] = bi_thieu & co_phong             # đánh dấu ô được điền

    nhom_quan_loai = nha_tot.groupby(["district", "property_type"])[ten_cot]
    trung_vi_nhom = nhom_quan_loai.transform("median")              # trung vị theo quận + loại
    nhom_loai = nha_tot.groupby("property_type")[ten_cot]
    trung_vi_loai = nhom_loai.transform("median")                   # dự phòng khi cả nhóm trống
    gia_tri_dien = trung_vi_nhom.fillna(trung_vi_loai).round()

    can_dien = bi_thieu & co_phong
    nha_tot.loc[can_dien, ten_cot] = gia_tri_dien[can_dien]
    nha_tot[ten_cot + "_da_dien"] = can_dien & nha_tot[ten_cot].notna()

# Pháp lý: mã phân loại, chưa rõ nghĩa -> 0 = "không ghi" (không đoán bằng mode)
nha_tot["legal_status"] = nha_tot["legal_status"].fillna(0).astype(int)

# %% 2c. NGOẠI LAI: IQR trên log, tính riêng từng loại hình, ngưỡng 3*IQR
la_ngoai_lai = pd.Series(False, index=nha_tot.index)
for ten_cot in ["area_m2", "price_billion", "price_per_m2_million"]:
    gia_tri_log = np.log(nha_tot[ten_cot].where(nha_tot[ten_cot] > 0))                          # log làm phân bố bớt lệch
    nhom = gia_tri_log.groupby(nha_tot["property_type"])
    q1 = nhom.transform("quantile", 0.25)
    q3 = nhom.transform("quantile", 0.75)
    iqr = q3 - q1
    can_duoi = q1 - 3 * iqr
    can_tren = q3 + 3 * iqr
    ngoai_lai_cot = (gia_tri_log < can_duoi) | (gia_tri_log > can_tren)
    print(ten_cot, "số ngoại lai:", ngoai_lai_cot.sum())
    la_ngoai_lai = la_ngoai_lai | ngoai_lai_cot

so_dong_ngoai_lai = la_ngoai_lai.sum()
du_lieu_sach = nha_tot[~la_ngoai_lai].copy()
print("Ban đầu:", so_dong_ban_dau, "| trùng:", so_dong_trung,
      "| ngoại lai:", so_dong_ngoai_lai, "| còn:", len(du_lieu_sach))

# %% FEATURE ENGINEERING (chuẩn bị cho Bài tập 4)
# Cách chia khu vực là quy ước của nhóm, có thể chỉnh
trung_tam = ["Quận 1", "Quận 3", "Quận 4", "Quận 5", "Quận 10", "Quận Phú Nhuận"]
can_trung_tam = ["Quận 6", "Quận 7", "Quận 8", "Quận 11", "Quận Bình Thạnh",
                 "Quận Gò Vấp", "Quận Tân Bình", "Quận Tân Phú"]
du_lieu_sach["nhom_khu_vuc"] = "Vùng ven"
du_lieu_sach.loc[du_lieu_sach["district"].isin(can_trung_tam), "nhom_khu_vuc"] = "Cận trung tâm"
du_lieu_sach.loc[du_lieu_sach["district"].isin(trung_tam), "nhom_khu_vuc"] = "Trung tâm"
du_lieu_sach["phong_ngu_tren_100m2"] = du_lieu_sach["bedrooms"] / du_lieu_sach["area_m2"] * 100
du_lieu_sach["log_dien_tich"] = np.log(du_lieu_sach["area_m2"])
du_lieu_sach["log_gia"] = np.log(du_lieu_sach["price_billion"])      # biến mục tiêu
ma_quan = du_lieu_sach["district"].astype("category").cat.codes      # Label Encoding
du_lieu_sach["ma_quan"] = ma_quan
cot_one_hot = pd.get_dummies(du_lieu_sach[["property_type", "nhom_khu_vuc"]], dtype=int)
du_lieu_sach = pd.concat([du_lieu_sach, cot_one_hot], axis=1)
# Lưu ý: KHÔNG dùng price_per_m2_million làm đầu vào mô hình vì nó được tính từ giá

# LƯU BẢN SẠCH: giữ cả 2 nguồn; giá tổng CafeLand chưa xác minh nên để trống.
cafeland["price_billion"] = np.nan
cafeland["legal_note"] = cafeland["legal_status"]                  # CafeLand ghi pháp lý bằng đoạn văn
for ten_cot in ["area_m2", "bedrooms", "toilets", "legal_status", "price_per_m2_million"]:
    cafeland[ten_cot] = pd.to_numeric(cafeland[ten_cot], errors="coerce")   # đoạn văn -> NaN
ban_sach = pd.concat([du_lieu_sach, cafeland], ignore_index=True)
ban_sach.to_csv(THU_MUC_DATA / "bds_cleaned.csv", index=False, encoding="utf-8-sig")
shutil.copyfile(THU_MUC_DATA / "bds_cleaned.csv", THU_MUC_CHUNG / "bds_cleaned.csv")
du_lieu_sach.to_csv(THU_MUC_DATA / "nhatot_eda_cleaned.csv", index=False, encoding="utf-8-sig")
cafeland.to_csv(THU_MUC_DATA / "cafeland_projects_cleaned.csv", index=False, encoding="utf-8-sig")
try:
    ban_sach.to_parquet(THU_MUC_DATA / "bds_cleaned.parquet", index=False)
except ImportError:
    print("Thiếu pyarrow, đã lưu CSV. Cài pyarrow để xuất thêm Parquet.")

# Bảng số liệu để đối chiếu giữa Bài 3 và Bài 4
pd.DataFrame([{
    "input_total": len(du_lieu), "nhatot_valid": so_dong_ban_dau,
    "cafeland": len(cafeland), "duplicate_content_removed": so_dong_trung,
    "log_iqr_removed": int(so_dong_ngoai_lai), "nhatot_eda": len(du_lieu_sach),
    "total_cleaned": len(ban_sach), "model_rows": len(du_lieu_mo_hinh)
}]).to_csv(THU_MUC_BANG / "cleaning_summary.csv", index=False)
pd.DataFrame({"missing_before_pct": ty_le_thieu_truoc,
              "missing_after_pct": du_lieu_sach.isna().mean() * 100}).to_csv(
    THU_MUC_BANG / "missingness.csv", encoding="utf-8-sig")
du_lieu_sach.groupby("nhom_khu_vuc").agg(
    so_tin=("listing_id", "count"), gia_trung_vi=("price_billion", "median"),
    gia_m2=("price_per_m2_million", "median")
).to_csv(THU_MUC_BANG / "area_group_statistics.csv", encoding="utf-8-sig")
for cot, ten_bang in [("district", "by_district"), ("property_type", "by_type")]:
    du_lieu_sach.groupby(cot).agg(
        so_tin=("listing_id", "count"), gia_trung_vi=("price_billion", "median"),
        gia_m2=("price_per_m2_million", "median")
    ).to_csv(THU_MUC_BANG / (ten_bang + ".csv"), encoding="utf-8-sig")

# %% 3. TRỰC QUAN HÓA
sns.set_theme(style="whitegrid")

def luu_bieu_do(tieu_de, nhan_x, nhan_y, ten_file):
    plt.title(tieu_de)
    plt.xlabel(nhan_x)
    plt.ylabel(nhan_y)
    plt.tight_layout()
    plt.savefig(THU_MUC_BIEU_DO / ten_file, dpi=130)
    plt.close()

# Biểu đồ 1, 2: phân bố giá và diện tích (trục log vì lệch phải)
plt.figure(figsize=(9, 5))
sns.histplot(du_lieu_sach["price_billion"], log_scale=True, kde=True, color="steelblue")
luu_bieu_do("Phân bố giá", "Giá (tỷ đồng, thang log)", "Số tin", "01_phan_bo_gia.png")

plt.figure(figsize=(9, 5))
sns.histplot(du_lieu_sach["area_m2"], log_scale=True, kde=True, color="steelblue")
luu_bieu_do("Phân bố diện tích", "Diện tích (m², thang log)", "Số tin", "02_phan_bo_dien_tich.png")

# Biểu đồ 3: giá/m2 theo quận
trung_vi_quan = du_lieu_sach.groupby("district")["price_per_m2_million"].median()
thu_tu_quan = trung_vi_quan.sort_values(ascending=False).index
plt.figure(figsize=(10, 9))
sns.boxplot(data=du_lieu_sach, x="price_per_m2_million", y="district", order=thu_tu_quan)
plt.xscale("log")
luu_bieu_do("Giá mỗi m² theo quận/huyện", "Triệu đồng/m² (thang log)", "", "03_gia_m2_theo_quan.png")

# Biểu đồ 4: giá theo loại hình
plt.figure(figsize=(10, 5))
sns.boxplot(data=du_lieu_sach, x="price_billion", y="property_type")
plt.xscale("log")
luu_bieu_do("Giá theo loại hình", "Giá (tỷ đồng, thang log)", "", "04_gia_theo_loai.png")

# Biểu đồ 5: giá - diện tích
plt.figure(figsize=(9, 6))
sns.scatterplot(data=du_lieu_sach, x="area_m2", y="price_billion", hue="property_type", alpha=0.4, s=15)
plt.xscale("log")
plt.yscale("log")
luu_bieu_do("Giá và diện tích", "Diện tích (m², log)", "Giá (tỷ đồng, log)", "05_gia_dien_tich.png")

# Biểu đồ 6: tương quan hạng Spearman (ít bị giá trị lớn chi phối)
cot_tuong_quan = ["price_billion", "area_m2", "price_per_m2_million", "bedrooms", "toilets"]
ma_tran = du_lieu_sach[cot_tuong_quan].corr(method="spearman")
print(ma_tran.round(2))
ma_tran.to_csv(THU_MUC_BANG / "spearman_correlation.csv", encoding="utf-8-sig")
plt.figure(figsize=(8, 6))
sns.heatmap(ma_tran, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
luu_bieu_do("Ma trận tương quan Spearman", "", "", "06_tuong_quan.png")

# Biểu đồ 7: số tin theo quận
so_tin_quan = du_lieu_sach["district"].value_counts()
plt.figure(figsize=(10, 8))
sns.barplot(x=so_tin_quan.values, y=so_tin_quan.index, color="steelblue")
luu_bieu_do("Số tin theo quận/huyện", "Số tin", "", "07_so_tin_theo_quan.png")

# Biểu đồ 8: số tin theo loại hình
so_tin_loai = du_lieu_sach["property_type"].value_counts()
plt.figure(figsize=(9, 4))
sns.barplot(x=so_tin_loai.values, y=so_tin_loai.index, color="steelblue")
luu_bieu_do("Số tin theo loại hình", "Số tin", "", "08_so_tin_theo_loai.png")

# Biểu đồ 9: so sánh quy mô diện tích hai nguồn
du_hai_nguon = du_lieu[pd.to_numeric(du_lieu["area_m2"], errors="coerce") > 0].copy()
du_hai_nguon["area_m2"] = pd.to_numeric(du_hai_nguon["area_m2"])
plt.figure(figsize=(9, 4))
sns.boxplot(data=du_hai_nguon, x="area_m2", y="source")
plt.xscale("log")
luu_bieu_do("Diện tích theo nguồn: dự án và từng căn", "Diện tích (m², thang log)", "Nguồn", "09_dien_tich_hai_nguon.png")

# Biểu đồ 10 (Plotly): treemap khu vực - quận
tong_hop = du_lieu_sach.groupby(["nhom_khu_vuc", "district"]).agg(
    so_tin=("listing_id", "count"), gia_m2=("price_per_m2_million", "median")).reset_index()
if px is not None:
    hinh_cay = px.treemap(tong_hop, path=["nhom_khu_vuc", "district"], values="so_tin", color="gia_m2",
                          color_continuous_scale="RdYlGn_r", labels={"gia_m2": "Trung vị triệu đ/m²"},
                          title="Số tin (diện tích ô) và giá/m² (màu) theo quận")
    hinh_cay.write_html(THU_MUC_BIEU_DO / "10_treemap_quan.html")

    # Biểu đồ 11 (Plotly): phân bố giá theo quận
    hinh_hop = px.box(du_lieu_sach, x="district", y="price_billion", color="nhom_khu_vuc", log_y=True,
                      labels={"district": "Quận/huyện", "price_billion": "Giá (tỷ đồng)", "nhom_khu_vuc": "Khu vực"},
                      title="Phân bố giá theo quận/huyện")
    hinh_hop.write_html(THU_MUC_BIEU_DO / "11_gia_theo_quan.html")

else:
    print("Thiếu plotly, chưa tái tạo hai biểu đồ HTML. Cài plotly rồi chạy lại.")

# Số liệu để viết insight
print(du_hai_nguon.groupby("source")["area_m2"].agg(["count", "median"]))
print(du_lieu_sach.groupby("nhom_khu_vuc")[["price_billion", "price_per_m2_million"]].median().round(1))
print(du_lieu_sach[["price_billion", "area_m2"]].median())
print(trung_vi_quan.sort_values(ascending=False).round(1))
print(du_lieu_sach.groupby("property_type")[["price_billion", "price_per_m2_million"]].median().round(1))
print(so_tin_quan.head(5), so_tin_loai)

print("Hoàn thành Bài 3:", THU_MUC)
