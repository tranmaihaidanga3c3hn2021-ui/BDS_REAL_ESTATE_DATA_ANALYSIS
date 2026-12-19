"""Tổ chức lại dữ liệu đã thu thập; không truy cập mạng."""
from pathlib import Path
import re
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'processed'
TABLES = ROOT / '02_DATA_COLLECTION' / 'tables'
COLS = ['listing_id','title','property_type','district','region','area_m2','bedrooms','toilets','legal_status','price_billion','price_per_m2_million','url','source']

def clean_text(s):
    return s.astype('string').str.strip().str.lstrip(': ').str.strip().replace({'':pd.NA,':':pd.NA,',':pd.NA,'Đường':pd.NA})

def project_area(value):
    """Chỉ đổi diện tích khi chuỗi có đúng một số và đơn vị rõ ràng."""
    if pd.isna(value):
        return np.nan
    value = str(value).strip().lstrip(': ').replace('\xa0',' ')s
    m = re.fullmatch(r'([0-9]+(?:[.,][0-9]+)*)\s*(m2|m²|ha)',value,flags=re.I)
    if not m:
        return np.nan
    number, unit = m.groups()
    # Dữ liệu nguồn dùng dấu chấm ngăn nhóm nghìn và dấu phẩy thập phân.
    if ',' in number:
        if number.count(',') != 1 or not re.fullmatch(r'(?:\d+|\d{1,3}(?:\.\d{3})+),\d+',number):
            return np.nan
        number=number.replace('.','').replace(',','.')
    elif '.' in number:
        if not re.fullmatch(r'\d{1,3}(?:\.\d{3})+',number):
            return np.nan
        # Ha với dấu chấm dễ bị nhầm dấu thập phân; giữ thiếu.
        if unit.lower()=='ha':
            return np.nan
        number=number.replace('.','')
    val=float(number)*(10000 if unit.lower()=='ha' else 1)
    return val if val>0 else np.nan

def organize():
    OUT.mkdir(parents=True,exist_ok=True);TABLES.mkdir(parents=True,exist_ok=True)
    c=pd.read_csv(RAW/'projects.csv',dtype=str)
    n=pd.read_csv(RAW/'nhatot_listings_raw.csv',dtype={'listing_id':str,'legal_status':str})
    location=clean_text(c.location)
    cf=pd.DataFrame({'listing_id':'CF_'+c.project_id,'title':clean_text(c.project_name),
       'property_type':clean_text(c.property_type),'district':location,
       'region':pd.Series(pd.NA,index=c.index,dtype='string').mask(location.str.contains(r'HCM|Hồ Chí Minh',case=False,na=False),'TP.HCM'),
       'area_m2':c.total_area.map(project_area),'bedrooms':np.nan,'toilets':np.nan,
       'legal_status':clean_text(c.legal),'price_billion':np.nan,'price_per_m2_million':np.nan,
       'url':c.project_url,'source':'cafeland.vn'})
    # Không chuyển một con số trong văn bản dự án thành giá/căn.
    # Giữ các trường gốc để có thể kiểm tra sau; không đưa vào mô hình.
    cf_audit=c[['project_id','project_url','project_name','location','total_area','progress','amenities']].copy()
    cf_audit['area_m2_verified_by_rule']=cf.area_m2
    cf_audit['price_status']='Chưa xác minh giá và đơn vị'
    cf_audit.to_csv(TABLES/'cafeland_review.csv',index=False,encoding='utf-8-sig')
    n['price_billion']=np.where(n.price_vnd.gt(0),(n.price_vnd/1e9).round(3),np.nan)
    n['price_per_m2_million']=np.where(n.area_m2.gt(0),(n.price_billion*1000/n.area_m2).round(2),np.nan)
    df=pd.concat([cf[COLS],n[COLS]],ignore_index=True)
    for col in ['listing_id','title','property_type','district','region','legal_status','url','source']:
        df[col]=df[col].astype('string')
    formats={'CSV':(OUT/'bds_organized.csv',lambda p:df.to_csv(p,index=False,encoding='utf-8-sig'),pd.read_csv),
             'JSON':(OUT/'bds_organized.json',lambda p:df.to_json(p,orient='records',force_ascii=False,indent=2),pd.read_json),
             'Excel':(OUT/'bds_organized.xlsx',lambda p:df.to_excel(p,index=False),pd.read_excel),
             'Parquet':(OUT/'bds_organized.parquet',lambda p:df.to_parquet(p,index=False),pd.read_parquet)}
    rows=[]
    for name,(path,writer,reader) in formats.items():
        try:
            writer(path)
            elapsed=[]
            for _ in range(3):
                t=time.perf_counter();loaded=reader(path);elapsed.append((time.perf_counter()-t)*1000)
            assert loaded.shape==df.shape
            rows.append({'format':name,'size_kb':path.stat().st_size/1024,'median_read_ms':float(np.median(elapsed)),'status':'OK'})
        except ImportError as exc:
            rows.append({'format':name,'size_kb':np.nan,'median_read_ms':np.nan,'status':str(exc).splitlines()[0]})
    pd.DataFrame(rows).to_csv(TABLES/'format_benchmark.csv',index=False,encoding='utf-8-sig')
    quality=[]
    for source,g in df.groupby('source'):
        for col in COLS:
            quality.append({'source':source,'column':col,'dtype':str(df[col].dtype),'missing':int(g[col].isna().sum()),'missing_pct':float(g[col].isna().mean()*100),'rows':len(g)})
    pd.DataFrame(quality).to_csv(TABLES/'data_quality.csv',index=False,encoding='utf-8-sig')
    print('Shape:',df.shape);print(df.source.value_counts());print('Duplicate source + ID:',df.duplicated(['source','listing_id']).sum());print(pd.DataFrame(rows).to_string(index=False))
    return df

if __name__=='__main__':
    organize()
