"""下载官方工艺资料与真实刻蚀测量，核对发布者MD5；不执行下载内容。"""
import hashlib
import json
from pathlib import Path

import requests

ROOT=Path(__file__).resolve().parent/"data/process_sources"
BOSCH=ROOT/"bosch_17122442"


def fetch(session,url,path,expected=None):
    if path.exists():
        raw=path.read_bytes()
    else:
        failure=None
        for attempt in range(3):
            try:
                public=url.replace("/api/records/17122442/files/","/records/17122442/files/").removesuffix("/content")+"?download=1" if "/api/records/17122442/files/" in url else url
                response=session.get(public if attempt else url,timeout=(15,60))
                response.raise_for_status()
                raw=response.content
                break
            except requests.RequestException as error:
                failure=error
                print("retry",path.name,attempt+1,flush=True)
        else:
            raise failure
        if len(raw)>32*1024*1024:
            raise ValueError("此下载器仅接收32MiB以内的过程数据和说明。")
    if expected and hashlib.md5(raw).hexdigest()!=expected:
        raise ValueError("发布者校验值不匹配："+path.name)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        path.write_bytes(raw)
    return {"file":path.name,"url":url,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"publisher_md5_verified":bool(expected)}


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with requests.Session() as session:
        session.trust_env=False
        metadata=session.get("https://zenodo.org/api/records/17122442",timeout=60)
        metadata.raise_for_status()
        record=metadata.json()
        BOSCH.mkdir(exist_ok=True)
        (BOSCH/"record.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
        names={"Readme.pdf","Dictionary_process.nc","Process_data.nc","Wafer_layout.pdf","Si_Oxide_etch_89_points.csv","Si_Oxide_etch_9_points.csv","Lot_status.xlsx"}
        downloaded=[]
        for item in sorted(record["files"],key=lambda item:item["size"]):
            if item["key"] in names:
                downloaded.append(fetch(session,item["links"]["self"],BOSCH/item["key"],item["checksum"].split(":",1)[1]))
                print("verified",item["key"],flush=True)
        assert len(downloaded)==len(names)
        evidence=[]
        for name,url in [
            ("lithosim_author_page.html","https://dw-hongquan.github.io/LithoSim/"),
            ("ald_erc_article.html","https://pmc.ncbi.nlm.nih.gov/articles/PMC5241579/"),
            ("ald_schema_record.json","https://zenodo.org/api/records/16413856")]:
            try:
                evidence.append(fetch(session,url,ROOT/name))
            except requests.RequestException as error:
                evidence.append({"file":name,"url":url,"error":str(error)})
        report={"source":"https://zenodo.org/records/17122442","doi":"10.5281/zenodo.17122442",
            "license":record["metadata"]["license"],"identity":"真实BOSCH刻蚀过程与测量，独立任务；不是生成的三工序配对数据",
            "downloaded":downloaded,"not_downloaded":"每日OES大文件和OES字典未用于当前过程/终测任务，不声称已收录全部光谱。",
            "other_source_evidence":evidence}
        (ROOT/"download_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps(report,ensure_ascii=True),flush=True)


if __name__=="__main__":
    main()
