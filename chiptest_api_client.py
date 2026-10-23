"""网页请求本机 FastAPI；不继承服务器环境中的代理设置。"""
import os
import requests

API_PORT = int(os.environ.get("CHIPTEST_API_PORT", "8501"))
if not 1 <= API_PORT <= 65535:
    raise ValueError("CHIPTEST_API_PORT 必须为 1–65535。")
BASE_URL = f"http://127.0.0.1:{API_PORT}"


class ApiError(RuntimeError):
    def __init__(self,message,status_code=None):
        super().__init__(message)
        self.status_code=status_code


def request(method, path, **kwargs):
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.request(method, BASE_URL + path, timeout=120, **kwargs)
        if not response.ok:
            try:
                detail = response.json().get("detail", "接口请求失败。")
            except ValueError:
                detail = "接口返回了无法读取的错误。"
            if not isinstance(detail, str):
                detail = "请求参数不符合接口要求。"
            raise ApiError(detail,response.status_code)
        return response
    except requests.exceptions.RequestException as error:
        raise ApiError("检测服务暂时不可用，请稍后重试。") from error


def get_json(path, **kwargs):
    try:
        return request("GET", path, **kwargs).json()
    except ValueError as error:
        raise ApiError("检测服务返回的数据格式异常，请稍后重试。") from error


def detect(family, name, raw, save=False, model_hash=None):
    data = {"model_name": name, "save": str(save).lower()}
    if model_hash:
        data["expected_model_hash"] = model_hash
    return request("POST", f"/v1/{family}/detect", data=data,
                   files={"file": ("input.csv", raw, "text/csv")}).json()
