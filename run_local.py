"""仅启动本项目的本地 API 和网页；退出时只停止本次创建的子进程。"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import requests
from check_assets import PROJECT, inspect


def port_number(value):
    port = int(value)
    if not 1024 <= port <= 65535:
        raise argparse.ArgumentTypeError("本地端口需为 1024–65535。")
    return port


def check_ports(ports):
    if len(set(ports)) != len(ports):
        raise ValueError("API 和网页不能使用同一个端口。")
    for port in ports:
        with socket.socket() as probe:
            if os.name == "nt":probe.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            try:probe.bind(("127.0.0.1",port))
            except OSError as error:raise ValueError(f"本地端口 {port} 已占用或不可用；不结束已有进程。") from error


def wait_ready(process,url,expected_json=False):
    deadline = time.monotonic() + 60
    with requests.Session() as session:
        session.trust_env = False
        while time.monotonic() < deadline:
            if process.poll() is not None:raise RuntimeError("服务启动失败，请查看本地日志。")
            try:
                response = session.get(url,timeout=1)
                ready = response.status_code == 200 and (response.json().get("api_version")=="unified_v1" if expected_json else response.text.strip()=="ok")
                if ready:return
            except (requests.RequestException,ValueError):pass
            time.sleep(.2)
    raise RuntimeError("本地服务未在 60 秒内就绪，请查看日志。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-port",type=port_number,default=18801)
    parser.add_argument("--web-port",type=port_number,default=18802)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--state-dir",type=Path,default=None)
    parser.add_argument("--smoke-test",action="store_true")
    args = parser.parse_args()
    processes = []
    logs = []
    try:
        if args.smoke_test and args.state_dir is None:
            raise ValueError("启动验收必须指定独立 --state-dir，不接触日常数据库。")
        missing = inspect(PROJECT)
        if missing:raise ValueError("缺少模型/数据，请先运行 check_assets.py："+", ".join(missing))
        for name in ("st_awfd_compare4_20261011_103620_467091","fault_compare4_20261011_105726_582718"):
            info = json.loads((PROJECT/"results"/name/"experiment_info.json").read_text(encoding="utf-8"))
            if info["versions"]["sklearn"] != version("scikit-learn"):
                raise ValueError("当前 scikit-learn 与模型实验版本不一致；不自动升级依赖。")
        check_ports([args.api_port,args.web_port])
        if args.check:
            print("本地文件、模型实验库版本及端口检查通过；未启动服务、未创建数据库。")
            return 0
        state = args.state_dir.resolve() if args.state_dir is not None else PROJECT/"runtime"
        log_folder = state/"logs"
        log_folder.mkdir(parents=True,exist_ok=True)
        env = dict(os.environ)
        env.update(CHIPTEST_API_PORT=str(args.api_port),CHIPTEST_STATE_DIR=str(state),
                   CHIPTEST_LOCAL_MODE="1",PYTHONIOENCODING="utf-8",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        commands = [
            ([sys.executable,"-B","-m","uvicorn","learn_api:app","--host","127.0.0.1","--port",str(args.api_port)],"api.log",f"http://127.0.0.1:{args.api_port}/health",True),
            ([sys.executable,"-B","-m","streamlit","run","learn_app.py","--server.address","127.0.0.1","--server.port",str(args.web_port),"--server.headless","true","--browser.gatherUsageStats","false"],"web.log",f"http://127.0.0.1:{args.web_port}/_stcore/health",False)]
        for command,name,url,api in commands:
            log = (log_folder/name).open("ab")
            logs.append(log)
            process = subprocess.Popen(command,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            processes.append(process)
            wait_ready(process,url,api)
        print(f"本地项目已就绪：http://127.0.0.1:{args.web_port}/",flush=True)
        print("这是下载模型的本地联调版，不是示例预测。真实与模拟数据保持区分。",flush=True)
        print("使用本机 runtime 目录的独立数据库；不连接服务器。保持窗口，Ctrl+C 停止本次启动的两项服务。",flush=True)
        if args.smoke_test:
            print("独立启动与健康检查通过，停止本次创建的两项服务。", flush=True)
            return 0
        # shortcut: 用 Ctrl+C 正常退出才保证清理子进程；不要强制结束启动窗口。
        while all(process.poll() is None for process in processes):time.sleep(.5)
        raise RuntimeError("本地子进程停止，请查看 runtime/logs。")
    except KeyboardInterrupt:
        print("停止本次启动的本地服务。")
        return 0
    except (OSError,ValueError,RuntimeError) as error:
        print("启动未完成：",error)
        return 1
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                if os.name == "nt":
                    # venv重定向器还会创建子进程；只清理本次Popen拥有的树，绝不批量结束Python。
                    subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"], check=False)
                else:
                    process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        for log in logs:log.close()


if __name__=="__main__":raise SystemExit(main())
