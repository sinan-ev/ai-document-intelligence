"""Exercise Streamlit's production script runner over a real browser session."""

import os
import re
import socket
import subprocess
import sys
from time import monotonic, sleep

import httpx
from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from websockets.sync.client import connect

from app.core.config import PROJECT_ROOT


def test_streamlit_cli_runs_frontend_in_browser_session(tmp_path):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    env = os.environ | {"DATA_DIR": str(tmp_path), "INTAKE_API_KEY": "synthetic-streamlit-entrypoint",
                       "DOCINTEL_FRONTEND_MODE": "local"}
    process = subprocess.Popen(
        [sys.executable, "-B", "-m", "streamlit", "run", "frontend/streamlit_app.py",
         "--server.address", "127.0.0.1", "--server.port", str(port), "--server.headless", "true",
         "--server.fileWatcherType", "none", "--browser.gatherUsageStats", "false"],
        cwd=PROJECT_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        with httpx.Client(base_url=origin, timeout=2, trust_env=False) as browser:
            deadline = monotonic() + 25
            while True:
                assert process.poll() is None, "The Streamlit launcher exited before listening"
                try:
                    browser.get("/_stcore/health").raise_for_status()
                    break
                except httpx.TransportError:
                    if monotonic() >= deadline:
                        raise
                    sleep(0.15)
            xsrf = browser.cookies["_streamlit_xsrf"]
            browser.get("/").raise_for_status()
        with connect(f"ws://127.0.0.1:{port}/_stcore/stream", origin=origin,
                     subprotocols=["streamlit", xsrf], additional_headers={"Cookie": f"_streamlit_xsrf={xsrf}"},
                     proxy=None, open_timeout=5) as session:
            session.send(BackMsg(rerun_script={}).SerializeToString())
            deadline = monotonic() + 20
            approval_code = approval_button = None
            while monotonic() < deadline:
                message = ForwardMsg.FromString(session.recv(timeout=max(0, deadline - monotonic())))
                if message.WhichOneof("type") != "delta" or not message.delta.HasField("new_element"):
                    continue
                element = message.delta.new_element
                assert not element.HasField("exception"), element.exception.message
                if element.HasField("code"):
                    match = re.search(r"browser_access approve ([0-9a-f]{32})", element.code.code_text)
                    if match:
                        approval_code = match[1]
                if element.HasField("button") and element.button.label == "Confirm local approval":
                    approval_button = element.button.id
                if approval_code and approval_button:
                    break
            assert approval_code and approval_button
            approve = ("import sys,time; from pathlib import Path; from app.core.config import load_settings; "
                       "from app.core.browser_access import approve; s=load_settings(); "
                       "assert s.data_dir == Path(sys.argv[1]).resolve(); "
                       "approve(s.data_dir,s.intake_api_key.get_secret_value(),sys.argv[2],now=time.time())")
            subprocess.run([sys.executable, "-B", "-c", approve, str(tmp_path), approval_code], env=env,
                           cwd=PROJECT_ROOT, check=True, capture_output=True, timeout=15)
            session.send(BackMsg(rerun_script={"widget_states": {"widgets": [
                {"id": approval_button, "trigger_value": True},
            ]}}).SerializeToString())
            deadline = monotonic() + 20
            while monotonic() < deadline:
                message = ForwardMsg.FromString(session.recv(timeout=max(0, deadline - monotonic())))
                if message.WhichOneof("type") != "delta" or not message.delta.HasField("new_element"):
                    continue
                element = message.delta.new_element
                assert not element.HasField("exception"), element.exception.message
                if element.HasField("radio") and element.radio.label == "Workspace":
                    assert tuple(element.radio.options) == (
                        "Home", "Process Email", "AI Analysis", "Ask AI", "Document History", "Evaluation",
                    )
                    return
            raise AssertionError("The live browser session did not render the authenticated navigation")
    finally:
        if os.name == "nt" and process.poll() is None:
            # The Windows venv launcher can have a separate Python server child.
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
