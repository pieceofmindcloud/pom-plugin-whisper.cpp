#!/usr/bin/env python3
"""Drives this plugin through the real pom-plugin-host the way a POM node
will: ready, host.services, audio.serve, audio.status until ready,
audio.upstream, POST /pom/transcribe, audio.release, shutdown. It checks the
NDJSON lines, the refusals, and that no secret appears in a status or a
service.

    verify-audio-plugin.py --host <pom-plugin-host> --lib <libpom_plugin_whisper_cpp.so>
        --model <ggml-*.bin> --audio <file> [--runtime <dir with bin/server>]
        [--language auto] [--expect "words"] [--gpu N] [--timeout 600]

Without --runtime the plugin finds its runtime itself (build/runtime of its
source).
"""
import argparse
import http.client
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.parse

CODE = "whisper"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--lib", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--runtime")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--expect", help="text the transcription must contain (case-insensitive)")
    parser.add_argument("--gpu", type=int, help="the node GPU index to pin; default: none (CPU or the default device)")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    data = tempfile.mkdtemp(prefix="pom-whisper-verify-")
    env = {"POM_PLUGIN_DB": os.path.join(data, "pom.db"), "PATH": os.environ.get("PATH", ""),
           "HOME": os.environ.get("HOME", data)}
    if args.runtime:
        env["POM_WHISPER_RUNTIME_DIR"] = os.path.abspath(args.runtime)
    host = subprocess.Popen([args.host, os.path.abspath(args.lib), CODE],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    ids = iter(range(1, 1 << 30))

    def call(method, payload=None):
        body = json.dumps({"id": next(ids), "method": method, "payload": payload}).encode()
        host.stdin.write(struct.pack(">I", len(body)) + body)
        host.stdin.flush()
        size = struct.unpack(">I", host.stdout.read(4))[0]
        return json.loads(host.stdout.read(size))

    def query(operation, **fields):
        answer = call("query", {"operation": operation, **fields})
        if not answer.get("ok"):
            raise SystemExit(f"{operation}: {answer.get('error')}")
        return answer["result"]

    def check(condition, message):
        print(("ok   " if condition else "FAIL ") + message, flush=True)
        if not condition:
            raise SystemExit(1)

    def transcribe(port, token, audio, **params):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=args.timeout)
        path = "/pom/transcribe?" + urllib.parse.urlencode(params)
        connection.request("POST", path, body=audio, headers={"Authorization": f"Bearer {token}"})
        response = connection.getresponse()
        lines = [json.loads(line) for line in response.read().decode().splitlines() if line.strip()]
        return response.status, lines

    try:
        call("ready")
        services = query("host.services")["services"]
        check(len(services) == 1 and services[0]["kind"] == "audio", f"host.services: kind audio, status {services[0]['status']}")
        refused = query("audio.serve", params={"deploy_id": "verify", "model_path": "/nowhere/ggml.bin"})
        check(refused.get("status") == "refused", f"a missing model is refused: {refused.get('error')}")
        gpus = [] if args.gpu is None else [args.gpu]
        devices = [] if args.gpu is None else [{"index": args.gpu, "vendor": "nvidia", "ordinal": args.gpu}]
        accepted = query("audio.serve", params={"deploy_id": "verify", "name": "whisper-verify",
                                                "model_path": os.path.abspath(args.model),
                                                "gpus": gpus, "gpu_devices": devices, "settings": {}})
        check(accepted == {"status": "accepted"}, "audio.serve accepted")
        deadline = time.time() + args.timeout
        deployment = {}
        while time.time() < deadline:
            status = query("audio.status")
            deployment = next((d for d in status["deployments"] if d["deploy_id"] == "verify"), {})
            if deployment.get("state") in ("ready", "error"):
                break
            time.sleep(1)
        check(deployment.get("state") == "ready", f"audio.status: {deployment.get('state')} {deployment.get('detail') or ''}")
        upstream = query("audio.upstream", params={"deploy_id": "verify"})
        check(upstream["status"] == "ready" and upstream.get("port"), "audio.upstream is ready")
        port, token = upstream["port"], upstream["token"]
        for text in (json.dumps(query("audio.status")), json.dumps(query("host.services")),
                     json.dumps(query("rpc.status", profile="admin"))):
            check(token not in text, "no bridge token in a status or service")

        with open(args.audio, "rb") as file:
            audio = file.read()
        started = time.time()
        status, lines = transcribe(port, token, audio, deploy_id="verify", language=args.language)
        elapsed = time.time() - started
        check(status == 200 and lines and "done" in lines[-1], f"transcribed in {elapsed:.1f}s: {lines[-1] if lines else None}")
        segments = [line["seg"] for line in lines if "seg" in line]
        check(len(segments) >= 1 and all("start" in s and "end" in s for s in segments), f"{len(segments)} timed segment(s)")
        done = lines[-1]["done"]
        print(f"     text: {done['text']!r}  language={done['language']} duration={done['duration']}s")
        if args.expect:
            check(args.expect.lower() in done["text"].lower(), f"the text contains {args.expect!r}")
        _, words = transcribe(port, token, audio, deploy_id="verify", language=args.language, timestamps="word")
        check(any("words" in line.get("seg", {}) for line in words), "word timestamps on request")
        _, bad = transcribe(port, token, b"\x1a\x45\xdf\xa3" + b"\0" * 64, deploy_id="verify")
        check("error" in bad[0] and "WebM" in bad[0]["error"], f"WebM refused: {bad[0].get('error')}")
        _, unknown = transcribe(port, token, audio, deploy_id="other")
        check("error" in unknown[0], "an unknown deployment is refused")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        connection.request("POST", "/pom/transcribe?deploy_id=verify", body=audio, headers={"Authorization": "Bearer wrong"})
        check(connection.getresponse().status == 401, "a wrong token is refused")
        log = query("rpc.logs", profile="worker", params={"service": CODE, "lines": 50})["lines"]
        check(not any(done["text"][:20] in line for line in log if done["text"]), "the log holds no transcribed text")

        query("audio.release", params={"deploy_id": "verify"})
        deadline = time.time() + 60
        while time.time() < deadline and query("audio.status")["deployments"]:
            time.sleep(0.5)
        check(not query("audio.status")["deployments"], "audio.release frees the deployment")
        check(not os.path.exists(os.path.join(data, CODE, "served.json")), "nothing left in served.json")
    finally:
        try:
            call("shutdown")
        except Exception:
            pass
        host.stdin.close()
        try:
            host.wait(timeout=30)
        except subprocess.TimeoutExpired:
            host.kill()
        shutil.rmtree(data, ignore_errors=True)
    print("all checks passed")


if __name__ == "__main__":
    main()
