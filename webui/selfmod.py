"""自己更新: エージェントが自分のソース (このリポジトリ) を直し、検査し、再起動して入れ替える。

流れ: 編集 → check (構文・import・テスト) → apply (承認 → コミット → 再起動)。
再起動は systemd の別ユニットで動く見張り (watch) が行い、新しい版が起動して "ok" を書かなければ
直前の動作確認済みコミットへ戻して再起動し直す。起動に成功した版は git タグ webui-good になる。
再起動後は、更新を頼んだ会話に結果が届いて作業が続く。

git の操作は専用の名義で行う (利用者の個人情報は使わない)。
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
STATE = os.path.expanduser("~/.museagent/selfmod")
PENDING = os.path.join(STATE, "pending.json")   # 更新の途中。再起動後の版が読む
OK = os.path.join(STATE, "ok")                  # 新しい版が起動できた印
RESULT = os.path.join(STATE, "result.json")
UNIT = "housho-webui"
GOOD = "webui-good"
SETTLE_SECONDS = int(os.environ.get("SELFMOD_SETTLE_SECONDS", 20))
WATCH_SECONDS = int(os.environ.get("SELFMOD_WATCH_SECONDS", 240))                             # 新しい版が ok を書くまで待つ上限 (モデルの読み込みを含む)
GIT_ENV = {"GIT_AUTHOR_NAME": "museagent", "GIT_COMMITTER_NAME": "museagent",
           "GIT_AUTHOR_EMAIL": "museagent@localhost", "GIT_COMMITTER_EMAIL": "museagent@localhost"}


def git(*args, check=True, timeout=60):
    r = subprocess.run(["git", "-C", HERE, *args], capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, **GIT_ENV})
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {(r.stderr or r.stdout).strip()}")
    return r.stdout.strip()


def head():
    return git("rev-parse", "--short", "HEAD")


def dirty():
    return git("status", "--porcelain", "--", ".").splitlines()


def good():
    return git("rev-parse", "--short", GOOD, check=False) or None


def under_systemd():
    return bool(os.environ.get("INVOCATION_ID")) and subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", UNIT]).returncode == 0


# ---------------------------------------------------------------- 検査

def check(build=False):
    """(通ったか, 報告)。作業ツリーの現状を検査する"""
    out = []
    ok = True
    files = sorted(f for f in os.listdir(HERE) if f.endswith(".py"))
    r = subprocess.run([sys.executable, "-m", "py_compile", *files], cwd=HERE, capture_output=True, text=True)
    out.append("構文: " + ("OK" if not r.returncode else "失敗\n" + r.stderr.strip()))
    ok &= not r.returncode
    if ok:
        r = subprocess.run([sys.executable, "-c", "import agent, toolkit, webui, selfmod; "
                            "assert 'self_update' in toolkit.REGISTRY.tools"],
                           cwd=HERE, capture_output=True, text=True, timeout=60)
        out.append("import: " + ("OK" if not r.returncode else "失敗\n" + r.stderr.strip()[-1500:]))
        ok &= not r.returncode
    if ok:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/test_toolkit.py",
                            "tests/test_extras.py", "tests/test_research.py"], cwd=HERE, capture_output=True, text=True, timeout=240)
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "出力なし"
        out.append("テスト: " + ("OK " if not r.returncode else "失敗 ") + last)
        if r.returncode:
            out.append(r.stdout[-1500:])
        ok &= not r.returncode
    for js in ("web/app.js",):
        if ok and subprocess.run(["which", "node"], capture_output=True).returncode == 0:
            r = subprocess.run(["node", "--check", js], cwd=HERE, capture_output=True, text=True)
            out.append(f"{js}: " + ("OK" if not r.returncode else "失敗\n" + r.stderr.strip()[:800]))
            ok &= not r.returncode
    if build and ok:
        ok2, text = build_server()
        out.append(text)
        ok &= ok2
    return ok, "\n".join(out)


def build_server():
    """推論サーバー (C++) を作り直す。失敗したら再起動しない"""
    root = git("rev-parse", "--show-toplevel")
    bdir = os.path.join(root, "build-native")
    if not os.path.isdir(bdir):
        return False, "ビルド: build-native がない"
    r = subprocess.run(["cmake", "--build", bdir, "--target", "housho-serve", "-j8"], capture_output=True,
                       text=True, timeout=1500)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-8:])
    return not r.returncode, "ビルド: " + ("OK" if not r.returncode else "失敗\n" + tail)


# ---------------------------------------------------------------- 更新

def commit(message):
    git("add", "-A", "--", ".")
    if git("diff", "--cached", "--name-only"):
        git("commit", "-q", "-m", message)
        return True
    return False


def apply(message, task_id=None, build=False, note=""):
    """検査 → コミット → 見張りを別ユニットで起動して再起動を頼む。戻る前に自分は止められる"""
    if not under_systemd():
        return "エラー: systemd のサービス (housho-webui) として動いているときだけ再起動できる"
    if os.path.exists(PENDING):
        return "エラー: 前回の更新がまだ終わっていない (self_update status を見る)"
    ok, report = check(build)
    if not ok:
        return "検査に失敗したので更新しない。直してからもう一度:\n" + report
    os.makedirs(STATE, exist_ok=True)
    if not good():
        git("tag", GOOD, "HEAD")  # 初回は今動いている版を基準にする
    committed = commit(message or "self-update")
    new, prev = head(), good()
    for p in (OK, RESULT):
        if os.path.exists(p):
            os.remove(p)
    with open(PENDING, "w") as f:
        json.dump({"task": task_id, "new": new, "prev": prev, "message": message, "note": note,
                   "time": time.time(), "committed": committed}, f)
    subprocess.run(["systemd-run", "--user", "--collect", f"--unit=housho-selfmod-{int(time.time())}",
                    *(["-E", f"SELFMOD_WATCH_SECONDS={os.environ['SELFMOD_WATCH_SECONDS']}"]
                      if "SELFMOD_WATCH_SECONDS" in os.environ else []),
                    sys.executable, os.path.join(HERE, "selfmod.py"), "watch"],
                   check=True, capture_output=True)
    return (f"{report}\n更新を {new} としてコミットした (戻し先 {prev})。数秒後にこのサーバーが再起動する。"
            "再起動後、この会話に結果が届くので、届いたら続きをする。")


def watch():
    """別ユニットで動く見張り。再起動し、新しい版が ok を書かなければ戻す"""
    time.sleep(2)  # 呼び出し元の応答が会話に載るのを待つ
    pend = json.load(open(PENDING))
    restart()
    if wait_ok():
        result = {"status": "ok", "version": pend["new"]}
    else:
        git("checkout", pend["prev"], "--", ".")
        commit(f"rollback to {pend['prev']}: {pend['new']} did not start")
        for p in (OK,):
            if os.path.exists(p):
                os.remove(p)
        restart()
        back = wait_ok()
        result = {"status": "rolled_back" if back else "failed", "version": head(), "failed": pend["new"],
                  "log": journal()}
    json.dump(result, open(RESULT, "w"))
    # 結果を会話へ届けるのは起動した版 (resume)。失敗しても動いていれば届く


def restart():
    subprocess.run(["systemctl", "--user", "restart", UNIT], capture_output=True)


def wait_ok():
    end = time.monotonic() + WATCH_SECONDS
    while time.monotonic() < end:
        if os.path.exists(OK):
            return True
        time.sleep(1)
    return False


def journal():
    r = subprocess.run(["journalctl", "--user", "-u", UNIT, "-n", "25", "--no-pager"], capture_output=True, text=True)
    return r.stdout[-2500:]


def rollback(task_id=None):
    if not under_systemd():
        return "エラー: systemd のサービスとして動いているときだけ"
    prev = good()
    if not prev:
        return "戻し先 (動作確認済みの版) がない"
    if prev == head() and not dirty():
        return f"すでに動作確認済みの版 {prev} と同じ"
    os.makedirs(STATE, exist_ok=True)
    git("checkout", prev, "--", ".")
    commit(f"manual rollback to {prev}")
    with open(PENDING, "w") as f:
        json.dump({"task": task_id, "new": head(), "prev": prev, "message": "rollback", "note": "",
                   "time": time.time(), "committed": True}, f)
    for p in (OK, RESULT):
        if os.path.exists(p):
            os.remove(p)
    subprocess.run(["systemd-run", "--user", "--collect", f"--unit=housho-selfmod-{int(time.time())}",
                    sys.executable, os.path.join(HERE, "selfmod.py"), "watch"], check=True, capture_output=True)
    return f"{prev} に戻して再起動する"


# ---------------------------------------------------------------- 起動した版から

def on_start(app, port, token=None):
    """webui の起動が済んだ後に呼ぶ。更新の途中だったら、動いている印を書き、頼んだ会話へ知らせる"""
    if not os.path.exists(PENDING):
        return
    try:
        pend = json.load(open(PENDING))
    except ValueError:
        os.remove(PENDING)
        return
    import threading

    def run():
        # 自分の待ち受けが応答するのを確かめてから ok にする
        end = time.monotonic() + 60
        while time.monotonic() < end:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
                break
            except urllib.error.HTTPError:
                break  # 401 など。応答はある
            except OSError:
                time.sleep(1)
        time.sleep(SETTLE_SECONDS)   # up for good: a version that dies right after it started listening is not ok
        os.makedirs(STATE, exist_ok=True)
        open(OK, "w").write(head())
        git("tag", "-f", GOOD, "HEAD", check=False)
        # 見張りの判定を待ってから結果を読む
        end = time.monotonic() + 30
        while not os.path.exists(RESULT) and time.monotonic() < end:
            time.sleep(0.5)
        result = json.load(open(RESULT)) if os.path.exists(RESULT) else {"status": "ok", "version": head()}
        try:
            os.remove(PENDING)
        except OSError:
            pass
        task = app.tasks.get(pend.get("task") or "")
        if not task:
            return
        if result["status"] == "ok":
            text = (f"[自己更新] 再起動が完了した。版 {result['version']} で動いている (更新: {pend['message']})。"
                    + (f" 更新前のメモ: {pend['note']}" if pend.get("note") else "")
                    + " 動作を確かめて、元の作業の続きをする。")
        else:
            text = (f"[自己更新] 版 {result.get('failed')} は起動できなかったので {result['version']} に戻した"
                    f" ({result['status']})。起動ログ:\n{result.get('log', '')}\n原因を直してやり直す。")
        app.send(task, text)

    threading.Thread(target=run, daemon=True).start()


def status():
    lines = [f"ソース: {HERE}", f"現在: {head()}  動作確認済み: {good() or 'なし'}",
             f"未コミットの変更: {len(dirty())} 件" + ("".join("\n  " + x for x in dirty()[:15]))]
    if os.path.exists(PENDING):
        lines.append("更新の途中: " + open(PENDING).read())
    lines.append("履歴:\n" + git("log", "--oneline", "-8", "--", "."))
    lines.append("systemd: " + ("はい (再起動できる)" if under_systemd() else "いいえ (再起動できない)"))
    return "\n".join(lines)


def tool(tools, action, message="", build=False, note=""):
    task_id = getattr(getattr(tools, "perms", None), "task", None)
    task_id = getattr(task_id, "id", None)
    if action == "status":
        return status()
    if action == "check":
        return check(build)[1]
    if action == "history":
        return git("log", "--stat", "--format=%h %ad %s", "--date=short", "-10", "--", ".")
    if action in ("apply", "rollback"):
        # 再起動は進行中の他の会話も止めるので、モードによらず必ず利用者に聞く
        what = (f"自己更新: 検査してコミットし、Web UI を再起動します。\n変更: {message or '(説明なし)'}\n"
                f"未コミット {len(dirty())} 件。実行中の他の会話は中断されます。" if action == "apply"
                else "動作確認済みの版へ戻して再起動します。")
        if not tools.perms._ask(what):
            return "エラー: ユーザーが自己更新を拒否した"
        return apply(message, task_id, build, note) if action == "apply" else rollback(task_id)
    return "action は status/check/apply/rollback/history"


if __name__ == "__main__":
    if sys.argv[1:] == ["watch"]:
        watch()
