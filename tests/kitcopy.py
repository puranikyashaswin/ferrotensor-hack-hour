"""A throwaway copy of the kit for tests that run the real scripts with the stub binary and a stub Wall.

Used by the tests that run the real scripts. Standard library only, no network beyond 127.0.0.1.
"""

import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from pathlib import Path

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
SCRIPTS = ("kit.py", "lib.sh", "join.sh", "setup.sh", "1-chat-train.sh", "1-chat-talk.sh", "2-style-train.sh",
           "2-style-talk.sh", "1-chat-rescue.sh", "3-page-talk.sh")


def make_kit(wall_url=None, info=True, name=None):
    """Return the path of a new kit folder: scripts, the stub binary and, with wall_url, out/wall.env."""
    kit = Path(tempfile.mkdtemp(prefix="kit" if name is None else name))
    (kit / "bin").mkdir()
    (kit / "out").mkdir()
    (kit / "offline").mkdir()
    for script in SCRIPTS:
        shutil.copy(KIT / script, kit / script)
    (kit / "chat").mkdir()
    for name in ("gen_chat.py", "exam.json", "card.py", "page_talk.py", "make_pdf.py", "page_limits.py"):  # 1-chat-train.sh makes its data with the generator, which reads the exam
        shutil.copy(KIT / "chat" / name, kit / "chat" / name)
    (kit / "chat" / "cards").mkdir()
    shutil.copy(KIT / "chat" / "cards" / "natural-questions.json", kit / "chat" / "cards" / "natural-questions.json")
    os.symlink(TESTS / "stub_ferrotensor.py", kit / "bin" / "ferrotensor")
    if info:
        shutil.copy(TESTS / "fixtures" / "info.json", kit / "out" / "info.json")
    if wall_url:
        (kit / "out" / "wall.env").write_text("WALL_URL=%s\nWALL_TOKEN=stubtoken0123456789\nWALL_NAME=tester\n" % wall_url)
    return kit


def snapshot(root):
    """Every path under root with its size and modification time, to compare before and after."""
    state = {}
    for path in sorted(Path(root).rglob("*")):
        info = path.lstat()
        state[str(path.relative_to(root))] = (info.st_size, info.st_mtime_ns, stat.S_ISDIR(info.st_mode))
    return state


def run_env(kit, **extra):
    """The environment of a script run: fast stub, curl to 127.0.0.1 only, the Hugging Face cache out of reach."""
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
    env.update(NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", HOME=str(kit / "home"), HF_HOME=str(kit / "home" / "hf"),
               STUB_RUN_SECONDS="0.3", STUB_CHECKPOINT_GAP="0.2")
    for name in ("FERROTENSOR", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):  # a real cache stays out of reach
        env.pop(name, None)
    env.update(extra)
    return env


def run_script(kit, name, *args, timeout=120, **extra):
    """Run one kit script to its end. Returns the CompletedProcess with text output."""
    return subprocess.run([str(kit / name), *args], cwd=kit, env=run_env(kit, **extra), capture_output=True, text=True,
                          timeout=timeout)


def _default_signals():
    for number in (signal.SIGINT, signal.SIGHUP):
        signal.signal(number, signal.SIG_DFL)


def start_script(kit, name, *args, **extra):
    """Start a script in a session of its own (so that no signal reaches the test) and return the Popen.

    SIGINT and SIGHUP are reset to their defaults first. A test run started with nohup or as a background job ignores
    them, a script inherits that, and bash cannot trap a signal that was ignored when it started: the tests of Ctrl+C
    and of a closing terminal would then fail for a reason that has nothing to do with the script.
    """
    return subprocess.Popen([str(kit / name), *args], cwd=kit, env=run_env(kit, **extra), stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True, start_new_session=True, preexec_fn=_default_signals)


def processes_of(kit):
    """The running processes whose command line holds the kit's path: [(pid, command)]. Zombies do not count."""
    listing = subprocess.run(["ps", "-axo", "pid=,stat=,command="], capture_output=True, text=True).stdout
    found = []
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and str(kit) in parts[2] and not parts[1].startswith("Z") and int(parts[0]) != os.getpid():
            found.append((int(parts[0]), parts[2]))
    return found


def wait_for(test, seconds=15):
    """Poll test() until it is true; return whether it became true."""
    end = time.time() + seconds
    while time.time() < end:
        if test():
            return True
        time.sleep(0.1)
    return False


def has(kit, *words):
    """True when some process of the kit has every word in its command line."""
    return any(all(w in cmd for w in words) for _, cmd in processes_of(kit))


def kill_all(kit):
    """Last resort at the end of a test: kill whatever of the kit is still running."""
    for pid, _ in processes_of(kit):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
