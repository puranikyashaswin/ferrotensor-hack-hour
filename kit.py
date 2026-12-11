"""Small helpers for the shell scripts. Standard library only.

Run it as: python3 -I kit.py COMMAND ARGS
  get FILE KEY[.KEY...]   print one value from a JSON file (nothing if it is missing)
  reply FILE PROMPT       print the first line of the "text" field of a generate JSON file, after the prompt that the text
                          starts with (the answer of a model that was trained on a text file; used by 1-chat-talk.sh)
  chat-kind MODEL         print rows when the tokenizer of the model folder has the ChatML tokens (a model trained on chat
                          rows, which `ferrotensor chat` opens), text when it has not, and nothing when there is no tokenizer
  info FILE               summarize `ferrotensor info --check --json`: one tab-separated line
  rescue-paths FOLDER [FINAL]  (used by 1-chat-rescue.sh) the folder of a step 1 model was moved: rewrite the folder it was made in,
                          in the model_path of its two state files, to FINAL (default FOLDER), the folder it will lie in. Prints how
                          many values it changed

The optional Wall feed (only when out/wall.env exists, see join.sh):
  join URL NAME           ask the Wall for a row; print "ID<TAB>TOKEN<TAB>NAME", or a message on stderr and exit 1.
                          NAME is the name the Wall returned, which can differ from the one asked for
  name                    print the name saved in out/wall.env (nothing when there is none)
  version                 print the kit version, which every post to the Wall carries as "kit"
  feed FILE PHASE         follow FILE (a metrics.jsonl) and post each complete line; run in the background
  live OUT BIN LIVEDIR TOTAL MESSAGE  follow a running pretrain and post a text from every saved checkpoint (see 1-chat-train.sh).
                          The text is the reply of the chat model to MESSAGE
  ask MODEL BIN MESSAGE [STEP]  ask a chat model folder MESSAGE and post the reply as a sample, with STEP when one is given
Posting always uses curl with a 2 second limit, and a failed post never stops the caller.
sample prints POSTED on stdout when the Wall took the post, so a script can tell.
"""

import array
import json
import math
import os
import re
import signal
import subprocess
import sys
import time


# The one place for the kit version. Every post to the Wall carries it as "kit".
KIT_VERSION = "kit-v3"


def watched_parent():
    """The pid of the script that started this helper.

    The scripts pass it as KIT_PARENT, so a helper that starts after its script is already gone still sees the
    difference. Without it (a helper run by hand or by a test) the parent at start-up is used.
    """
    try:
        return int(os.environ["KIT_PARENT"])
    except (KeyError, ValueError):
        return os.getppid()


def parent_gone(parent):
    """True when the process that started this helper has exited (the helper is then adopted by another one)."""
    return os.getppid() != parent


def load(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        return json.load(handle)


def cmd_get(path, dotted):
    try:
        value = load(path)
        for key in dotted.split("."):
            value = value[key]
    except (OSError, ValueError, KeyError, TypeError):
        return
    if value is not None:  # a JSON null is no value: print nothing, as for a missing key
        print(value)


def cmd_reply(path, prompt):
    try:
        text = load(path)["text"]
    except (OSError, ValueError, KeyError, TypeError):
        print("(no reply)")
        return
    if text.startswith(prompt):
        text = text[len(prompt):]
    line = clean_text(text, 400).split("\n")[0].strip()
    print(line if line else "(no reply)")


def chat_kind(model):
    """rows when model/tokenizer.json holds the two ChatML tokens, text when it does not, "" without a tokenizer."""
    try:
        with open(os.path.join(model, "tokenizer.json"), encoding="utf-8") as handle:
            raw = handle.read()
    except OSError:
        return ""
    return "rows" if "<|im_start|>" in raw and "<|im_end|>" in raw else "text"


def cmd_info(path):
    """Print: PASS or FAIL, adapter name, backend, device type, checks passed/total, note."""
    try:
        data = load(path)
    except (OSError, ValueError):
        print("FAIL\t-\t-\t-\t0/0\tno JSON from `info --check --json`")
        return
    if not isinstance(data, dict) or data.get("error"):
        print("FAIL\t-\t-\t-\t0/0\t%s" % (data.get("error", "bad output") if isinstance(data, dict) else "bad output"))
        return
    adapters = data.get("adapters") or []
    chosen = next((a for a in adapters if a.get("selected")), adapters[0] if adapters else None)
    checks = data.get("checks") or []
    passed = sum(1 for c in checks if c.get("passed"))
    if chosen is None:
        print("FAIL\t-\t-\t-\t%d/%d\tno GPU adapter found" % (passed, len(checks)))
        return
    note = ""
    if chosen.get("device_type") == "Cpu":
        note = "software adapter: it works but training will be very slow"
    ok = bool(checks) and passed == len(checks)
    print("%s\t%s\t%s\t%s\t%d/%d\t%s" % ("PASS" if ok else "FAIL", chosen.get("name", "?"),
          chosen.get("backend", "?"), chosen.get("device_type", "?"), passed, len(checks), note))


# ---- Optional Wall feed ----------------------------------------------------

WALL_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "wall.env")
INFO_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "info.json")
BACKENDS = {"metal": "Metal", "vulkan": "Vulkan", "dx12": "DX12"}
TOKEN_RE = re.compile(r"^[A-Za-z0-9._~+/=-]{8,256}$")
MIN_GAP = 0.5  # at most 2 metric posts per second


def wall_env(path=WALL_ENV):
    """Return (url, token) from out/wall.env, or None when the file is missing or bad.

    The file is read as text and never run as a script.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    values = dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    url = values.get("WALL_URL", "").strip().rstrip("/")
    token = values.get("WALL_TOKEN", "").strip()
    if not re.match(r"^https?://[^\s'\"]+$", url) or not TOKEN_RE.match(token):
        return None
    return url, token


NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")


def wall_name(path=WALL_ENV):
    """Return the name saved in out/wall.env by join.sh, or None (no file, no WALL_NAME line, or a bad value)."""
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    values = dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    name = values.get("WALL_NAME", "").strip()
    return name if NAME_RE.match(name) else None


def post_json(url, body, timeout=2):
    """POST body as JSON with curl. Return (ok, response text). Never raises.

    The body goes in on stdin so the token does not show in the process list. Every body gets the kit version.
    """
    if isinstance(body, dict):
        body = {**body, "kit": KIT_VERSION}
    cmd = ["curl", "-sS", "--proto", "=http,https", "--max-time", str(timeout), "-o", "-",
           "-w", "\n%{http_code}", "-H", "content-type: application/json", "--data-binary", "@-", url]
    try:
        done = subprocess.run(cmd, input=json.dumps(body).encode("utf-8"), capture_output=True,
                              timeout=timeout + 1)
    except (OSError, subprocess.SubprocessError) as err:
        return False, str(err)
    out = done.stdout.decode("utf-8", errors="replace")
    text, _, code = out.rpartition("\n")
    if done.returncode != 0:
        return False, done.stderr.decode("utf-8", errors="replace").strip()
    return code.startswith("2"), text or "HTTP " + code


# A Wall that stalls or fails must not slow the run. Every post except the join goes through post_wall, which keeps a
# short state file (out/wall.pause) shared by all helpers: after a timeout, or after 3 failures in a row, posts are skipped
# for 60 s, then one probe with a 1 s limit is tried; each failed probe doubles the wait, up to 300 s. A post that works
# deletes the file.
PAUSE_FIRST, PAUSE_MAX, PAUSE_PROBE, PAUSE_AFTER = 60, 300, 1, 3


def pause_path():
    return os.path.join(os.path.dirname(WALL_ENV), "wall.pause")


def read_pause():
    """Return (failures in a row, time until which posts are skipped; 0 when not paused)."""
    try:
        data = load(pause_path())
        return int(data["fails"]), float(data["until"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0, 0.0


def write_pause(fails, until):
    """Save the state with a temp file and a rename, so that a helper never reads half of it. A write failure is ignored."""
    path = pause_path()
    temp = path + ".tmp%d" % os.getpid()
    try:
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump({"fails": fails, "until": until}, handle)
        os.replace(temp, path)
    except OSError:
        try:
            os.unlink(temp)
        except OSError:
            pass


def clear_pause():
    try:
        os.unlink(pause_path())
    except OSError:
        pass


def post_wall(url, body, timeout=2):
    """post_json with the pause described above. Returns (ok, text); a skipped post is (False, "...paused...")."""
    fails, until = read_pause()
    now = time.time()
    if until > now:
        return False, "the room's screen is paused after failures for %d more seconds" % (until - now + 0.5)
    if until:  # the pause is over: one short probe
        timeout = min(timeout, PAUSE_PROBE)
    ok, text = post_json(url, body, timeout=timeout)
    if ok:
        if fails or until:
            clear_pause()
        return True, text
    fails += 1
    if "timed out" in text.lower():
        fails = max(fails, PAUSE_AFTER)  # a stall costs the full limit every time: pause at once
    if fails >= PAUSE_AFTER:
        write_pause(fails, time.time() + min(PAUSE_MAX, PAUSE_FIRST * 2 ** (fails - PAUSE_AFTER)))
    else:
        write_pause(fails, 0.0)
    return False, text


FINAL_TRIES = 3
STEP0_RETRY = 1.0    # seconds between two tries of the text for step 0 when the chat call fails (cmd_live)
FINAL_WINDOW = 120   # after a final post failed all its tries, later final posts try once for this many seconds
FINAL_PROBE = 1      # and the one try has this limit, so that a dead Wall adds little to the end of a run
LOST_TEXT = "The room's screen did not get your text. Your run is fine."


def final_path():
    return os.path.join(os.path.dirname(WALL_ENV), "wall.final")


def read_final():
    """Return (time until which final posts try once, the lines already printed in this window); (0, []) when none."""
    try:
        data = load(final_path())
        until = float(data["until"])
        return (until, list(data.get("said") or [])) if until > time.time() else (0.0, [])
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0, []


def write_final(until, said):
    """Save out/wall.final with a temp file and a rename. A write failure is ignored: the marker only saves time."""
    path = final_path()
    temp = path + ".tmp%d" % os.getpid()
    try:
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump({"until": until, "said": said}, handle)
        os.replace(temp, path)
    except OSError:
        try:
            os.unlink(temp)
        except OSError:
            pass


def clear_final():
    try:
        os.unlink(final_path())
    except OSError:
        pass


def post_final(url, body, tries=FINAL_TRIES, timeout=2):
    """Post the last post of a stage: it ignores the pause and tries up to `tries` times with the short limit.

    Training is over, so a few seconds of waiting cost nothing, and one Wi-Fi blip must not lose the result. A post that
    works ends the pause and removes out/wall.final. When all tries fail, out/wall.final is written, and for the next
    FINAL_WINDOW seconds every final post tries once with a FINAL_PROBE limit: a Wall that is dead adds a few seconds in
    total, not a few seconds per post. A failed try leaves the pause alone. Returns (ok, text of the last try).
    """
    until, _ = read_final()
    if until:
        tries, timeout = 1, min(timeout, FINAL_PROBE)
    text = ""
    for _ in range(tries):
        ok, text = post_json(url, body, timeout=timeout)
        if ok:
            clear_pause()
            clear_final()
            return True, text
    if not until:
        write_final(time.time() + FINAL_WINDOW, [])
    return False, text


def say_lost(line):
    """Print the line for a final post that failed, to stderr, unless it was already printed in the same window."""
    until, said = read_final()
    if line in said:
        return
    if until:
        write_final(until, said + [line])
    print(line, file=sys.stderr)


def clean_text(text, limit=200):
    """Cut to limit characters and drop control characters except newline."""
    return "".join(c for c in text if c == "\n" or (c.isprintable() and c != "\ufffd"))[:limit]


def backend_name(path=INFO_JSON):
    """Return Metal, Vulkan or DX12 from the selected adapter in out/info.json (setup.sh writes it), else None.

    Any other backend (a software one, OpenGL) is left out, so the Wall never shows a name it does not know.
    """
    try:
        adapters = load(path).get("adapters") or []
        chosen = next((a for a in adapters if a.get("selected")), adapters[0] if adapters else None)
        return BACKENDS.get(str(chosen.get("backend", "")).lower())
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def metric_body(line, phase, token):
    """Turn one metrics.jsonl line into the /api/metric body, or None when it has no loss.

    The first finetune line holds only eval_loss at step 0; it is sent as the loss at elapsed 0.
    An eval-only line at any later step (the last line of a finetune run) is skipped.
    grad_norm and tokens are added when the line has a usable value. A null, missing or non-finite
    value is left out, never sent as zero, because the Wall would draw a zero.
    """
    try:
        row = json.loads(line)
        step = int(row["step"])
        loss = row.get("loss")
        if loss is None:
            if step != 0:  # the eval-only line at the end of a run has no elapsed time and is not a training loss
                return None
            loss = row.get("eval_loss")
        loss = float(loss)
        elapsed = float(row.get("elapsed") or 0)
    except (ValueError, KeyError, TypeError):
        return None
    if not (math.isfinite(loss) and math.isfinite(elapsed)):
        return None
    body = {"token": token, "phase": phase, "step": step, "loss": round(loss, 4), "elapsed": round(elapsed, 1)}
    norm = row.get("grad_norm")
    if isinstance(norm, (int, float)) and not isinstance(norm, bool) and math.isfinite(norm) and norm >= 0:
        body["grad_norm"] = round(norm, 4)
    tokens = row.get("tokens")
    if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
        body["tokens"] = tokens
    return body


def cmd_feed(path, phase):
    """Follow path and post each complete line. Print the error count once, at the end."""
    env = wall_env()
    if env is None:
        return
    url, token = env
    stop = []
    for sig in (signal.SIGTERM, signal.SIGHUP):  # the script's stop, and the terminal closing
        signal.signal(sig, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = watched_parent()
    offset, tail = 0, b""
    pending, last_post = None, 0.0
    sent = failed = dropped = 0

    def read_new():
        nonlocal offset, tail, pending, dropped
        try:
            size = os.path.getsize(path)
            if size < offset:  # the file was replaced
                offset, tail = 0, b""
            with open(path, "rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
        except OSError:
            return
        offset += len(chunk)
        tail += chunk
        *lines, tail = tail.split(b"\n")  # the last piece has no newline yet: keep it
        for raw in lines:
            body = metric_body(raw.decode("utf-8", errors="replace"), phase, token)
            if body is not None:
                dropped += pending is not None
                pending = body

    backend = backend_name()

    def post_pending():
        nonlocal pending, last_post, sent, failed
        body, pending = pending, None
        if backend and not sent:  # on the first post that arrives; a failed first post is followed by a second try
            body["backend"] = backend
        last_post = time.monotonic()
        ok, _ = post_wall(url + "/api/metric", body)
        sent += ok
        failed += not ok

    while not stop and not parent_gone(parent):
        read_new()
        if pending is not None and time.monotonic() - last_post >= MIN_GAP:
            post_pending()
        time.sleep(0.1)
    read_new()  # the run is over: send what is complete, then stop
    if pending is not None:
        time.sleep(max(0.0, MIN_GAP - (time.monotonic() - last_post)))
        post_pending()
    extra = ", %d skipped to stay under 2 per second" % dropped if dropped else ""
    print("Feed to the room's screen (%s): %d posts sent, %d failed%s. Your run was not affected." % (phase, sent, failed, extra),
          file=sys.stderr)


def file_sig(path):
    """Return (modification time, size, inode) of a file, or None. A changed signature means a new file."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size, info.st_ino)


def saved_step(path):
    """Return the step in training_state.json (it is written right after the weights), or None."""
    try:
        return int(load(path)["step"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def chat_text(binary, folder, stderr_path, message, children=None, timeout=60, alive=None):
    """Ask a chat model folder one message through `chat --json` and return its reply, or None when that fails.

    The reply is greedy (temperature 0), so that the same weights always give the same text on the Wall.
    children (processes that a caller can stop) and alive (false when the caller no longer wants the reply) are optional.
    """
    reply = None
    with open(stderr_path, "wb") as err:
        try:
            child = subprocess.Popen(
                [binary, "chat", "--model", folder, "--max-new-tokens", "40", "--temperature", "0", "--json"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        except OSError:
            return None
        if children is not None:
            children.append(child)
        try:
            deadline = time.monotonic() + timeout
            payload = (message + "\n").encode("utf-8")
            while True:
                try:
                    data, _ = child.communicate(payload, timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    payload = None   # the message is sent with the first call only
                    if time.monotonic() > deadline or (alive is not None and not alive()):
                        raise
            if child.returncode == 0:
                lines = data.decode("utf-8", "replace").strip().splitlines()
                reply = str(json.loads(lines[0])["reply"]).strip() or None
        except (subprocess.TimeoutExpired, ValueError, KeyError, TypeError, IndexError):
            child.kill()
            child.communicate()
        finally:
            if children is not None:
                children.remove(child)
    return reply


def cmd_live(out, binary, live_dir, total, message):
    """Follow a running `pretrain` and post a text for step 0 and for every checkpoint it saves.

    Step 0 comes from OUT/init as soon as that folder is complete. A checkpoint is OUT/trained_weights.safetensors,
    which the binary replaces by renaming; the step is read from OUT/training_state.json, which is written right after.
    The weights are converted (convert_trained) into LIVEDIR/model.safetensors next to the config and tokenizer of
    OUT/init, and `chat` runs on that folder. The last step is not sampled here: the script posts it. A file that
    is still being written fails the size check in read_safetensors; the sample is tried once more after 0.3 s, then
    skipped. Nothing here raises: a failed step is skipped and counted. LIVEDIR.log (next to the folder) gets one line per text with
    the seconds spent. The watcher stops on SIGTERM or SIGHUP, or when its parent has exited, and then it stops a running chat call too.
    The text of every step is the reply of the chat model to message (chat_text).
    """
    env = wall_env()
    if env is None:
        return
    url, token = env
    stop, children = [], []

    def on_term(*_):
        stop.append(1)
        for child in children:
            try:
                child.terminate()
            except OSError:
                pass

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = watched_parent()
    weights = os.path.join(out, "trained_weights.safetensors")
    state = os.path.join(out, "training_state.json")
    init = os.path.join(out, "init")
    os.makedirs(live_dir, exist_ok=True)
    log = live_dir.rstrip("/") + ".log"
    counts = {"posted": 0, "skipped": 0}

    def alive():
        return not stop and not parent_gone(parent)

    def generate(folder):
        """Ask the chat model in folder for message; return its reply, or None."""
        path = os.path.join(live_dir, "generate.stderr")
        return chat_text(binary, folder, path, message, children, alive=alive)

    def post(text, step):
        ok, _ = post_wall(url + "/api/sample", {"token": token, "text": clean_text(text), "step": step})
        return ok

    def note(step, convert_s, generate_s, post_s, ok):
        try:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write("step %d convert %.2f generate %.2f post %.2f %s\n"
                             % (step, convert_s, generate_s, post_s, "posted" if ok else "post failed"))
        except OSError:
            pass

    def init_ready():
        """True when OUT/init holds a whole model and its config and tokenizer are copied to the live folder."""
        files = [os.path.join(init, n) for n in ("config.json", "tokenizer.json", "model.safetensors")]
        if not all(os.path.isfile(f) for f in files):
            return False
        try:
            read_safetensors(files[2])
        except (OSError, ValueError, KeyError, TypeError):
            return False  # still being written: look again
        for name in ("config.json", "tokenizer.json"):
            try:
                with open(os.path.join(init, name), "rb") as src, open(os.path.join(live_dir, name), "wb") as dst:
                    dst.write(src.read())
            except OSError:
                return False
        return True

    def sample_init():
        """Post the untrained text. True when it was made; False when the chat call failed (it is tried again on a later poll)."""
        started = time.monotonic()
        text = generate(init)
        made = time.monotonic()
        if text is None:
            return False
        ok = post(text, 0)
        counts["posted" if ok else "skipped"] += 1   # a text counts as posted only when the Wall accepted it
        note(0, 0.0, made - started, time.monotonic() - made, ok)
        return True

    def sample_checkpoint(step_seen):
        """Convert the saved weights and post a text. Returns (step handled or None, signature of the weights looked at)."""
        before = None
        for attempt in range(2):
            before = file_sig(weights)
            step = saved_step(state)
            if step is None or step <= step_seen or step >= total or before is None:
                return None, before
            started = time.monotonic()
            try:
                convert_trained(weights, os.path.join(live_dir, "model.safetensors"))
            except (OSError, ValueError, KeyError, TypeError):
                time.sleep(0.3)  # half a file, or an old one being replaced: once more
                continue
            if file_sig(weights) != before or saved_step(state) != step:
                continue  # a newer checkpoint arrived while converting: take that one
            converted = time.monotonic()
            text = generate(live_dir)
            made = time.monotonic()
            if text is None:
                counts["skipped"] += 1   # generate failed: this checkpoint gets no text
                return step, before
            ok = post(text, step)
            counts["posted" if ok else "skipped"] += 1
            note(step, converted - started, made - converted, time.monotonic() - made, ok)
            return step, before
        counts["skipped"] += 1
        return None, before

    init_done, text_done, last_try = False, False, 0.0
    seen_sig, step_seen = None, 0
    while alive():
        if not init_done:
            init_done = init_ready()   # the config and tokenizer are in place: the checkpoint folder can use them
        if init_done and not text_done and time.monotonic() - last_try >= STEP0_RETRY:
            last_try = time.monotonic()
            text_done = sample_init()   # a failed generate is tried again on the next polls, until one works or the run ends
        sig = file_sig(weights)
        if init_done and sig is not None and sig != seen_sig:
            # The state file follows the weights by a moment: give it up to 5 s to name the new step.
            waited = 0.0
            while alive() and waited < 5 and not ((saved_step(state) or 0) > step_seen):
                time.sleep(0.1)
                waited += 0.1
            posted, looked_at = sample_checkpoint(step_seen) if alive() else (None, sig)
            seen_sig = looked_at  # the signature that was converted, never a new read: a checkpoint saved meanwhile is next
            if posted is not None:
                step_seen = posted
        time.sleep(0.2)
    if init_done and not text_done:
        counts["skipped"] += 1   # step 0 never got a text
    print("Live text: %d texts posted, %d skipped. Your run was not affected." % (counts["posted"], counts["skipped"]),
          file=sys.stderr)


def cmd_join(url, name):
    """Ask for a row and print "ID<TAB>TOKEN<TAB>NAME".

    The Wall may add a number to a name that is taken, so the name it returns is the one that counts.
    It is cleaned like the asked-for name; a reply without a usable name falls back to the asked-for one.
    """
    ok, text = post_json(url.rstrip("/") + "/api/join", {"name": name}, timeout=5)
    try:
        data = json.loads(text)
        token = str(data["token"])
        ident = str(data["id"])
    except (ValueError, KeyError, TypeError):
        data = None
    if not ok or data is None or not TOKEN_RE.match(token) or not re.match(r"^[A-Za-z0-9._~-]{1,64}$", ident):
        sys.exit("the room's screen did not accept the join: " + text[:200].replace("\n", " "))
    given = data.get("name") if isinstance(data, dict) else None
    chosen = re.sub(r"[^A-Za-z0-9_.-]", "_", given)[:40] if isinstance(given, str) and given.strip() else name
    clear_pause()  # a new row on a Wall that works: start again
    print("%s\t%s\t%s" % (ident, token, chosen))


def wall_post_once(path, make_body, what, lost=None):
    """Post one body to the Wall when out/wall.env exists. A failure prints one note and nothing else.

    With lost (the line to print), this is a final post: it ignores the pause and tries 3 times (post_final), and when
    all fail the one line lost is printed.

    Prints POSTED on stdout when the Wall took it, for the shell script that wants to know. Returns True, False,
    or None when there is no wall.env.
    """
    env = wall_env()
    if env is None:
        return None
    url, token = env
    ok, text = post_final(url + path, make_body(token)) if lost else post_wall(url + path, make_body(token))
    if ok:
        print("POSTED")
    elif lost:
        say_lost(lost)
    else:
        print("Room's screen: could not post %s (%s). The room's screen is optional, your run is fine." % (what, text[:80]), file=sys.stderr)
    return ok


def cmd_ask(model, binary, message, step=None):
    """Ask a chat model folder MESSAGE and post its reply as a sample (with "step" when given, else without).

    Nothing happens without out/wall.env. A failed chat, an empty reply or a failed post only skips the post: the caller's
    run is never stopped. It is the last post of a stage, so it ignores the pause like cmd_sample.
    """
    if wall_env() is None:
        return
    folder = os.path.dirname(WALL_ENV)
    reply = chat_text(binary, model, os.path.join(folder, "ask.stderr"), message)
    if reply is None:
        return

    def body(token):
        sent = {"token": token, "text": clean_text(reply)}
        if step not in (None, ""):
            sent["step"] = int(step)
        return sent

    wall_post_once("/api/sample", body, "the reply", lost=LOST_TEXT)


# ---- Live text from a pretraining checkpoint --------------------------------

EMBEDDING = "model.embed_tokens.weight"


def read_safetensors(path):
    """Read an F32 safetensors file whole and return {name: (shape, array of floats)}.

    The file must be complete: its size has to be 8 + header length + the end of the last tensor, else ValueError. A file
    that is still being written (or cut short) never gets past this check. The values are little-endian on disk.
    """
    with open(path, "rb") as handle:
        raw = handle.read()
    if len(raw) < 8:
        raise ValueError("too short for a safetensors header")
    length = int.from_bytes(raw[:8], "little")
    if length > len(raw) - 8:
        raise ValueError("the header is longer than the file")
    header = json.loads(raw[8:8 + length])
    end = max([t["data_offsets"][1] for k, t in header.items() if k != "__metadata__"] or [0])
    if 8 + length + end != len(raw):
        raise ValueError("the file is %d bytes, its header says %d" % (len(raw), 8 + length + end))
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, stop = info["data_offsets"]
        shape = [int(d) for d in info["shape"]]
        if info["dtype"] != "F32" or stop - start != 4 * math.prod(shape):
            raise ValueError("tensor %s is not a whole F32 tensor" % name)
        values = array.array("f")
        values.frombytes(raw[8 + length + start:8 + length + stop])
        if sys.byteorder == "big":
            values.byteswap()
        tensors[name] = (shape, values)
    return tensors


def transpose(values, rows, cols):
    """Return the row-major rows x cols matrix as the cols x rows one. A strided slice per output row keeps it in C."""
    out = array.array("f", bytes(4 * rows * cols))
    for j in range(cols):
        out[j * rows:(j + 1) * rows] = values[j::cols]
    return out


def convert_trained(src, dst):
    """Write the trained base weights of `ferrotensor pretrain` (src) as a model.safetensors that `generate` loads.

    This is the binary's own export rule (write_hf_weights in ferrotensor-trainer/src/pretrain.rs, release 0.7.4):
    every 2-D tensor except model.embed_tokens.weight is a linear weight and is transposed from [in, out] to
    [out, in]; every other tensor is written as it is; tensors are sorted by name; values are F32; the header holds
    {"format": "pt"} as metadata and is padded with spaces to a multiple of 8 bytes. dst is written through a
    temporary name and renamed, so a reader never sees half a file. Raises ValueError for an incomplete src.
    """
    tensors = read_safetensors(src)
    header = {"__metadata__": {"format": "pt"}}
    parts, offset = [], 0
    for name in sorted(tensors):
        shape, values = tensors[name]
        if len(shape) == 2 and name != EMBEDDING:
            values, shape = transpose(values, shape[0], shape[1]), [shape[1], shape[0]]
        if sys.byteorder == "big":
            values = array.array("f", values)
            values.byteswap()
        size = 4 * len(values)
        header[name] = {"data_offsets": [offset, offset + size], "dtype": "F32", "shape": shape}
        parts.append(values.tobytes())
        offset += size
    text = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    text += b" " * (-len(text) % 8)
    tmp = dst + ".tmp"
    with open(tmp, "wb") as handle:
        handle.write(len(text).to_bytes(8, "little") + text)
        for part in parts:
            handle.write(part)
    os.replace(tmp, dst)


STATE_FILES = ("training_state.json", "trained_weights.safetensors.state.json")
STATE_PATH = re.compile(r'("model_path"\s*:\s*)("(?:[^"\\]|\\.)*")')


def rescue_paths(folder, final=None):
    """Point the saved model_path of a step 1 model at the folder it now lies in; return how many values changed.

    pretrain --resume refuses a model whose training_state.json says it was made in another folder (model_path is that
    folder plus /init). Only the text of the model_path values changes; every other byte stays (dataset_path also holds the old folder,
    but step 2 makes the tokens again and the binary does not compare it).
    """
    final = final or folder
    state = os.path.join(folder, STATE_FILES[0])
    old = load(state).get("model_path")
    if not isinstance(old, str) or not re.search(r"[/\\]init$", old):
        raise ValueError("%s has no model_path that ends in /init" % STATE_FILES[0])
    old_base = old[:-5]
    changed = 0
    for name in STATE_FILES:
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as handle:
            text = handle.read()

        def swap(found):
            nonlocal changed
            value = json.loads(found.group(2))
            if not isinstance(value, str) or not value.startswith(old_base):
                return found.group(0)
            changed += 1
            return found.group(1) + json.dumps(final + value[len(old_base):], ensure_ascii=False)

        new = STATE_PATH.sub(swap, text)
        if new != text:
            with open(path + ".part", "w", encoding="utf-8") as handle:
                handle.write(new)
            os.replace(path + ".part", path)
    return changed


def main():
    args = sys.argv[1:]
    if args[:1] == ["get"] and len(args) == 3:
        cmd_get(args[1], args[2])
    elif args[:1] == ["reply"] and len(args) == 3:
        cmd_reply(args[1], args[2])
    elif args[:1] == ["chat-kind"] and len(args) == 2:
        print(chat_kind(args[1]))
    elif args[:1] == ["info"] and len(args) == 2:
        cmd_info(args[1])
    elif args[:1] == ["join"] and len(args) == 3:
        cmd_join(args[1], args[2])
    elif args[:1] == ["feed"] and len(args) == 3:
        cmd_feed(args[1], args[2])
    elif args[:1] == ["live"] and len(args) == 6:
        cmd_live(args[1], args[2], args[3], int(args[4]), args[5])
    elif args[:1] == ["ask"] and len(args) in (4, 5):
        cmd_ask(*args[1:])
    elif args[:1] == ["name"] and len(args) == 1:
        name = wall_name()
        if name:
            print(name)
    elif args[:1] == ["version"] and len(args) == 1:
        print(KIT_VERSION)
    elif args[:1] == ["rescue-paths"] and len(args) in (2, 3):
        try:
            print(rescue_paths(*args[1:]))
        except (OSError, ValueError, AttributeError) as err:
            sys.exit("cannot rewrite the saved paths of %s: %s" % (args[1], err))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
