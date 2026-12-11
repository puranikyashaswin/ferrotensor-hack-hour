#!/usr/bin/env python3
"""The style card: what the guest's own assistant writes about the guest, its check, and the rules that restyle the chat data.

Standard library only. Used by gen_chat.py (--card FILE) and card_eval.py. Check a card from the shell:
  python3 -I chat/card.py check CARD.json
Take the card out of an assistant's answer (code fence, sentences around it, curly quotes) and write the clean card:
  python3 -I chat/card.py prepare ANSWER.txt CLEAN.json

A card is one JSON object. Only "name" is required.
  name     the guest's first name (letters, 1 to 20). It fills the "who trained you" slot and the identity replies.
  facts    a list of {"kind": KIND, "value": "..."}; KIND is one of the kinds in FACT_KINDS (city, work, study, food, drink,
           music, colour, film, sport, team, language, trip, festival, bike). The value is written to fit after the
           reply words shown by `python3 -I chat/card.py kinds` (for work: "a graphic designer").
  words    the guest's own words for "hello", "yes", "no", "thanks" and "bye": a list of up to 6 short strings for each.
  case     "lower" (the guest types in lower case) or "normal" (the default).
  end      what happens to the last mark of a reply: "keep" (default), "drop_period" or "drop_all".
  swaps    {"generic phrase": "the guest's phrase"}, replaced as whole words in every reply.
  fillers  {"start": [...], "end": [...]}: words the guest puts before or after a reply ("arre", "yaar", "lol").
  emoji    a list of emoji the guest ends messages with.
  rates    {"filler_start", "filler_end", "emoji", "double_question"}: each a number from 0 to 1 (defaults 0.2, 0.2, 0.1, 0).
  samples  30 to 100 rows {"prompt": "...", "response": "..."} typed as the guest would, at most 30 words each.
"""
import itertools
import json
import os
import re
import sys
import unicodedata

CLASSES = ["hello", "yes", "no", "thanks", "bye"]
# The generic word of each class in a generic reply. Yes and no count at the start only; the others at every place.
CLASS_RE = {
    "hello": re.compile(r"\b(Hello|Hi|Hey)\b", re.I),
    "yes": re.compile(r"^Yes(?=[,!.])"),
    "no": re.compile(r"^No(?=[,!.])"),
    "thanks": re.compile(r"\b(Thank you|Thanks)\b", re.I),
    "bye": re.compile(r"\b(Goodbye|Bye bye|Bye)\b", re.I),
}
EVERYWHERE = ("hello", "thanks", "bye")  # these are swapped at every place they stand; yes and no only at the start
# The same generic words found anywhere in a reply, used to see that a generic word was left behind.
GENERIC_RE = {
    "hello": re.compile(r"\b(hello|hi|hey)\b", re.I),
    "yes": re.compile(r"\byes\b", re.I),
    "no": re.compile(r"^no(?=[,!.])", re.I),
    "thanks": re.compile(r"\b(thank you|thanks)\b", re.I),
    "bye": re.compile(r"\b(goodbye|bye bye|bye)\b", re.I),
}
KEYS = {"name", "facts", "words", "case", "end", "swaps", "fillers", "emoji", "rates", "samples"}
RATE_KEYS = {"filler_start": 0.2, "filler_end": 0.2, "emoji": 0.1, "double_question": 0.0}
MIN_SAMPLES, MAX_SAMPLES, SAMPLE_WORDS = 30, 100, 30

# The reply slot is {v}. `over` names the generic topic whose replies the fact replaces (so the data does not
# contradict itself). Wordings are lower case; every seventh one is held out, as in gen_chat.py.
FACT_KINDS = {
    "city": dict(over="live", replies=["I live in {v}.", "{v}! That is where I live.", "I am from {v}.", "My home is in {v}."],
                 words=["which town do you live in", "tell me your city", "what is your city", "which city is home for you",
                        "in which city do you stay", "where do you reside", "what city do you call home", "your city please",
                        "which city do you belong to", "so which city do you live in", "which city are you living in",
                        "name the city you live in", "what is the name of your city", "which city is your home",
                        "city you live in", "what is the city you live in"]),
    "work": dict(over=None, replies=["I work as {v}.", "I am {v}. That is my work.", "My job is simple: I am {v}.",
                                     "I work as {v}, most days."],
                 words=["what do you do for work", "what is your job", "what work do you do", "what is your profession",
                        "how do you earn a living", "what do you do for a living", "tell me about your work",
                        "where do you work and what", "what is your occupation", "so what is your work", "what kind of job do you have",
                        "do you have a job", "what do you do all week", "what is your day job", "which job do you have",
                        "tell me your profession"]),
    "study": dict(over=None, replies=["I study {v}.", "I am studying {v}.", "My course is {v}.", "{v}, that is what I study."],
                  words=["what do you study", "what is your course", "which subject are you studying", "what is your major",
                         "what are you studying", "which course are you doing", "what is your degree", "are you a student",
                         "what do you study at college", "which stream are you in", "what is your field of study",
                         "what subject do you study", "tell me about your studies", "what do you learn at college",
                         "so what do you study", "which degree are you doing"]),
    "food": dict(over="food", replies=["My favourite food is {v}.", "I love {v}.", "{v}, every time.", "I could eat {v} all day."],
                 words=["which dish do you love most", "what is your go to food", "what food do you love", "your favourite meal",
                        "what do you order the most", "what is the one food you love", "which food do you like the most",
                        "what is your comfort food", "what would you eat every day", "tell me your best dish",
                        "what do you cook the most", "what is your top food", "which meal is your favourite",
                        "which food makes you happy", "what is your favourite thing on the menu", "name your favourite dish"]),
    "drink": dict(over=None, replies=["I like {v} the most.", "My drink is {v}.", "{v}, always.", "I drink {v} every day."],
                  words=["what do you drink", "what is your favourite drink", "which drink do you like", "what do you like to drink",
                         "what is your go to drink", "which drink do you love", "what do you drink in the morning",
                         "tea or coffee or something else", "what is your usual drink", "what drink do you order",
                         "which drink is your favourite", "what do you sip all day", "name your favourite drink",
                         "what beverage do you like", "so what do you drink", "which drink do you pick"]),
    "music": dict(over="music", replies=["I listen to {v}.", "I love {v}.", "My music is {v}.", "{v} is my favourite music."],
                  words=["what kind of music do you listen to", "which music do you love", "what is your music taste",
                         "what do you play on repeat", "which songs do you listen to", "what is on your playlist",
                         "what genre do you like", "which type of music is your favourite", "what do you listen to all day",
                         "tell me your music taste", "what music is your favourite", "what do you hear when you work",
                         "which music do you pick", "so what music do you like", "what are you listening to these days",
                         "name your favourite kind of music"]),
    "colour": dict(over="colour", replies=["My favourite colour is {v}.", "I like {v}.", "{v}, it looks great.", "I pick {v}."],
                   words=["which colour do you love", "what colour do you wear the most", "your favourite shade",
                          "what is the colour you love", "which colour suits you", "pick a colour you like",
                          "what is your top colour", "which colour makes you happy", "what colour do you pick",
                          "which colour is your favourite", "tell me a colour you love", "what colour is your pick",
                          "so which colour do you like", "name your favourite colour", "which colour would you choose",
                          "what is your preferred colour"]),
    "film": dict(over="film", replies=["I like {v}.", "My favourite is {v}.", "I love watching {v}.",
                                       "{v}! I can watch it again and again."],
                 words=["which films do you watch", "what kind of movies do you like", "what is your movie taste",
                        "which movies do you love", "what do you watch on weekends", "what genre of film do you like",
                        "which type of movie is your favourite", "what do you watch at night", "tell me your movie taste",
                        "so what movies do you like", "what do you watch when you are free", "name your favourite kind of film",
                        "which film type do you pick", "what is your go to movie"],
                 held=["what sort of movies do you prefer", "which kind of film do you enjoy"]),
    "sport": dict(over="sport", replies=["I like {v}.", "I play {v} on weekends.", "{v} is my sport.", "I love {v}."],
                  words=["which sport do you play", "what do you play on weekends", "what is your game", "what sport are you into",
                         "which sport do you love", "what do you play with friends", "tell me your sport",
                         "so which sport do you play", "which sport do you enjoy", "what is the sport you play",
                         "what game do you play", "name the sport you love", "what sport is your favourite",
                         "which game do you like to play"],
                  held=["what is the sport you like to play", "which sport is yours"]),
    "team": dict(over=None, replies=["I support {v}.", "My team is {v}.", "{v}, all the way.", "I cheer for {v}."],
                 words=["which team do you support", "who do you cheer for", "what is your team", "which team is yours",
                        "which team are you a fan of", "who is your favourite team", "which side do you back",
                        "what team do you root for", "so which team do you support", "tell me your team",
                        "which team do you follow", "name the team you support", "which team do you love",
                        "who are you rooting for", "what is your favourite team", "which team will you back"]),
    "language": dict(over="language", replies=["I speak {v}.", "I know {v}.", "I talk in {v}.", "{v}, mostly."],
                     words=["which languages do you speak", "what languages do you talk in", "what is your mother tongue",
                            "which language do you use at home", "what language do you chat in", "tell me your languages",
                            "which languages are you fluent in", "what languages can you manage", "so what languages do you speak",
                            "which language do you text in", "name the languages you speak", "what do you speak with friends",
                            "which languages do you use", "what language do you think in", "what are your languages",
                            "which tongue do you speak"]),
    "trip": dict(over=None, replies=["I want to visit {v}.", "My dream trip is {v}.", "{v}! I want to go there.",
                                     "I would love to see {v}."],
                 words=["where do you want to travel", "what is your dream trip", "which place do you want to visit",
                        "where would you go on a holiday", "which trip do you dream of", "what is your dream destination",
                        "where do you want to go next", "which place is on your travel list", "so where do you want to travel",
                        "tell me your dream destination", "where is your next holiday", "which place do you want to see",
                        "name a place you want to visit", "where would you like to go", "what is your bucket list place",
                        "which place do you dream about"]),
    "festival": dict(over=None, replies=["My favourite festival is {v}.", "I love {v}.", "{v} is the best time of the year.",
                                         "I wait for {v} every year."],
                     words=["which festival do you like", "what is your favourite festival", "which festival do you love",
                            "what festival do you wait for", "which festival is your favourite", "what is your best festival",
                            "so which festival do you like", "which festival do you enjoy the most", "tell me your favourite festival",
                            "what festival makes you happy", "name your favourite festival", "which festival is the best for you",
                            "what festival do you celebrate the most", "which holiday do you love", "what is the festival you like",
                            "which festival do you pick"]),
    "bike": dict(over=None, replies=["I ride {v}.", "My ride is {v}.", "I have {v}.", "{v}, that is my ride."],
                 words=["what do you ride", "how do you get to work", "what is your ride", "which vehicle do you have",
                        "what do you travel on", "do you have a vehicle", "what is your daily ride", "which bike or scooter do you have",
                        "so what do you ride", "how do you travel in town", "tell me about your ride", "what vehicle do you use",
                        "name your vehicle", "what do you drive"],
                 held=["what do you commute on", "which ride do you own"]),
}

# The honest identity replies. These replace the replies of three generic topics, so that the model says what it is.
IDENTITY = {
    "who_are_you": ["I am Ferro, a small model trained to talk like {name}.", "I am Ferro. I am a small model trained to talk like {name}.",
                    "I am a tiny model called Ferro. I was trained to talk like {name}.",
                    "I am Ferro, a small chat model. I talk like {name}, but I am not {name}.",
                    "I am not {name}. I am Ferro, a small model trained to talk like {name}.",
                    "I am Ferro, a tiny model. I was trained on this laptop to sound like {name}.",
                    "I am a small model, Ferro. {name} trained me to talk the way {name} talks.",
                    "I am Ferro. I am only a small model that learned to chat like {name}."],
    "are_you_x": ["No, I am Ferro, a small model trained to talk like {name}.", "No, I am a small model called Ferro. I talk like {name}.",
                  "I am not a person. I am Ferro, a small model trained to talk like {name}.",
                  "No! I am Ferro, a tiny model trained to sound like {name}.",
                  "No, I am a tiny AI called Ferro. I was trained to talk like {name}.",
                  "I am a program, not a person. I am a small model trained to talk like {name}.",
                  "No, I am just Ferro, a small model. I talk like {name}, but I am not {name}."],
    "other_ai": ["No, I am Ferro, a small model trained to talk like {name}, not a big assistant.",
                 "No, I am not. I am Ferro, a tiny model trained to talk like {name}.",
                 "No, I am Ferro! I am much smaller than those big assistants. I talk like {name}.",
                 "No. I am Ferro, a small model. I was trained on this laptop to sound like {name}.",
                 "No, I am just Ferro. A small model that talks like {name}.",
                 "I am not. I am Ferro, a very small model trained to talk like {name}.",
                 "No, I am Ferro. Those are big models. I am tiny and talk like {name}."],
}


# ---------------------------------------------------------------- the check
def _words_ok(s, max_words):
    return isinstance(s, str) and s.strip() == s and 0 < len(s) <= 40 and 0 < len(s.split()) <= max_words and \
        not any(ord(c) < 32 for c in s)


def validate(card):
    """Returns (errors, warnings, clean card). The clean card has every default filled in and the samples checked."""
    errors, warnings = [], []
    if not isinstance(card, dict):
        return ["the card must be one JSON object"], [], None
    for k in card:
        if k not in KEYS:
            errors.append("unknown field %r (allowed: %s)" % (k, ", ".join(sorted(KEYS))))
    name = card.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z]{1,20}", name or ""):
        errors.append("name is required: 1 to 20 letters, no spaces")
        name = "X"
    case = card.get("case", "normal")
    if case not in ("lower", "normal"):
        errors.append('case must be "lower" or "normal"')
    end = card.get("end", "keep")
    if end not in ("keep", "drop_period", "drop_all"):
        errors.append('end must be "keep", "drop_period" or "drop_all"')
    low = case == "lower"

    def fix(s):
        return s.lower() if low and isinstance(s, str) else s

    facts, seen = [], set()
    for i, f in enumerate(card.get("facts", [])):
        if not (isinstance(f, dict) and set(f) == {"kind", "value"} and isinstance(f["value"], str)):
            errors.append('facts[%d] must be {"kind": ..., "value": ...}' % i)
            continue
        if f["kind"] not in FACT_KINDS:
            errors.append("facts[%d]: unknown kind %r (kinds: %s)" % (i, f["kind"], ", ".join(FACT_KINDS)))
        elif f["kind"] in seen:
            errors.append("facts[%d]: kind %r given twice" % (i, f["kind"]))
        elif not _words_ok(f["value"], 8) or re.search(r"[{}]", f["value"]):
            errors.append("facts[%d]: the value must be 1 to 8 words, no braces" % i)
        else:
            seen.add(f["kind"])
            facts.append({"kind": f["kind"], "value": fix(f["value"])})
    words = {}
    w = card.get("words", {})
    if not isinstance(w, dict):
        errors.append("words must be an object")
        w = {}
    for c, lst in w.items():
        if c not in CLASSES:
            errors.append("words: unknown class %r (classes: %s)" % (c, ", ".join(CLASSES)))
        elif not (isinstance(lst, list) and 1 <= len(lst) <= 6 and all(_words_ok(x, 4) for x in lst)):
            errors.append("words.%s must be a list of 1 to 6 strings of at most 4 words" % c)
        else:
            words[c] = [fix(x) for x in lst]
    swaps = {}
    sw = card.get("swaps", {})
    if not (isinstance(sw, dict) and len(sw) <= 40 and all(_words_ok(k, 4) and _words_ok(v, 4) for k, v in sw.items())):
        errors.append("swaps must be an object of at most 40 short phrase pairs")
    else:
        swaps = {k: fix(v) for k, v in sw.items()}
        for k in swaps:
            for f in facts:
                if re.search(r"\b%s\b" % re.escape(k), f["value"], re.I):
                    warnings.append("swap %r also occurs in the fact value %r" % (k, f["value"]))
    fillers = {"start": [], "end": []}
    fl = card.get("fillers", {})
    if not (isinstance(fl, dict) and set(fl) <= {"start", "end"}):
        errors.append('fillers must be {"start": [...], "end": [...]}')
    else:
        for side in ("start", "end"):
            lst = fl.get(side, [])
            if not (isinstance(lst, list) and len(lst) <= 8 and all(_words_ok(x, 3) for x in lst)):
                errors.append("fillers.%s must be a list of at most 8 strings of at most 3 words" % side)
            else:
                fillers[side] = [fix(x) for x in lst]
    emoji = card.get("emoji", [])
    if not (isinstance(emoji, list) and len(emoji) <= 6 and all(isinstance(e, str) and 1 <= len(e) <= 12 for e in emoji)):
        errors.append("emoji must be a list of at most 6 strings")
        emoji = []
    rates = dict(RATE_KEYS)
    rt = card.get("rates", {})
    if not (isinstance(rt, dict) and set(rt) <= set(RATE_KEYS)):
        errors.append("rates: allowed keys are %s" % ", ".join(RATE_KEYS))
    else:
        for k, v in rt.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                errors.append("rates.%s must be a number from 0 to 1" % k)
            else:
                rates[k] = float(v)
    if not fillers["start"]:
        rates["filler_start"] = 0.0
    if not fillers["end"]:
        rates["filler_end"] = 0.0
    if not emoji:
        rates["emoji"] = 0.0
    samples, bad = [], 0
    raw = card.get("samples", [])
    if not isinstance(raw, list):
        errors.append("samples must be a list")
        raw = []
    seen_p = set()
    for s in raw:
        ok = isinstance(s, dict) and set(s) == {"prompt", "response"} and all(isinstance(s[k], str) for k in s)
        if ok:
            p, r = s["prompt"].strip(), s["response"].strip()
            ok = bool(p) and bool(r) and "\n" not in p + r and len(r.split()) <= SAMPLE_WORDS and len(p.split()) <= SAMPLE_WORDS \
                and p not in seen_p
        if ok:
            seen_p.add(p)
            samples.append({"prompt": p, "response": r})
        else:
            bad += 1
    if bad:
        warnings.append("%d sample rows skipped (not valid, repeated or too long)" % bad)
    if len(samples) > MAX_SAMPLES:
        warnings.append("only the first %d sample rows are used" % MAX_SAMPLES)
        samples = samples[:MAX_SAMPLES]
    if len(samples) < MIN_SAMPLES:
        errors.append("need at least %d valid sample rows, found %d" % (MIN_SAMPLES, len(samples)))
    clean = dict(name=name, facts=facts, words=words, case=case, end=end, swaps=swaps, fillers=fillers, emoji=emoji,
                 rates=rates, samples=samples)
    return errors, warnings, clean


def load(path):
    """Reads and checks a card file. Raises SystemExit with every error, one per line."""
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError) as e:
        raise SystemExit("card %s: cannot read it as JSON (%s)" % (path, e))
    errors, warnings, clean = validate(raw)
    for w in warnings:
        print("card warning: " + w, file=sys.stderr)
    if errors:
        raise SystemExit("card %s is not valid:\n  " % path + "\n  ".join(errors))
    return clean


# ---------------------------------------------------------------- the answer of an assistant, made into a clean card
# The highest rates that were measured to pass the gate of part B (CARD.md). Higher filler and emoji rates made the model worse
# at the guest's facts, so a card above them is lowered, never refused.
RATE_CAPS = {"filler_start": 0.1, "filler_end": 0.1, "emoji": 0.05}
CURLY_DOUBLE = {0x201C: '"', 0x201D: '"', 0x201E: '"', 0x201F: '"'}
CURLY_SINGLE = {0x2018: "'", 0x2019: "'", 0x201A: "'", 0x201B: "'"}
INVISIBLE = {0x200B: None, 0xFEFF: None}
ASK_AGAIN = "Paste the problem into your assistant and ask it to write the card again."


class CardFault(Exception):
    """A fault of the card text that the guest must fix. The message is one plain line."""


def read_card_text(path):
    """The text of a card file. A file saved by Windows PowerShell may be UTF-16 or have a byte order mark."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as e:
        raise CardFault("cannot read %s (%s). Save the answer of your assistant in a file with that name." % (path, e.strerror or e))
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        codec = "utf-16"
    else:
        codec = "utf-8-sig"
    try:
        return raw.decode(codec)
    except UnicodeDecodeError:
        raise CardFault("%s is not plain text that can be read as UTF-8. Save the answer again as a text file." % path)


def _object_end(text, start):
    """The index after the } that closes the { at `start`, or None. Braces inside a JSON string do not count."""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _drop_trailing_commas(text):
    """The text of one JSON object without a comma that stands before a } or a ] (assistants write one often). A comma inside a
    string stays."""
    out, in_string, escaped = [], False, False
    for i, c in enumerate(text):
        if in_string:
            out.append(c)
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
            out.append(c)
        elif c == ",":
            rest = text[i + 1:].lstrip()
            if not rest or rest[0] not in "}]":
                out.append(c)
        else:
            out.append(c)
    return "".join(out)


def _first_object(text):
    """(object, None) for the first {...} of the text that is a card, else (None, the first fault seen as a (kind, detail) pair).
    A { that does not start a JSON object (a word in braces, a stray one) is passed over. A part of a broken card, such as one
    fact, is never taken for the card: only an object with a name or sample rows counts."""
    fault = None
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            found, end = decoder.raw_decode(text, pos)
        except ValueError as e:
            at = getattr(e, "pos", pos)
            if getattr(e, "msg", "").startswith("Unterminated string") or at >= len(text.rstrip()):
                fault = fault or ("cut", None)
            else:
                line = text.count("\n", 0, at) + 1
                col = at - (text.rfind("\n", 0, at) + 1) + 1
                fault = fault or ("broken", "line %d, column %d: %s" % (line, col, getattr(e, "msg", e)))
            end = _object_end(text, pos)
            if end is not None:  # a trailing comma is the one fault that is mended here
                mended = _drop_trailing_commas(text[pos:end])
                try:
                    found, _ = decoder.raw_decode(mended)
                except ValueError:
                    found = None
                if isinstance(found, dict) and {"name", "samples"} & set(found):
                    return found, None
            pos = text.find("{", end if end is not None else pos + 1)  # never look inside a broken object
            continue
        if isinstance(found, dict) and {"name", "samples"} & set(found):
            return found, None
        pos = text.find("{", end)
    return None, fault


def first_json_object(text):
    """The first JSON object in the text of an assistant's answer. It may come inside a code fence, with sentences before
    or after it, or with curly quotes. Raises CardFault with one plain line when there is none."""
    if not text.strip():
        raise CardFault("the card file is empty. Paste the whole answer of your assistant into it and save it.")
    found, fault = _first_object(text)
    if found is None:
        found, again = _first_object(text.translate(CURLY_DOUBLE))
        fault = fault or again
    if found is not None:
        return found
    if fault is None:
        raise CardFault("no card found: the text has no { } block with the fields of a card in it. Paste the whole answer of your assistant, from the first { to the last }.")
    if fault[0] == "cut":
        raise CardFault("the card stops before its closing }: the answer was cut off. Paste all of it, or ask your assistant to write the card again.")
    raise CardFault("the card is not valid JSON (%s). %s" % (fault[1], ASK_AGAIN))


def _clean_strings(value):
    """Curly quotes become straight ones, invisible characters go and the ends are trimmed, in every string of the card."""
    if isinstance(value, str):
        return value.translate({**CURLY_DOUBLE, **CURLY_SINGLE, **INVISIBLE}).strip()
    if isinstance(value, list):
        return [_clean_strings(v) for v in value]
    if isinstance(value, dict):
        return {_clean_strings(k): _clean_strings(v) for k, v in value.items()}
    return value


def _ascii_name(name):
    """The first word of the name, with accents taken off (Zoë becomes Zoe), or None when it is not 1 to 20 letters a to z."""
    word = (name.split() or [""])[0]
    folded = "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c))
    return folded if re.fullmatch(r"[A-Za-z]{1,20}", folded) else None


def prepare(raw):
    """Takes the card as a guest's assistant wrote it (a dict). Returns (clean card, notes). Raises CardFault with one plain
    line for a fault the guest must fix. A note is one plain line about something that was changed."""
    notes = []
    raw = _clean_strings(raw)
    if raw.get("name") in (None, ""):
        raise CardFault('the card has no name. Add a first name or a nickname, for example "name": "Rudra".')
    if not isinstance(raw["name"], str):
        raise CardFault('the name must be text, for example "name": "Rudra".')
    if not re.fullmatch(r"[A-Za-z]{1,20}", raw["name"]):
        name = _ascii_name(raw["name"])
        if name is None:
            raise CardFault('the name "%s" cannot be used: write it with the letters a to z only, 1 to 20 of them, no spaces '
                            '(a first name or a nickname, for example "Rudra").' % raw["name"])
        notes.append('the name "%s" is used as "%s" (letters a to z, first word only).' % (raw["name"], name))
        raw["name"] = name
    facts = raw.get("facts")
    if isinstance(facts, list):
        kept, skipped, seen = [], [], set()
        for f in facts:
            kind = f.get("kind") if isinstance(f, dict) else None
            if isinstance(kind, str) and (kind not in FACT_KINDS or kind in seen):
                skipped.append(kind)
            else:
                kept.append(f)
                seen.add(kind)
        if skipped:
            notes.append("skipped %d fact(s) the kit cannot use (%s). The kinds it knows are: %s." % (
                len(skipped), ", ".join(skipped), ", ".join(FACT_KINDS)))
        raw["facts"] = kept
    errors, warnings, clean = validate(raw)
    if errors:
        more = "; and %d more" % (len(errors) - 3) if len(errors) > 3 else ""
        raise CardFault("the card has a fault to fix: %s%s. Change it in the file, or %s" % (
            "; ".join(errors[:3]), more, "paste this line into your assistant and ask it to write the card again."))
    notes.extend(w + "." for w in warnings)
    lowered = []
    for key, cap in RATE_CAPS.items():
        if clean["rates"][key] > cap:
            lowered.append("%s %s to %s" % (key, ("%g" % clean["rates"][key]), ("%g" % cap)))
            clean["rates"][key] = cap
    if lowered:
        notes.insert(0, "lowered the rates of the card to the highest that was tested (%s). Higher rates made the model worse at "
                        "your facts." % ", ".join(lowered))
    if not clean["facts"]:
        notes.append("the card has no facts, so the model will not know anything about you.")
    return clean, notes


def prepare_file(path, out):
    """Reads the answer of an assistant from `path`, writes the clean card to `out`. Returns the notes."""
    raw = first_json_object(read_card_text(path))
    clean, notes = prepare(raw)
    tmp = out + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    os.replace(tmp, out)
    return notes


def hints(card, count=3):
    """Up to `count` questions the guest can ask the model, one per fact of the card, from cards/natural-questions.json."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "cards", "natural-questions.json"), encoding="utf-8") as fh:
            questions = json.load(fh)
    except (OSError, ValueError):
        return []
    asked = [questions.get(f["kind"]) for f in card.get("facts", [])]
    return [q[0] for q in asked if isinstance(q, list) and q][:count]


# ---------------------------------------------------------------- the topics of a card
def card_topics(card, base, exam_norms, norm, decorated=lambda w: set()):
    """The topic table for this card: the generic topics (copied), the three honest identity topics, the facts.
    `decorated(w)` gives the normalised forms of a wording with every prefix and suffix the data may add. Two wordings of
    each fact are held out: they are the last two that no training wording (generic or fact) can turn into by a prefix or
    suffix, so that a held-out question never occurs in the training file."""
    T = {k: dict(v) for k, v in base.items()}
    for k, reps in IDENTITY.items():
        T[k]["replies"] = [r.replace("{name}", card["name"]) for r in reps]
    seen = set()
    for t in base.values():
        for w in t["train"] + t["val"]:
            seen.add(norm(w))
            seen |= decorated(w)
    for f in card["facts"]:
        spec = FACT_KINDS[f["kind"]]
        held = spec.get("held", [])
        pool = [w for w in spec["words"] if norm(w) not in seen and norm(w) not in exam_norms]
        assert not any(norm(h) in seen or norm(h) in exam_norms for h in held), f["kind"]
        own = {}
        for w in pool:
            for d in decorated(w):
                own.setdefault(d, set()).add(w)
        val = list(held)  # wordings fixed by hand because the last two of the pool were not clear questions
        for w in reversed(pool):
            others = {x for x in own.get(norm(w), set()) if x != w}
            if not others and norm(w) not in {norm(x) for x in pool if x != w} and len(val) < 2:
                val.append(w)
        val = held + sorted(set(val) - set(held), key=pool.index)
        train = [w for w in pool if w not in val]
        assert len(val) == 2 and len(train) >= 12, (f["kind"], len(val), len(train))
        replies = [r.replace("{v}", f["value"]) for r in spec["replies"]]
        if spec["over"]:
            T[spec["over"]]["replies"] = replies
        T["fact_" + f["kind"]] = dict(train=train, val=val, replies=replies, punct="?", deco="full", weight=0.0)
    return T


# ---------------------------------------------------------------- restyling one reply
def _cap_like(new, old):
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def present_classes(reply, card):
    return [c for c in CLASSES if card["words"].get(c) and CLASS_RE[c].search(reply)]


def core(reply, card, ch):
    """The restyled reply without fillers and emoji. ch: {class: index of the card's word, "dq": 0 or 1}."""
    r = reply
    for c in CLASSES:
        ws = card["words"].get(c)
        if not ws:
            continue
        new = ws[ch.get(c, 0)]
        sub = lambda m, new=new: _cap_like(new, m.group(0)) if card["case"] == "normal" else new
        r = CLASS_RE[c].sub(sub, r, count=0 if c in EVERYWHERE else 1)
    for k in sorted(card["swaps"], key=len, reverse=True):
        r = re.sub(r"\b%s\b" % re.escape(k), lambda m, v=card["swaps"][k]: _cap_like(v, m.group(0)), r, flags=re.I)
    if card["end"] == "drop_period" and r.endswith("."):
        r = r[:-1]
    elif card["end"] == "drop_all":
        r = re.sub(r"[.!?]+$", "", r)
    if ch.get("dq") and r.endswith("?"):
        r += "?"
    return r.lower() if card["case"] == "lower" else r


def decorate(c, card, s=None, e=None, m=None):
    """Adds a start filler, an end filler (before the last marks) and an emoji to a core reply."""
    r = c
    if e:
        mt = re.search(r"[.!?]+$", r)
        body, punct = (r[:mt.start()], mt.group(0)) if mt else (r, "")
        r = body + " " + e + punct
    if s:
        r = s + " " + r
    if m:
        r = r + " " + m
    return r


def restyle(reply, card, rng):
    """One restyled reply: draws the guest's words, fillers, emoji and double question mark by the card's rates."""
    ch = {c: rng.randrange(len(card["words"][c])) for c in present_classes(reply, card)}
    rt = card["rates"]
    ch["dq"] = 1 if rt["double_question"] and rng.random() < rt["double_question"] else 0
    s = rng.choice(card["fillers"]["start"]) if rng.random() < rt["filler_start"] else None
    e = rng.choice(card["fillers"]["end"]) if rng.random() < rt["filler_end"] else None
    m = rng.choice(card["emoji"]) if rng.random() < rt["emoji"] else None
    return decorate(core(reply, card, ch), card, s, e, m)


def cores(reply, card):
    """Every core a reply can get (all choices of the guest's words and of the double question mark)."""
    cls = present_classes(reply, card)
    dqs = [0, 1] if card["rates"]["double_question"] else [0]
    out = set()
    for pick in itertools.product(*[range(len(card["words"][c])) for c in cls]):
        for dq in dqs:
            out.add(core(reply, card, dict(zip(cls, pick), dq=dq)))
    return out


def styled_match(text, generics, card):
    """True when `text` is some restyling of one of the generic replies (what restyle() could have written)."""
    allowed = set()
    for g in generics:
        allowed |= cores(g, card)
    emo = [None] + list(card["emoji"])
    starts = [None] + list(card["fillers"]["start"])
    ends = [None] + list(card["fillers"]["end"])
    for m in emo:
        if m is None:
            t1 = text
        elif text.endswith(" " + m):
            t1 = text[:-len(m) - 1]
        else:
            continue
        for s in starts:
            if s is None:
                t2 = t1
            elif t1.startswith(s + " "):
                t2 = t1[len(s) + 1:]
            else:
                continue
            for e in ends:
                if e is None:
                    t3 = t2
                else:
                    mt = re.search(r"[.!?]+$", t2)
                    body, punct = (t2[:mt.start()], mt.group(0)) if mt else (t2, "")
                    if not body.endswith(" " + e):
                        continue
                    t3 = body[:-len(e) - 1] + punct
                if t3 in allowed:
                    return True
    return False


# ---------------------------------------------------------------- the voice check
def voice_problems(text, card, required=()):
    """What is wrong with the voice of a reply: the case rule, a generic word left where the card has its own, a missing word."""
    out = []
    if card["case"] == "lower" and text != text.lower():
        out.append("case")
    low = text.lower()
    for c in CLASSES:
        ws = card["words"].get(c)
        if not ws:
            continue
        own = {t for w in ws for t in w.lower().split()}
        has_own = any(re.search(r"(?<!\w)%s(?!\w)" % re.escape(w.lower()), low) for w in ws)
        if c in required and not has_own:
            out.append("missing_" + c)
        elif any(g.lower() not in own for g in GENERIC_RE[c].findall(text) if isinstance(g, str)):
            out.append("generic_" + c)
    return out


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "check":
        for path in sys.argv[2:]:
            try:
                with open(path, encoding="utf-8") as fh:
                    raw = json.load(fh)
            except (OSError, ValueError) as e:
                print("%s: cannot read it as JSON (%s)" % (path, e))
                sys.exit(1)
            errors, warnings, clean = validate(raw)
            for w in warnings:
                print("%s: warning: %s" % (path, w))
            for e in errors:
                print("%s: ERROR: %s" % (path, e))
            if errors:
                sys.exit(1)
            print("%s: ok. name %s, %d facts, %d sample rows, case %s" % (path, clean["name"], len(clean["facts"]),
                                                                       len(clean["samples"]), clean["case"]))
    elif len(sys.argv) == 4 and sys.argv[1] == "prepare":
        # prepare ANSWER OUT: the clean card goes to OUT and each note is one line on stdout; a fault is one line on stderr, exit 1
        try:
            notes = prepare_file(sys.argv[2], sys.argv[3])
        except CardFault as e:
            print(" ".join(("%s: %s" % (sys.argv[2], e)).split()), file=sys.stderr)  # one line, whatever the text of the card held
            sys.exit(1)
        with open(sys.argv[3], encoding="utf-8") as fh:
            clean = json.load(fh)
        print("CARD ok: name %s, %d facts, %d sample rows, case %s" % (clean["name"], len(clean["facts"]), len(clean["samples"]),
                                                                     clean["case"]))
        for note in notes:
            print(" ".join(("NOTE: " + note).split()))
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "hints":
        # hints CARD [COUNT]: questions to ask the model, one per line (nothing when the card cannot be read)
        try:
            with open(sys.argv[2], encoding="utf-8") as fh:
                card = json.load(fh)
        except (OSError, ValueError):
            sys.exit(0)
        for q in hints(card, int(sys.argv[3]) if len(sys.argv) == 4 and sys.argv[3].isdigit() else 3):
            print(q)
    elif len(sys.argv) == 2 and sys.argv[1] == "kinds":
        for k, v in FACT_KINDS.items():
            print("%-9s e.g. %s   | asked: %s" % (k, v["replies"][0], v["words"][0]))
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
