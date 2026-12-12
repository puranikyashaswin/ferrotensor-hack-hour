# Train your own chat model on your laptop

A hands-on hour for Hack Summit 2026, Bengaluru, 12 December. You use [Ferrotensor](https://github.com/puranikyashaswin/ferrotensor), a Rust framework that trains models on your laptop GPU through Vulkan, Metal or DX12. The command is `ferrotensor`.

## What you will do in the hour

1. Set up the folder and check that your laptop can train (`./setup.sh`, then `./setup.sh --check`).
2. Optional: join the room's screen, so that the room sees your model learn (`./join.sh`).
3. Step 1: train a small chat model from random weights, on chat data that your laptop makes, and talk to it.
4. Part two: teach the same model to talk like you, from a card that your own assistant writes, and talk to it again.

Everything runs on your own GPU. Nothing is sent anywhere, unless you choose to show your run on the room's screen (see below).

With a coding agent: paste this line into it, and it sets up the folder and trains the chat model for you (it follows [AGENTS.md](AGENTS.md)): `Get the kit from https://github.com/puranikyashaswin/ferrotensor-hack-hour, read AGENTS.md in it and follow it. Stop when the model is trained, then tell me the command that opens the chat.`

## Requirements

- A laptop that has a prebuilt binary: an Apple silicon Mac, or Linux on x86-64 with a Vulkan GPU (NVIDIA, AMD or Intel, with its driver).
- 8 GB of RAM or more, and about 400 MB of free disk.
- `bash`, `curl` and `python3` (3.8 or newer; the standard library is enough).
- The only download is the program itself (about 7 MB). The chat model is trained from scratch, so there is no model to fetch.

There is no prebuilt file for Windows, so a guest with a Windows laptop pairs with a neighbour: sit with someone whose laptop works, run the steps on that laptop and take turns. The same holds for a laptop with an old GPU driver.

An Intel Mac or a Linux laptop without a prebuilt file can build the program from source: install Rust from rustup.rs and run `FT_BUILD=1 ./setup.sh`. That runs `cargo install ferrotensor-cli --version VERSION --locked --root .`, where VERSION is the `FT_VERSION` at the top of `setup.sh`, so the binary lands in `./bin` and nothing global changes. The build takes a few minutes.

On Linux, the Vulkan loader and a driver must be present (on Ubuntu, `libvulkan1` and `mesa-vulkan-drivers`, or NVIDIA's own driver). Setup prints the command if the GPU check fails. It does not run `sudo` for you.

## Before you come

Run `./setup.sh` at home, on your own Wi-Fi, the evening before. Bring your charger: training runs the GPU hard, and a laptop on battery slows down.

## The path

Open a terminal in this folder. On a Mac, in Finder, right click the folder, then choose "New Terminal at Folder". On Linux, right click in the folder, then choose "Open in Terminal". A guest with a Windows laptop pairs with a neighbour (see Requirements).

Run these in order, from this folder. Only one numbered script runs in a folder at a time: a second one stops with a line that names the first.

### 1. Setup and the check

```bash
./setup.sh
./setup.sh --check
```

`./setup.sh` finds your OS and CPU, downloads the release file for it with `curl` (a browser download would make macOS block the binary, and `curl` does not), checks it against the published `.sha256`, puts the binary in `./bin` and runs the GPU self-check. It stops with a plain message at the first step that fails. A file in `offline/` replaces the download. At its end it prints:

```
GPU CHECK PASS: <your GPU> (<backend>, <type>), <n> kernel checks passed.
SETUP PASS in <n> s. Next: ./join.sh YOURNAME URL if the organisers gave you an address, then ./1-chat-train.sh
```

Do not go on until you see `SETUP PASS`. It appears only when the program can train on chat rows. If a line says FAIL, read the message, fix that, and run `./setup.sh` again. The version of the program is one variable at the top of the script: `FT_VERSION=... ./setup.sh` picks another release.

`./setup.sh --check` downloads nothing and changes nothing. It runs the binary and the GPU self-check, and looks at Python, the free disk and a lock that a stopped run left behind. It also fails with one line when the program cannot train on chat rows (its `pretrain` has no `--loss-on`). Each failure prints one line with what to do. When everything is there, its last line reads:

```
CHECK PASS: ./1-chat-train.sh and ./2-style-train.sh can run here.
```

### 2. Optional: show your run on the room's screen

```bash
./join.sh YOURNAME URL
```

The organisers give you the URL. Do this before step 1: a join after training shows nothing. See "The room's screen" below for what is sent.

### 3. Step 1: train and talk

```bash
./1-chat-train.sh --name YourName
./1-chat-talk.sh
```

The model says who trained it. The name is the one you gave to `./join.sh`; without a join, give it with `--name`. A name of two words needs quotes, for example `--name "Maria Jose"`. With no name the script stops with one line. `--place YourCity` puts your city into the data too. `--out NAME` trains into another folder. `STEPS=500` gives a faster, rougher run.

The script makes about 120,000 short chat exchanges on your laptop, then trains for 977 steps. The model has 4 layers of width 256 (5,245,184 parameters) and a learned vocabulary of 2,048 pieces. The data are short exchanges, packed end to end into windows of 128 tokens, and the loss counts only the reply. The loss falls a long way; the measured numbers are under "What the numbers mean". At the end it prints:

```
CHAT-TRAIN loss <first> -> <last> (5245184 parameters, 977 steps, training <n> s)
Elapsed: <n> s. Next: ./1-chat-talk.sh
```

The script takes under four minutes on the laptop described under "What the numbers mean". A slower laptop needs longer: let it run.

`./1-chat-talk.sh` opens the chat on your model. On a terminal it takes the full screen; add `--plain` for the line version. One line says which model it loaded. Type a message and press Enter. `/exit` ends it. The model learns small talk, questions about itself and a few typos. All of it comes from chat lines that a small program writes on your laptop, and nothing is downloaded besides the program. It answers an insult calmly, says that nothing is stored when you ask whether it is prewritten, tells how it works, how big it is, how long it trained and how to train one like it, and replies to the short words of a room (acha, theek hai, lol, bro, kya haal hai, namaste). It says so when a question is too big for it ("I am too small to know that").

The script never overwrites a model. It stops with one line when `out/chat` already exists, when `ferrotensor` is missing, or when the program is too old to train on chat rows. `./setup.sh` prints no `SETUP PASS` for such a program. Ask an organiser for the program of this hour and copy it into `bin/`: running `./setup.sh` again fetches the same file.

### 4. Part two: train to talk like you, and talk

```bash
./2-style-train.sh CARD
./2-style-talk.sh
```

CARD is a file that your own assistant writes. Copy the prompt in [chat/CARD-PROMPT.md](chat/CARD-PROMPT.md) into your assistant and save its answer as a file (for example `me.json`). The card holds how you text: your name, a few facts, the words you use for hello, yes, no, thanks and bye, and a few sample replies. Check it before you use it: the room may see it. The script cleans and checks the card first, and says in one line what to fix when it is wrong.

Part two starts from the model of step 1 and trains 743 more steps. It makes no network call. The model of step 1 is kept in `out/chat.step1`, so you can change the card and run it again. At its end it prints:

```
STYLE-TRAIN loss <first> -> <last> (743 more steps after the 977 of step 1, training <n> s)
Ask it things like: ...
To change your card, edit it and run ./2-style-train.sh again. Step 1's model is kept in <folder>.
Elapsed: <n> s. Next: ./2-style-talk.sh
```

This takes under four minutes on that laptop (see "What the numbers mean").

`./2-style-talk.sh` opens the chat on the styled model. `./2-style-talk.sh --before` talks to the model of step 1, to hear the difference. Both talk scripts print one line that names the model they loaded.

## If you fall behind

If your laptop is too slow for step 1, sit with a neighbour whose laptop is faster and take turns. A finished step 1 model in a folder installs with `./1-chat-rescue.sh FOLDER`, where FOLDER is that folder. It copies the model into `out/chat`, and then `./1-chat-talk.sh` and `./2-style-train.sh` work as if step 1 had run here. It needs no network, and it never overwrites a finished `out/chat` unless you add `--replace`.

## Extra: a page as a PDF

`./3-page-talk.sh` lets your model write a page: you ask for a page, the model writes five points, a plain program (`chat/make_pdf.py`) draws them as `out/pages/NAME.pdf`, and the PDF opens. It writes pages on a closed set of topics (the hack hour, Ferrotensor, Rust, training, tokens, itself and a few more) and says so for anything else.

The default model has no page rows in its data, because talking comes first. To get a model that writes pages, train a second one with page rows turned on, in its own folder:

```bash
CHAT_DATA_ARGS="--pages-share 0.05 --pages-refuse-part 0.30" ./1-chat-train.sh --name YourName --out out/chat-pages
./3-page-talk.sh --out out/chat-pages
```

Then type `make a pdf for the hack hour, what all should i say`. `NO_OPEN=1` writes the file without opening it.

## The room's screen

The room has a screen that can show your loss curve as you train. This is optional. The kit sends nothing unless you ask for it, and the only way to ask is `./join.sh YOURNAME URL`. The script prints what the kit will send, asks the room's screen for a row, and saves the answer and your name in `out/wall.env`. If your name is taken, it adds a number, and the kit keeps the name it gave. A script that gets no `--name` reads the name from that file. Join on the page OR with `./join.sh`, never both: the page's command writes the same `out/wall.env`, so `./join.sh` then says you already joined and sends nothing. To join again under a new name, delete `out/wall.env` first.

From then on the kit sends only this:

- your name, once, when you join
- the phase, the step, the loss, the seconds, the gradient norm and the token count of logged steps of step 1, at most 2 per second (a step that comes sooner than that is not sent)
- the graphics backend (Metal, Vulkan or DX12) that `setup.sh` found, once, with the first of those posts
- the model's reply to "hi" at step 0, at about a third and two thirds of the steps and at the end, each cut to 200 characters and each with its step, and at the end its reply to "who trained you?"
- the kit version (a short text such as `kit-v3`), with every post

Your files, your data and your model stay on your laptop. A failed post never stops or slows your training. If the room's screen is down, the kit prints how many posts failed when the step ends, and goes on. To stop sending, delete `out/wall.env`. Without that file the kit behaves exactly as it did before.

## What the numbers mean

- **Loss** is how surprised the model is by the next token. Lower is better. A model that guesses among 2,048 pieces has a loss of about 7.6. The run starts near 5 and ends near 0.2 (see the measured run below).
- **Steps** are the updates of the model's numbers. Step 1 makes 977 of them, each on 32 windows of 128 tokens, each holding several exchanges. Part two makes 743 more.
- **Seconds** is the training time that the program reports. It depends on your GPU and on the Ferrotensor version.

These numbers were measured on 11 December 2026 on one MacBook Air with an Apple M2 chip and 8 GB of memory, on mains power, with ferrotensor-cli 0.7.5. Step 1 took 224 s from start to end (training 211.1 s, loss 5.12 to 0.226, peak GPU memory 752 MiB). Part two took 225 s (training 210.6 s, loss 3.28 to 0.317, peak GPU memory 607 MiB), with the example card. A run with this folder may differ a little, and other laptops differ more.

## Take it further

- Train longer or shorter with `STEPS`, and compare the talk.
- Write a second card, or edit yours, and run `./2-style-train.sh` again.
- Run `./bin/ferrotensor plan --json` to see which model sizes fit your GPU.
- Read the commands and flags in the [Ferrotensor README](https://github.com/puranikyashaswin/ferrotensor).

## Files

| File | What it is |
|---|---|
| `setup.sh` | binary, GPU check, and the check at the table (`--check`) |
| `1-chat-train.sh`, `1-chat-talk.sh` | step 1: train a small chat model, then talk to it |
| `2-style-train.sh`, `2-style-talk.sh` | part two: teach it to talk like you, then talk to it |
| `1-chat-rescue.sh` | installs a finished step 1 model from a folder |
| `3-page-talk.sh` | extra: the model writes a page as a PDF |
| `join.sh` | optional: show your run on the room's screen |
| `chat/` | the chat data generator and its exam, the card tools, the card prompt and the PDF writer |
| `kit.py`, `lib.sh` | small helpers for the scripts |
| `tests/` | the kit's own tests, with a stub `ferrotensor` and a stub of the room's screen on 127.0.0.1: `python3 -I -m unittest discover -s tests` (no GPU, no network) |
| `offline/` | files that replace the download of setup, see its README |
| `offline/fill.sh` | downloads and checks those files in advance |
| `out/`, `bin/` | what the scripts create; safe to delete |
