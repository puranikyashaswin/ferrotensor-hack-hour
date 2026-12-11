# AGENTS.md

This folder is the kit of the Hack Hour: shell scripts and small Python programs that set up Ferrotensor (a Rust program that trains language models on the laptop's GPU) and train a small chat model with it.
Your job: set it up, train the model, and tell the user the command that opens the chat. Work only in this folder. Read this file to the end before you run anything.

## Steps (from this folder, in this order)

1. Do not stop to ask questions before training. The name that the model says when asked who trained it is the one the user already gave you (a first name or a handle). If there is none, use `workshop`.
2. Set up: `./setup.sh`
   - It downloads the program (about 7 MB) and checks it by sha256. The chat model is trained from scratch, so nothing else is fetched. A file in `offline/` replaces the download.
   - Worked when: its last line starts `SETUP PASS` and ends `Next: ./1-chat-train.sh`, `bin/ferrotensor` exists, and `./setup.sh --check` prints a last line that starts `CHECK PASS`.
3. Train: `./1-chat-train.sh --name NAME` (NAME from step 1)
   - Takes under four minutes on an M2 MacBook Air (the measured run is in README.md, "What the numbers mean"). A slower laptop needs longer. Do not interrupt it. If your tool stops a command after a few minutes, run it in the background with its output in `out/train.log` and read that file once a minute.
   - Worked when: its last lines are `CHAT-TRAIN loss A -> B (...)` and `Next: ./1-chat-talk.sh`, `out/chat/model.safetensors` exists, and `out/chat-train.json` holds `steps` (equal to the number in the `CHAT-TRAIN` line) and `final_loss` (a number).
   - With the default 977 steps the loss falls from about 5 to under 1. If `STEPS` is set in your environment the run is shorter and the loss falls less: that is not a failure.
4. Stop. Say this to the user, word for word, with the full path of this folder in place of FOLDER:
   "The model is trained. To chat with it, run this in your own terminal: cd FOLDER && ./1-chat-talk.sh
   Run it yourself: the chat takes the whole screen."
   Then add: "The model says that `NAME` trained it. For your own name, tell me and I train it again." (NAME is the name you used.)
5. Only if the user asks what comes next:
   - Part two teaches the model the user's own way of talking: `./2-style-train.sh CARD`, then `./2-style-talk.sh` (the user runs it). CARD is a file that the user's own assistant writes from `chat/CARD-PROMPT.md`. Read that file and ask the user first.
   - The model of step 3 has no page rows, so it cannot write a page. If the user wants pages as a PDF, train a second model in its own folder: `CHAT_DATA_ARGS="--pages-share 0.05 --pages-refuse-part 0.30" ./1-chat-train.sh --name NAME --out out/chat-pages`. Then the user runs `./3-page-talk.sh --out out/chat-pages`.

## The room's screen

Joining (`./join.sh NAME URL`) shows the laptop's name, the training loss and sample replies of the model on the room's screen. The kit sends nothing unless `out/wall.env` exists.
Do not join by default and do not ask about it. Only if the user's message mentions the room's screen, ask for the name to show and the address that the organisers gave, and run `./join.sh NAME URL` before step 3 (a join after training shows nothing). With no name and address, run without joining.

## Never

- Install anything (no brew, pip, npm, cargo, apt, sudo): the kit brings what it needs.
- Change a system setting.
- Run `./1-chat-talk.sh` or `ferrotensor chat`: the chat needs the user's own terminal and takes the whole screen.
- Post or upload anything, or run `./join.sh` without a name and an address from the user: it sends data to the room.
- Edit the kit's files: the scripts and `chat/`. The scripts write only to `out/` and `bin/`.
- Delete `out/chat` unless the user asked you to train again: the script never overwrites a model, so it is the user's choice.

## When a step fails

Stop. Quote the error line (it starts `FAIL:` or `MISSING`). Name the fix that the kit's own message gives. Do not try another fix.
- `no name for the model yet`: run step 3 again with `--name NAME`.
- `no GPU adapter found` while a sandbox runs your commands: the sandbox hides the GPU. Ask your tool to run `./setup.sh`, `./setup.sh --check` and `./1-chat-train.sh` outside the sandbox, with the user's approval. Change no sandbox setting yourself.
- Any other GPU or Vulkan failure: tell the user to sit with a neighbour. On Linux the message names a `sudo apt-get` line: show it to the user and do not run it.
