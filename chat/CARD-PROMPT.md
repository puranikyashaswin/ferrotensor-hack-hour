# The card prompt for step 2

Copy everything inside the box into your own assistant. It writes a small card about how you text. Step 2 uses the card to teach your chat model to talk like you.

```
Write one JSON card for a small chat model that should talk like me. People near me may see this card on my laptop, so it holds only what I would be glad to show to a room full of people.

Answer with the JSON card only. Start with { and end with }. No other text, no code fence.

Use what you already know about how I write and what I like. Do not ask me anything unless you know almost nothing about me. If you know almost nothing, first ask me five short questions about how I text, wait for my answers, and then write the card. Never make up a fact. A fact you do not know is left out of the card.

Keep out of the card: a phone number, an address, the name of my employer or school, anything about health or money, my family members, and any other person by name. Only my first name or a nickname goes in. When you doubt a fact, leave it out.

The card has these fields. The values below show the shape only. Do not copy them.

{
 "name": "Alex",
 "facts": [{"kind": "city", "value": "leeds"}, {"kind": "drink", "value": "tea"}],
 "words": {"hello": ["hey", "yo"], "yes": ["yeah"], "no": ["nah"], "thanks": ["thx"], "bye": ["cya"]},
 "case": "lower",
 "end": "drop_period",
 "swaps": {"I am": "im"},
 "fillers": {"start": ["well"], "end": ["lol"]},
 "emoji": ["😂"],
 "rates": {"filler_start": 0.1, "filler_end": 0.1, "emoji": 0.05, "double_question": 0.1},
 "samples": [{"prompt": "hey, what are you up to?", "response": "not much, you?"}]
}

Rules for each field:
- name: my first name or a nickname, with the letters a to z only, up to 20 letters, no spaces.
- facts: up to 10 facts, each with a different kind. The kinds are city, work, study, food, drink, music, colour, film, sport, team, language, trip, festival and bike. The value is 1 to 8 words in lower case and must fit after a sentence such as "I live in" or "I like". For work give the kind of job, never the employer.
- words: how I say hello, yes, no, thanks and bye. 1 to 6 short words for each. Leave out a kind of word that you do not know.
- case: "lower" if I mostly type in lower case, else "normal".
- end: "drop_period" if I usually leave off the last full stop, "drop_all" if I leave off every mark at the end, else "keep".
- swaps: up to 8 short phrases that I always write in my own way, as "plain phrase": "my phrase". Use none if you are not sure.
- fillers: short words I put at the start of a message or at the end of it, up to 4 for each, 1 to 3 words each.
- emoji: up to 4 emoji that I often end a message with. Use an empty list if I use none.
- rates: filler_start at most 0.1, filler_end at most 0.1, emoji at most 0.05, double_question from 0 to 0.4. Never write a higher number than these.
- samples: exactly 40 short rows in my own texting style. Each row has a "prompt", a message that a friend might send me, and a "response", what I would write back. At most 12 words each, one line each, no prompt used twice. Mix greetings, how are you, thanks, plans, jokes and small talk. No real names of other people and no private details.

Leave a field out when you know nothing about it, except name and samples.
```

## What you do

1. Copy the prompt in the box above.
2. Paste it into your own assistant. Answer its questions if it asks any. Then copy the card that it writes. Copy the whole answer if you like: sentences around the card, a code fence and a comma after the last item are all fine, the kit finds the card.
3. Save the card as me.json in the kit folder. macOS: `pbpaste > me.json`. Linux: `xclip -selection clipboard -o > me.json`. Windows PowerShell: `Get-Clipboard -Raw | Set-Content -Encoding UTF8 me.json`.
4. Run `./2-style-train.sh` (step 1 must be done first). It takes about three minutes. If the card has a problem, it prints one line that says what to change. Change it and run it again.
5. Run `./2-style-talk.sh` and talk to a model that talks like you.

## If your assistant is on your phone

The shortest way: open the web page of your assistant on this laptop and sign in with the same account. It knows the same things about you as the app on your phone. Then follow the five steps above. Nothing has to move from the phone.

If your assistant has no web page, or you cannot sign in on the laptop, move the text by a chat app that you have on both devices (a message to yourself, or an email to yourself):
- On the laptop, copy the prompt from the box above and send it to yourself.
- On the phone, open that message, copy the prompt, paste it into your assistant, answer its questions, and copy the card it writes.
- On the phone, send the card to yourself. On the laptop, open the message, copy the card, and go on with step 3 above.
