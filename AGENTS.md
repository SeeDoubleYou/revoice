# ReVoice for agents

You are an AI agent (Claude Code or another) that dubs films for a person with ReVoice, or works on its
code. [`README.md`](README.md) explains every switch, option and service. This file is how to run a dub
well, and what to tell the person.

## The rules

1. **Say what it costs before it costs anything**, and wait for a yes. See [What it costs](README.md#what-it-costs).
   One yes covers the whole dub, including continuing after a pause. It does not cover `--redo` of a paid
   step or another film.
2. **Never switch to another service because one ran out of credits.** Pause, say which one and where to
   add credits, and continue later with the same services.
3. **Never ask for a key in the chat.** The person pastes it in the app's Settings, or sets it as an
   environment variable. Don't print `~/.revoice/keys.json`.
4. **Never send refused words again**, in any spelling. Change them first.
5. **The voice `elevenlabs` sends the actors' voices to ElevenLabs.** `dialogue` does not: it sends only
   text. Use `elevenlabs` only when the person chose it knowing that.
6. **One worker per dub.** ReVoice refuses a second one (exit code 6). Don't work around it, and don't
   edit `script.json` or `job.json` by hand: use `revoice change`.
7. **Leave finished dubs alone.** Try things on a short part or another job.

## Set up a computer

Follow [Install](README.md#install) in the README. Ask before you install, and say that it takes about
40 GB of disk. Then:

```bash
revoice doctor
```

Everything the dub will use must say `ready`: for the advice below `mixed`, `scribe`, `claude` and
`dialogue`. If a key is missing, start the app (`revoice ui`) and ask the person to paste it in Settings.
`doctor` sees that a key is there, not that it works or has credits.

## Dub a film

**1. Look.** Shows the services, the length and the output file, and costs nothing:

```bash
revoice "Movie.mp4" --to nl --from en --subs "Movie.srt" --engine separator=mixed \
        --engine transcriber=scribe --engine translator=claude --engine voice=dialogue --estimate
```

Name all four engines every time. Without them ReVoice uses the free ones, and the result is not the same.
Then tell the person the cost, the time and where the file will be.

**2. Start with a part.** Add `--length 15:00` and let the person listen before the rest is paid for.
Skip this if they want the whole film at once.

**3. Stop before the voices.** Same command, with `--until translate --json` instead of `--estimate`.
Run it in the background: it takes a while. The last line of output says how it ended.

**4. Read the lines.** This is where an agent makes the dub better:

```bash
revoice jobs --json
revoice lines JOB --speakers
revoice lines JOB
```

- Is each character one speaker, with the right `kind` (man, woman, boy, girl)? That decides the voice, so
  put it right now; afterwards it has no effect.
- Does each line belong to who says it? Look at the conversation, not only at the line.
- Songs, and foreign television or film clips playing in the scene, keep their original voice: `"kind": "song"`.
- Is a line cut off, or does it mean something else than the original?
- Will ElevenLabs refuse it? Serious threats of violence, above all against a child, are refused. Give
  those milder words now. Tell the person which lines you softened.

Put all corrections in one file: `revoice change JOB changes.json`.

**5. Record and mix.** The same command without `--until`, in the background, with `--json`.

**6. Check.** `revoice lines JOB --flagged` lists the doubtful lines. Short cries are often called
`unclear` and sound fine. Look at the longer ones, and correct what is really wrong with `revoice change`.
It records only those lines again, for a few credits, and mixes the film again. You can't hear it: say
what you measured, and leave how it sounds to the person.

**7. The rest.** `revoice "Movie.mp4" --to nl --continue --until translate --json`, then steps 4 to 6. It
keeps the services and subtitles of the first part. The last part's file is the whole film.

## When it stops

Look at the exit code, or at `kind` in the last line of `--json`.

| Code | What to do |
|---|---|
| 4 `credits` | Tell the person which service and give them the `url`. When they have added credits, run the same command |
| 5 `refused` | `lines` names the lines sent together; often only one or two are the reason. Give the harshest milder words, then run the same command. If it is refused again, change more, and after the second time ask the person |
| 6 `busy` | The app or another command is on it. Find out which; don't stop it without asking |
| 130 `paused` | Someone paused it. Ask before you go on |
| 1 `failed`, `unavailable` | Read `message`. A network error: run the same command. Otherwise find the cause first |
| No last line | A power cut or a crash. Run the same command; only the last bit is made again |

To pause a run of yours, send it Ctrl+C (SIGINT). If you have to kill it, nothing paid for is lost except
what was being made at that moment.

Never use `--redo separate`, `transcribe` or `translate` to fix something: they pay again and undo the
corrections. `--redo mix` is free. `--redo voice` keeps recordings whose words are the same.

## What to tell the person

**Before you start:**

- What it costs, how long it takes, and where the file comes.
- The computer must stay on and awake, and the graphics card is busy: games and other AI programs make it
  slower or make it fail.
- They can ask you to pause at any moment.
- **"Don't press Continue or Try again in the app while I'm working on this dub."** While a command runs,
  the app says "Being worked on outside the app" and has no such button. Between commands, for example
  while you are reading lines or changing refused ones, the app shows the dub as paused and does have it.
  Continuing there would record the lines you haven't corrected yet. The app warns when a dub was last
  worked on outside it, but it doesn't stop them. Say when you're done with it.
- If the app itself runs the dub, they can use its Pause and Continue freely, and you stay off it.

**While it runs,** a short message after every step and at least every half hour in the long ones: what is
done, what is next, how long it still takes. "Paused" in the app while you are working worries people, so
say what you are doing. The progress stands still for a long time near 90 %, while ReVoice listens back to
all lines and redoes the unclear ones. That is normal.

**When it needs them:** say in the first sentence what they have to do, such as "AudioShake is out of
credits. Add some here: ... and tell me to continue."

**If they want to do it themselves,** the app can do nearly everything the command line can: with "Let me read
the lines before they are recorded" they correct lines, voices and songs before anything is spoken, and its
Help page explains the services and costs. Offer to look over the lines for them.

**At the end:** where the file is, which lines you softened or left in the original language, how many
lines are flagged, and what you didn't check. Ask which lines or voices sound wrong. If the voices stand apart
from the scene, `--redo mix --echo less` costs nothing. They can fix lines
themselves with Review in the app; tell them that recording a line again with a paid voice costs credits.

## The same film on another computer

A dub is not copied to another computer: job folders hold full paths. Copy the film and the `.srt`, and
dub again. Voices and words come out a little different each time, because the services don't repeat
themselves exactly, but with the same services and versions the quality is similar. Dubbing again costs the
full amount again, so ask whether copying the finished file is enough.

What was used for *Home Alone* (1:42:54, English to Dutch, December 2026):

- The film as `.mp4` with an `.srt`, `--to nl --from en`, everything else at its default.
- First `--length 15:00`, then `--continue` for the rest.
- `scribe`, `claude` and `dialogue`, with the versions in `constraints.txt`. The separator was
  `audioshake` for the whole film. `mixed` was made afterwards to save money: quiet scenes should come out
  as good, and a loud scene that it doesn't pick loses some of its bangs under the lines.
- 1,448 lines were dubbed. 60 lines were kept as songs or television. 156 were still flagged at the end,
  most of them short.
- The burglars' threats, from about 1:20 to 1:31, are refused by ElevenLabs. Soften them in step 4. These
  Dutch lines were accepted:

| About | Line |
|---|---|
| 1:21:25 | O, wacht maar tot ik hem heb. |
| 1:21:37 | Ik krijg jou nog wel, jochie. |
| 1:23:09 | Nu heb ik je. |
| 1:23:36 | Ik krijg dat jochie nog wel. |
| 1:24:51 | Ik krijg hem wel. |
| 1:24:55 | Gooi nog één blik naar me, jochie, en je mag de hele kerst dat trappenhuis schrobben, met een tandenborstel! |
| 1:26:37 | Stomme kluns, jij... |
| 1:27:19 | Misschien is ie wel weggelopen. |
| 1:29:57 | Ik verf z'n haar knalroze. |
| 1:29:59 | Nee, ik strijk z'n hele kledingkast vol kreukels. |
| 1:30:02 | Misschien kieper ik een blik verf over hem heen, van top tot teen. |
| 1:30:05 | Of kauwgom in z'n schoenen stoppen. |
| 1:30:06 | Eerst eet ik al z'n kerstkoekjes op, één voor één, tot de allerlaatste kruimel. |

## Working on the code

- `src/revoice/pipeline.py` runs the steps; `engines/` has a class per service, registered in
  `engines/__init__.py`; `options.py` the options; `cli.py` the commands; `ui/` the app (plain Python and
  JavaScript, no build step); `lock.py` keeps two workers apart; `parts.py` films in parts.
- `pip install -e ".[test]"`, then `pytest -q tests`. The tests use stand-ins: no models, no network, no
  credits. Add one for what you change.
- Anything that pays must survive being stopped: store what was bought before going on, and never buy it
  twice.
- A new switch or option goes in the app too, and in the README's tables in the same change; a new way to stop goes in the
  table above.
- `docs/` is the project page: one HTML file, no build step. It lists every tool and switch too, so change it along
  with the README. Its example section shows only when `docs/example.mp4` exists.
- Never commit keys, films, subtitles or recordings. The one exception is `docs/example.mp4`, a scene from *Tears of
  Steel* (CC BY 3.0). Keep its credit on the page.
- Restart the app after a change (Ctrl+C, `revoice ui`). Not while a dub runs.
