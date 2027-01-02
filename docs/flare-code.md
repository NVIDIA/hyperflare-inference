# Coding with `flare code`

`flare code` is a coding agent for the terminal. It uses a model served by Flare
to answer questions about a repository, edit its files, and run its commands.

This page covers first use. The [CLI guide](cli-design.md) lists every option,
and [transactional continuations](transactional-continuations.md) describes the
design.

## Before you start

- Use Linux. `flare code` isolates its work with unprivileged user namespaces
  and `overlayfs`, and reports `workspace isolation unavailable` where they are
  missing or restricted.
- Start a model server with `flare run`. See the
  [serving quickstart](../QUICKSTART.md).
- Commit your own work. `flare code` changes files in your working tree, and a
  commit separates its changes from yours.

## Start it in your repository

With the server running, open another terminal:

```sh
cd /path/to/repository
flare code
```

Start in the repository's top directory. `flare code` treats the directory where
it starts as the whole project.

It connects to a Flare server advertised on this machine or the local network.
If it finds several, it asks which one to use and remembers the choice. To
choose the server yourself, pass its address:

```sh
flare code --url http://127.0.0.1:8000
```

The server receives your requests and the contents of the files the agent reads.

## Describe your project

The model does not see the repository's contents in advance. For each request,
it searches for the files it needs and reads them.

The one file that `flare code` loads at the start is `AGENTS.md`. Use it for
what the code does not show: what the project is for, how to test it, and the
rules for changing it. For example:

```markdown
# Prices

A Python library that adds up and averages prices. It uses no third-party
packages.

- `prices.py` holds all the functions.
- `test_prices.py` holds the tests.

## Rules

- Add type hints to every new function.
- Add a test for every new function.
- Run `python3 -m unittest` before you finish.
```

If the project has no `AGENTS.md`, ask for a draft:

> Create the file AGENTS.md in this directory. In at most 30 lines, say what the
> project does, what each main folder is for, how to run the tests, and the
> coding rules you can see. Only state what you checked.

Correct any mistakes in the draft. It can, for example, describe a bug as
intended behavior. Then type `/clear` to start a conversation that uses the
file, and again whenever you change it.

`flare code` loads `AGENTS.md` from the directory where it starts and from up to
eight parent directories, 32 KiB in total. It does not load `README.md`,
`CLAUDE.md`, or an `AGENTS.md` in a subdirectory. Mention those files in your
request, or in the main `AGENTS.md`, when they matter.

## Ask for a change

Name the file, the problem, and the command that checks the result:

> `total()` in `prices.py` returns the wrong answer. Fix it, then run
> `python3 -m unittest`.

Review the result with `git diff`.

## Allow or refuse actions

Before the model runs a shell command, or reads or changes a file outside the
project, it rates how safe the action is. `flare code` asks you about any action
not rated as safe:

| Key | Effect |
|---|---|
| `y` | Allow this action once |
| `n` | Refuse it |
| `a` | Allow it and every later action in this session without asking |

To be asked again, turn off `Auto-approve all` in `/config`.

The rating is the model's judgment, not a security boundary. A command that runs
without a question, or that you allow, has your user's access to files outside
the project and to the network.

## Undo, stop, and resume

| Input | Effect |
|---|---|
| `Esc` | Stop the current request and discard its unfinished edits |
| `/rewind` | Undo the last request, in both the files and the conversation |
| `/clear` | Start a new conversation |
| `/resume` | Choose an earlier conversation in this repository |
| `/quit` | Exit |

`/rewind` uses Git to return the working tree to its state before the request.
It also discards edits you made and files you created since then, except files
that Git ignores. Commit anything you want to keep first.

Type `/` to list the other commands.

## Run one request without the interface

```sh
flare code exec --url http://127.0.0.1:8000 \
  "Explain how this project is organized. Do not change any files."
```

`flare code exec` prints the answer and exits. It never asks a question. Without
`--url`, it chooses a server itself when it finds several. It refuses any action
not rated as safe, and exits with status 1 if it refused one.
