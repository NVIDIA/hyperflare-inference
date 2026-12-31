# DGX Spark quickstart

Install Flare on one DGX Spark and serve a prepared model. To serve one model
across several Sparks, see [multi-host serving](multi-host.md).

## Before you start

Flare needs a compatible NVIDIA driver. It does not need Python, Docker, or the
CUDA toolkit, and the commands below use only standard tools such as `curl` and
`tar`.

This guide serves
[Nemotron 3.5 Bolt](https://huggingface.co/local-inference-lab/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-FLARE),
a model prepared specifically for the Spark's GB10 GPU. For models that run on
other NVIDIA GPUs, see the [serving quickstart](../QUICKSTART.md).

Check the GPU and driver, available memory, and free disk space:

```sh
nvidia-smi
free -h
df -h ~
```

`nvidia-smi` should list `NVIDIA GB10`. The model needs about 25 GiB of disk
space. As an estimate, allow at least 40 GiB of `available` memory. Close other
GPU applications, including other model servers, if less is available.

## Install Flare

Download the Linux ARM64 release and install the `flare` command for your user:

```sh
curl --fail --location --remote-name \
  https://github.com/NVIDIA/hyperflare-inference/releases/latest/download/flare-linux-arm64.tgz
tar -xzf flare-linux-arm64.tgz
install -D -m 755 flare/flare ~/.local/bin/flare
flare --version
```

If the shell cannot find `flare`, log out and back in so that `~/.local/bin` is
added to your `PATH`.

## Serve a model

Nemotron 3.5 Bolt runs on a single Spark and is a 23.4 GiB download:

```sh
flare run local-inference-lab/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-FLARE
```

Flare downloads the model prepared for the Spark's GPU. On first use, it shows
the publisher, signing key fingerprint, and model license. Review them, then type
the publisher namespace, `local-inference-lab`, to accept. See
[publisher trust](signing.md).

Requests with long prompts, reported at about 28,000 to 53,000 tokens, can fail
intermittently with `device error 6` on this model. See
[issue #52](https://github.com/NVIDIA/hyperflare-inference/issues/52).

The CPU and GPU share memory on a Spark, and Flare uses most of the available
memory by default. To leave room for a desktop or other applications, set a
limit:

```sh
flare run local-inference-lab/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-FLARE \
  --memory-limit 60G
```

See [runtime memory limits](cli-design.md#runtime-memory-limits) for other
options.

## Reduce stalls from memory compaction

Linux sometimes moves memory pages to create larger free blocks. While it tries
to move pages that belong to Flare, GPU work can slow down, most visibly when
reading a prompt. To let Flare exclude its memory, turn off compaction of locked
pages before starting it, on every Spark that serves the model:

```sh
echo 'vm.compact_unevictable_allowed = 0' | sudo tee /etc/sysctl.d/90-flare.conf
sudo sysctl -p /etc/sysctl.d/90-flare.conf
```

Flare then locks its memory at the end of startup. The locked-memory limit must
allow it: `ulimit -l` should print `unlimited`, and a Docker container needs
`--ulimit memlock=-1:-1`. If the limit is too low, Flare prints a warning and
serves without this lock. A model that places fixed storage in host memory needs
locked memory regardless of this setting, and fails to load if the limit is too
low. To check a running server, read its locked size:

```sh
grep VmLck /proc/$(pgrep -o -x flare)/status
```

The setting applies to the whole machine. Locked pages cannot be swapped out or
moved, so other programs may find fewer large free blocks while Flare runs.

## Send a request

Once the server is ready, run these commands in another terminal:

```sh
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"model","messages":[{"role":"user","content":"Hello!"}],"max_tokens":512}'
```

Point an OpenAI-compatible client at `http://127.0.0.1:8000/v1` with model name
`model`. Press Ctrl-C in the serving terminal to stop Flare.

To accept requests from other machines or require an API key, see the
[serving quickstart](../QUICKSTART.md#single-machine).
