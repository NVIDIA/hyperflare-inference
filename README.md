<p align="center">
  <img src="docs/images/hyperflare.png" alt="Flare — ASCII wordmark above a supermassive solar flare" width="912">
</p>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

NVIDIA Hyperflare is a local inference server for NVIDIA SM103/SM120/SM121 GPUs,
built for long conversations, coding agents, and repeated tool use. It runs
models distributed as signed **cores**. A core contains the model's weights,
compiled GPU code, CUDA graphs, and memory layout.

On a machine with compatible GPUs and an NVIDIA driver, `flare run <core>`
starts the server without Python or the CUDA toolkit. See the
[serving quickstart](QUICKSTART.md) for a single machine or a cluster managed
through Orbit.

## Architecture

Perhaps the easiest way to understand Hyperflare's architecture is to consider
the relationship between an operating system kernel and a compiled application.

In this analogy, the model core is the application and the inference engine
is the kernel. The engine loads GPU machine code, maps buffers into
virtual memory, schedules work, and handles I/O.

| Role | Linux (for example) | Hyperflare |
| --- | --- | --- |
| System services provider | Linux kernel | Helios inference engine |
| Build tools | Any toolchain that produces a compatible ELF executable | Any toolchain that produces a compatible [model core](docs/core-format-design.md) |
| Program distributed to users | ELF executable | Signed model core |
| Exact virtual memory map | [ELF program headers](https://gabi.xinuos.com/elf/07-pheader.html) | Address ranges and allocations in the [core descriptors](helios/proto/runtime_core.proto) |
| Executable code | CPU instructions in the text segment | Compiled GPU kernels in CUDA modules |
| Initialized data | Constants and variables in data segments | Model weights and constants |
| Interface between program and system | System call ABI | [Graph contracts and buffer bindings](helios/model-contract.md) |
| Work the scheduler selects | Runnable threads | Requests and CUDA graphs |
| Shared cache | Page cache for file contents | [Prefix cache](docs/gpu-prefix-cache.md) for conversation state |
| Storage for inactive state | Swap space | Host RAM or disk via [prefix offload](docs/prefix-cache-offload.md) |
| Asynchronous I/O | `io_uring` | GPU kernels issue [NVMe transfer requests](helios/manifest.md#asynchronous-extent-transfers) through Helios |

Linux can run a program written in a language invented after the kernel was
released. Whether you use GCC, Clang, or a compiler you wrote yourself, the
executable must target the right CPU and follow the Linux userspace ABI.

We use Ignition with PyTorch and Triton to build model cores. A different
toolchain could package its own kernels and weight layouts in the same signed
core format. An installed copy of Hyperflare can run a model architecture
that didn't exist when it shipped, provided the core uses operations the
engine already supports.

### Loading a core

An ELF executable gives Linux an exact memory map of the program's initial
code and data segments. Each loadable segment has a file offset, a virtual
address, a size on disk, a size in memory, and access permissions. Linux can
load a position-independent executable at a different base address while
preserving the distances between segments.

A model core records an equally precise [virtual memory map](docs/runtime-core-design.md#3-address-rules)
for its buffers. A captured kernel argument can contain a literal GPU pointer.
Helios must therefore reproduce the recorded address exactly. If it cannot
reserve a required range, it stops before uploading any weights.

Helios places the weights and other data at the specified byte offsets within
the reserved ranges. It loads the compiled CUDA modules through the GPU
driver and rebuilds the CUDA graphs that invoke the kernels.

For example, if two layers never need their temporary buffers at the same
time, the model developer can give both buffers the same address. Helios
recreates that layout without knowing what either layer does.

For the KV cache, the core specifies the size of each page and the range of
page counts it supports. Helios chooses how many pages fit on the machine.
You can preview that decision with
[`flare plan`](docs/cli-design.md#serving-plans) before downloading the weights.

### Prefix caching

Two processes reading the same file can share pages in the Linux page cache.
Hyperflare's prefix cache lets two requests with the same conversation history
reuse the work of processing it.

Linux can swap out a page of database memory without knowing what a B-tree
is. The database can implement a B-tree without knowing whether the machine
has a swap file.

The same division of work applies to [prefix offload](docs/prefix-cache-offload.md).
The core declares which bytes the model needs to resume a conversation,
including its KV cache and any recurrent state. The engine can save and
restore those bytes without knowing how the model computes them. The model
code stays the same whether the engine keeps prefixes in GPU memory alone,
offloads them to host RAM, or writes them to disk.

### I/O initiated by the model

A model can also request a disk read while its GPU code is running. For
example, when a mixture-of-experts model needs to load an expert's weights
from disk, its GPU code chooses where to put them and which other expert
to evict if it needs the space.

The GPU kernel posts a 64-byte `DISK_TO_DEV` command to a queue it shares
with Helios. The signed core lists the byte ranges available for reading.
The command gives the ID of one of those ranges, a destination offset in a
GPU memory pool, a priority, and a completion slot. Helios validates the
range ID and buffer bounds, reads the data, and signals completion once the
transfer finishes.

The model developer can change how the core predicts which experts to
prefetch without changing Helios. Helios can change how it schedules disk
reads without knowing what an expert is.

### Backward compatibility

We hope to take backward compatibility for model cores as seriously as the
Linux kernel developers take the stability of the
[userspace ABI](https://docs.kernel.org/admin-guide/abi.html).
Our goal is to avoid intentional breaks in compatibility and to fix any
regressions immediately.

You can upgrade Hyperflare and benefit from improvements to scheduling and
caching without rebuilding or re-signing your cores.

## Documentation

To build a core from a checkpoint, use [Ignition](docs/model-preparation.md)
and the official model recipes in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
A core built on Linux can also run [natively on Windows](docs/windows.md)
on compatible hardware.
See the [CLI guide](docs/cli-design.md) for configuration, the
[core principles](docs/core-principles.md) for the architectural boundary, and
[runtime core design](docs/runtime-core-design.md) and
[GPU prefix cache](docs/gpu-prefix-cache.md) for runtime architecture.

## Licensing and contributions

Hyperflare's project code is licensed under [Apache 2.0](LICENSE). Contributions
require the sign-off described in [CONTRIBUTING.md](CONTRIBUTING.md).
Third-party attributions are listed in [NOTICE](NOTICE); upstream terms remain
applicable to third-party code and assets.

The PyTorch-derived image resizing implementation in `helios/` retains the
[PyTorch BSD-style license](helios/licenses/PyTorch.txt), also distributed with
[Heliopause](heliopause/licenses/PyTorch.txt). The DeepSeek recipe assets in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
retain their MIT license. The
`heliopause/LICENSE` and `heliopause/NOTICE` symlinks refer to the root files for
Python package distribution.

Upstream chat templates are fetched with the model checkpoints and annotated
locally using bundled insertion patches. Gemma uses pinned Google sources.
The custom Kimi segmented renderer is included as project code. Downloaded
model assets and exported model cores retain their upstream terms; see
[frontend preparation](docs/model-development.md#sampling-and-frontend-metadata).
