# kira

**Kernel Inference Runtime Accelerator**: an inference engine for DeepSeek V4.1 Flash (GGUF architecture `deepseek41`) on a
single graphics card. The model is far larger than the memory of such a card, so VRAM, RAM and SSD together hold it. No
llama.cpp, no PyTorch: C++17 with its own kernels for the CPU and for AMD and NVIDIA cards.

- server with the APIs of OpenAI and Anthropic, with streaming, tool calls and reasoning, plus a chat in the terminal
- Claude Code can work with it
- questions about pictures, with the vision encoder of the model (`mmproj` file)
- experts are spread over VRAM, RAM and SSD and move by how often they are used
- GPU, CPU cores and SSD work at the same time
- where the text repeats itself, such as code that is being edited, several tokens are computed in one pass
- a self test that compares every GPU kernel with the CPU on your machine, without a model

## Requirements

| | |
|---|---|
| GPU | AMD with ROCm, or NVIDIA from the GTX 10 series on (sm_60) with the driver alone; from sm_80 on the tensor cores multiply the matrices of prompts |
| CPU | x86-64 or 64-bit ARM; AVX2, FMA and F16C are much faster than anything less, GFNI with AVX-VNNI or AVX-512 VNNI is used, too |
| Memory | about 11 GB of VRAM before the first expert; beyond that, the more VRAM and RAM the faster |
| Disk | an NVMe SSD for the model: the Engram tables and the least used experts are read from it while the model runs |
| System | Linux, g++ and make; the ROCm compiler for AMD, a clang with the target nvptx64 for NVIDIA (no CUDA SDK) |

What has been tried:

| | with the real model | only with the small test models |
|---|---|---|
| AMD | Instinct MI50 (gfx906), ROCm 6.3.3 | |
| NVIDIA | RTX PRO 6000 Blackwell (sm_120) | Quadro P2000 (sm_61) |
| CPU | x86-64 with AVX2, also with GFNI and AVX-VNNI | SSE2, SSSE3 and AVX; ARM in an emulator |

Other AMD cards (`make GPU="gfx1100 gfx90a"`, for example) compile but have not been run. `kira selftest` tells whether a
card computes correctly.

Expert weights may be IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S or MXFP4. Development used the variant UD-Q2_K_XL of
[unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF).

## Building

```sh
make -j                 # for the cards and the CPU of this machine
make help               # other cards, other CPUs, without a card
make check              # quick tests, need neither a card nor a model
./kira selftest         # all GPU kernels against the CPU; or a part: selftest small | wide | speed
```

The self test needs 1.5 GB in `/tmp` (or `TMPDIR`) and takes a few minutes, because the CPU recomputes everything the GPU
does. `speed` measures and wants the machine for itself.

## Running

```sh
M=/path/to/model        # the directory with the .gguf parts, or the one above it
./kira serve $M         # OpenAI's API on http://127.0.0.1:8081/v1, Anthropic's on http://127.0.0.1:8081
./kira chat  $M         # in the terminal
./kira run   $M -p "Hello"
./kira run   $M -p "What does it say?" --image photo.jpg
./kira bench $M         # speed, and where the time goes
./kira info  $M         # what is in the file
```

By default the engine takes the free VRAM and RAM except for 0.7 GB and 8 GB, so close other large programs first. The
server listens on this machine only; with `--host 0.0.0.0` others can reach it, and then it should have an `--api-key`.
Connections are not encrypted.

### Pictures

The vision encoder is a file of its own, `mmproj-F16.gguf` (or BF16, F32) from the same place as the model. If it lies beside
the model or one directory above, kira finds it by itself; `--mmproj FILE` names another one and `--no-mmproj` leaves it out.
It takes 1 GB of RAM and no VRAM of the experts.

Requests carry pictures in base64, in the format of OpenAI as `data:` URL or in that of Anthropic. Addresses are not fetched:

```json
{"messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "text", "text": "What is in this picture?"}]}]}
```

`kira run` takes `--image FILE`, and in `kira chat` the line `/image FILE` shows a picture before the next question. JPEG,
PNG, GIF (the first image) and BMP can be read, up to 64 million pixels. A picture becomes about 170 to 1024 tokens; larger ones are
scaled down. On the MI50 a photo of 640 x 488 pixels takes the encoder 0.7 s and the largest size 3 s, only the first time
that it occurs.

### Claude Code

```sh
./kira serve $M --ctx 200000
```

and in the directory of your project:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8081 ANTHROPIC_AUTH_TOKEN=kira ANTHROPIC_MODEL=kira \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=200000 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude --permission-mode default
```

The token is the `--api-key` of the server, or any word if it has none. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` should be the same
as `--ctx`: Claude Code sums up a conversation before it gets longer than that. It keeps 33,000 tokens free for this, so the
default context of 65536 would leave little.

- The first question of a session comes with about 12,000 tokens of instructions and tools. The RTX PRO 6000 (see below)
  takes 5.5 s for them. The next session in the same directory shares most of them and begins after 1.5 s; so does the one
  after `/clear`.
- `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` keeps Claude Code from calling other servers for updates and statistics.
  `CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1` saves the request for a title at the start of each session.
- Claude Code hides the reasoning. With `"showThinkingSummaries": true` in its settings, Ctrl+O shows it.
- The web search and the safety check of the permission mode `auto` run on Anthropic's own servers. Here the model has no web
  search, and in the mode `auto` Claude Code asks before actions that need the check. That is so with the command above; without
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` it may ask this server, and then the model would judge its own actions.
- PDF files cannot be read as such; the model is told so and can use the tools of your system.

### API

Of OpenAI: `/v1/chat/completions` and `/v1/completions` (both also with `stream`). Tool calls, reasoning as
`reasoning_content`, `stop`, `seed`, `temperature`, `top_p`, `top_k`, `min_p` and repetition penalties. `reasoning_effort`
(`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` or 1 to 100) or `chat_template_kwargs.enable_thinking` control
the reasoning. `response_format` is ignored.

Of Anthropic: `/v1/messages` (also with `stream`) and `/v1/messages/count_tokens`, with system messages between the others,
tools that are loaded later, `tool_choice`, `stop_sequences`, `thinking` and `output_config`. The model reasons if `thinking`
is `adaptive` or `enabled`, as much as `effort` says. A `format` is shown to the model but not enforced. Reasoning that is
not to be shown comes back in the signature as plain text, so that the conversation can go on from there. If a conversation
with tool calls goes on without tools, a sentence at its end tells the model so. Not available are tools that Anthropic runs,
message threads, compaction by the server, batches and files.

For both: `/v1/models`, `/health`, `/stats`. The key of `--api-key` is expected as `Authorization: Bearer` or `x-api-key`.
Requests are computed one after the other.

### Settings

| | |
|---|---|
| `--ubatch 4096` | more: faster long prompts; less: more VRAM for experts |
| `--ctx 65536` | each 65536 tokens take about 0.2 GB of VRAM |
| `--ram-keep-gb 8`, `--vram-keep-gb 0.7` | what stays free |
| `--no-guess` | computes one token at a time, even where the text repeats itself |
| `--usage FILE` | statistics of the experts, by default in `~/.cache/kira`; with them the next start is faster at once |
| `ttm.pages_limit=...` | Linux lets the GPU read only about half of the RAM directly, the rest goes through a buffer. The engine prints the right value for the kernel command line when it starts |

## Speed

Measured with UD-Q2_K_XL (335 GB) on an MI50 with 32 GB, two 6-core Haswell Xeons, 160 GB of RAM and an NVMe SSD. Answers
of 160 tokens through the server, temperature 0, median of three runs after one to warm up, in tokens/s:

| Answer | llama.cpp | kira, one token at a time | kira with guesses (default) |
|---|---|---|---|
| Edit a piece of code | 4.4 | 21.9 | 29.8 |
| Explain code with quotations | 4.2 | 20.8 | 21.2 |
| Write a story | 4.6 | 26.0 | 25.0 |
| Write new code | 4.2 | 22.5 | 21.6 |

A prompt of 758 tokens, the first of its kind, took kira 4.5 s and llama.cpp 37 to 54 s.

Both used the same file, a context of 65536 tokens and 12 threads. llama.cpp was commit 2cd6e67b0 with ROCm 6.3.3 and
`--fit on`; `--numa distribute` was no faster and 24 threads were slower. With its own guesses (`--spec-type ngram-simple`)
it edited the code at 6.2 tokens/s.

| Prompt | |
|---|---|
| 512 tokens | 78 tokens/s |
| 8192 tokens | 316 tokens/s |
| 16384 tokens | 345 tokens/s |

The first answer about a new subject is slower, 14 to 20 tokens/s, until its experts have moved to VRAM. Without any
statistics, at the very first start, it was 8 tokens/s.

On an RTX PRO 6000 Blackwell, limited to 300 W, with an i9-14900K and 125 GB of RAM all experts fit into memory. Measured
without the server, right after the start:

| Prompt | |
|---|---|
| 512 tokens | 500 tokens/s |
| 2048 tokens | 1250 tokens/s |
| 4096 tokens | 1870 tokens/s |
| 8192 tokens | 2360 tokens/s |

One token at a time, without guesses, the first answer came at 65 tokens/s, later ones about the same subject at 80.

## Correctness

| Checked | Result |
|---|---|
| Logits of the real model against llama.cpp, 1023 positions | the same most likely token in 986; perplexity 4.865 against 4.887. Neither is exact, both round the inputs of the experts to 8 bits on the CPU |
| Tokenizer against llama.cpp | 7203 texts with 237,359 tokens, no difference |
| Vision encoder against DeepSeek's `inference/vision.py` in PyTorch, two pictures | embeddings differ by 0.1 % (median) and 2.4 % at most, cosine at least 0.9997 |
| Scaling of pictures against Pillow | the same bytes (`tests/t_picture.cpp`) |
| GPU kernels | `kira selftest`: every kernel against the same kernel on the CPU |
| Pruned prompts, checkpoints, prompt reuse, stopped prompts | `tests/t_state.cpp`: the logits of the plain evaluation |
| Guessed tokens | `tests/t_writer.cpp`: the logits of the plain evaluation |
| Failing reads from the SSD | `tests/t_fault.cpp`: an error message, and correct results afterwards |

## How it works

- **Every expert exists exactly once**, in VRAM, in RAM or on the SSD, so the memories add up. The GPU computes its
  experts, the CPU those in RAM. A missing one is read and takes the place of the least used one in RAM. In the
  background the most used ones move to VRAM.
- **Reordered weights, same bits.** While loading, blocks are arranged in panels of 64 rows: the CPU reads them strictly
  forward, and on the GPU each of the 64 lanes of a wave owns a row. Both use the same bytes, so a move is a copy.
- **CPU:** kernels with 8-bit activations, written once over `src/simd.h`; each NUMA node computes its share of the rows from its own RAM.
- **Prompts:** in each layer the GPU takes the experts with the most tokens and the CPU those with the fewest, until they
  meet. While the GPU computes the attention, the experts that the next layer will probably need are already on their way.
  The upper layers compute only the tokens that the result depends on, which is exact.
- **Engram** (tables on the SSD) is read while the GPU is already computing.
- **Conversations** continue from the last position they share with an earlier prompt; a few of them stay in RAM (up to 2 GB,
  about 650,000 tokens) while others are being answered. The state behind a long system text with its tools is kept, too,
  because new conversations often begin with the same one.
- **Pictures:** the weights of the vision encoder wait in RAM and go to the GPU a layer at a time, into memory that the
  language model uses only during its own passes. In the text, the positions of a picture carry numbers that belong to its
  content, so a conversation with pictures is recognised and continued like any other.
- **Guesses:** when the last tokens occurred before, the up to three tokens that followed them are computed along with the
  next one. The sampler picks every token from the model's own logits and wrong guesses are taken back, so the answers stay
  the model's. The engine keeps score and guesses only where that saves time.

## Troubleshooting

- `no usable graphics card`: the message says what is missing. For AMD, `rocminfo` must list the card, and the user must
  be in the groups `render` and `video`; for NVIDIA, `nvidia-smi` must list it.
- `hipMalloc failed`: try `--vram-keep-gb 1.5`. Process killed by the system: `--ram-keep-gb 12`.
- The self test reports `WRONG`: the table names the kernel. Please attach the output to the issue.
- The text makes no sense although the self test passes: try `--no-swap --no-stream`, then `KIRA_CPU_EXACT=1` (computes the
  experts in RAM with floats, very slow), on NVIDIA also `KIRA_CUDA_ARCH=60` (the kernels for older cards). What helps shows
  where the error is.

## Not included

Speculative decoding with a draft model, several requests at once, enforced JSON, other models.

## Source files

| | |
|---|---|
| `src/engine.*`, `src/model.*` | forward pass, dense weights, Engram |
| `src/experts.*`, `src/iopool.h` | placement and movement of the experts |
| `src/vision.*`, `src/picture.*` | vision encoder; reading and scaling of pictures |
| `src/writer.*`, `src/sampler.*` | writing the answer, guesses |
| `src/cpu_kernels.*`, `src/simd.h`, `src/cpu_moe.*`, `src/pool.*` | CPU part |
| `src/kernels.inl`, `src/kernels80.inl`, `src/kernel_args.h`, `src/dispatch.inl` | GPU kernels; those in the second file only for NVIDIA from sm_80 on |
| `src/gpu.*`, `src/gpu_hip.cpp`, `src/gpu_cuda*.cpp`, `src/gpu_emu.cpp` | GPU runtimes: AMD, NVIDIA and the emulation on the CPU |
| `src/gguf.*`, `src/quant.*`, `src/layout.h` | files and weight formats |
| `src/tokenizer.*`, `src/chat.*`, `src/json.*` | text and the format of the model |
| `src/server.*`, `src/anthropic.*`, `src/main.cpp` | API of OpenAI and Anthropic, command line |
| `src/selftest.*`, `src/tiny.*`, `tests/` | checks; `tests/oracle.cpp` and `tests/t_tok.cpp` need llama.cpp for comparison |
| `third_party/wuffs/` | decoders for JPEG, PNG, GIF and BMP |

## License

[Apache License 2.0](LICENSE). Parts come from other projects under their own licenses (Apache 2.0, MIT and Unicode-3.0):
the codebooks of the IQ formats from ggml, the image decoders from Wuffs, the wording of the prompt format from DeepSeek and
the character classes from the Unicode Character Database. [NOTICE](NOTICE) lists them. The model itself is not part of this
project and has its own license.

This project is not affiliated with DeepSeek, Anthropic, OpenAI, AMD or NVIDIA.
