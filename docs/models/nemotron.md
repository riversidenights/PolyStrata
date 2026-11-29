# Nemotron 3.5 Bolt 74B-A9B

Back to [README.md](../../README.md)

**Nemotron 3.5 Bolt 74B-A9B** by NVIDIA: a model of 74 billion weights, 9 billion of them used for each token, made to
run on one 24 GB card. NVIDIA ships it as a **2-bit file of 22 GB**. That is the size NVIDIA advertises, and the one
PolyStrata offers.

> **Not run yet.** PolyStrata's code for this model was written without a card to run it on. It builds, and its
> tokenizer gives the same tokens as NVIDIA's, but no answer has been written with it and nothing here is measured. It
> may not load, or it may answer badly. If you try it, please tell us what happens ([TEST_REQUESTS.md](../TEST_REQUESTS.md)).

## How fast is it?

Not measured.

## What you need

| | |
| --- | --- |
| **Graphics card** | One **NVIDIA** card. With **24 GB** the whole model fits on it. With **12 GB** about a third of the experts fit, and the rest are computed on the CPU from RAM, which is slower. Setup estimates about 6.9 GB before any expert at a 32K context; this is from the file's sizes, not measured. |
| **RAM** | About **22 GB** beside a 12 GB card and about 10 GB beside a 24 GB card, setup's estimate. |
| **Disk** | 22 GB for the model file. |
| **System** | Linux and a current NVIDIA driver. It has not been tried on Windows, and AMD cards are not supported for it yet. |

It reads pictures with NVIDIA's picture reader, a 1.7 GB file setup downloads when you say yes to images. The
reader runs on the CPU: there is no GPU version of it yet. On the 4 CPU cores of the test machine a 640 x 480 picture
took 6.5 seconds (llama.cpp's reader took 9.8 there). Bigger pictures take longer. Its license is NVIDIA's OpenMDW-1.1.

It has no draft model here, so it writes one token at a time.

## Install it

```sh
./setup.sh --family nemotron
```

Setup says first that the model has not been run yet, and asks before it goes on. It then says how many of the experts
fit on the card and how much RAM the rest want. The file comes from
[nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF)
at a pinned revision, and its SHA-256 is checked.

## Where the experts go

The engine puts as many experts on the card as fit, the most used first. It learns which are used most from the
expert profile setup keeps, and the profile grows as you use the model. Without a profile it takes the same share of
every layer. The other experts stay in the model file in RAM:

- While it writes an answer, the CPU computes them at the same time as the card computes its own.
- While it reads a prompt, they are copied to the card in groups and computed there with the others.

Experts do not move between the card and RAM after loading. The other models of this engine do that as you use them;
for this model, run it once, and the next start uses the profile.

## How the model is built

It has 88 layers of three kinds:

- **40 Mamba-2 layers** keep a running summary of the text instead of looking back at every token. Their weights are in
  NVFP4.
- **8 attention layers** look back at every token so far. They use no position encoding.
- **40 MoE layers** each send a token to 9 of their experts. The experts work on a narrower copy of the token (1,024
  values instead of 4,096). A shared expert sees every token. The experts are IQ2_XXS (2.06 bits per value).

The code is `engine/src/poly/nemotronh.cpp`, `nemotronh.cu` and `nemotronh_cpu.cpp` (the CPU's experts). The reference for the math is llama.cpp's
`nemotron_h` model (`src/models/nemotron-h.cpp`, `src/models/mamba-base.cpp`).

## What was checked, and what was not

Checked:

- The CPU's experts give the same results as the same experts computed in floats, to within 0.7%, on a real
  expert of NVIDIA's file (`poly_nemotronh_cpu_test`). The small difference is the rounding of the CPU's inputs to 8 bits.
- The CUDA build of `strata-poly` compiles and links with this code (CUDA 12.8, for an RTX 40 card).
- All 843 tensors of NVIDIA's file are read, with the shapes the code expects. This was checked against the file's header.
- PolyStrata's tokenizer gives the same tokens as NVIDIA's `tokenizer.json`, run through Hugging Face's
  `tokenizers`, on 309 test texts. It uses the split rule from that file. llama.cpp's mapping for the same name
  differed on 4 of the 309.
- The picture reader gives the same rows as llama.cpp's (version 84250b8, on the CPU) for three pictures: a photo of
  640 x 488, the same photo made small (300 x 200, which the reader enlarges) and tall (420 x 1100). The rows are 280
  to 442 per picture, and the closest match of any row is a cosine of 0.9993. That was without the model: the
  rows reaching the model, and the answers about a picture, are not checked.
- The server reads the model's tool calls in the `<tool_call><function=NAME><parameter=P>` form its template uses.

Not checked:

- Running on a card: loading, answers, speed and VRAM.
- Agreement with llama.cpp's output, layer by layer (`--dump-layers` prints the stages to compare).
- The AMD (HIP) build, Windows, several cards, and `--parallel`.
