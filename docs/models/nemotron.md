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
| **Graphics card** | One **NVIDIA** card with **24 GB of VRAM or more** (RTX 3090, RTX 4090, RTX 5090 or a larger workstation card). The whole model goes onto the card: about 21.6 GB at a 32K context, an estimate from the file's sizes, not measured. |
| **RAM** | About 8 GB beside the card. The file is read once when the model loads. |
| **Disk** | 22 GB for the model file. |
| **System** | Linux and a current NVIDIA driver. It has not been tried on Windows, and AMD cards are not supported for it yet. |

It reads text only: the picture reader NVIDIA ships beside it is not used. It has no draft model here, so it writes
one token at a time. Its license is NVIDIA's OpenMDW-1.1.

## Install it

```sh
./setup.sh --family nemotron
```

Setup says first that the model has not been run yet, and asks before it goes on. It then checks that the card has the
VRAM for the whole model. The file comes from
[nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF)
at a pinned revision, and its SHA-256 is checked.

## Why the whole model must fit on the card

The other models of this engine keep only some of their experts on the card and the rest in RAM. Nemotron 3.5 Bolt's
MoE layers each have their own number of experts (240 to 496) and their own expert size, which the engine's expert
cache cannot hold yet. So this first version keeps every expert on the card. A card with less than about 22 GB free
cannot run it.

## How the model is built

It has 88 layers of three kinds:

- **40 Mamba-2 layers** keep a running summary of the text instead of looking back at every token. Their weights are in
  NVFP4.
- **8 attention layers** look back at every token so far. They use no position encoding.
- **40 MoE layers** each send a token to 9 of their experts. The experts work on a narrower copy of the token (1,024
  values instead of 4,096). A shared expert sees every token. The experts are IQ2_XXS (2.06 bits per value).

The code is `engine/src/poly/nemotronh.cpp` and `nemotronh.cu`. The reference for the math is llama.cpp's
`nemotron_h` model (`src/models/nemotron-h.cpp`, `src/models/mamba-base.cpp`).

## What was checked, and what was not

Checked:

- The CUDA build of `strata-poly` compiles and links with this code (CUDA 12.8, for an RTX 40 card).
- All 843 tensors of NVIDIA's file are read, with the shapes the code expects. This was checked against the file's header.
- PolyStrata's tokenizer gives the same tokens as NVIDIA's `tokenizer.json`, run through Hugging Face's
  `tokenizers`, on 309 test texts. It uses the split rule from that file. llama.cpp's mapping for the same name
  differed on 4 of the 309.
- The server reads the model's tool calls in the `<tool_call><function=NAME><parameter=P>` form its template uses.

Not checked:

- Running on a card: loading, answers, speed and VRAM.
- Agreement with llama.cpp's output, layer by layer (`--dump-layers` prints the stages to compare).
- The AMD (HIP) build, Windows, several cards, and `--parallel`.
