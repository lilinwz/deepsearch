<div align="center">

# MMSeeker: Empowering Multimodal Agentic Search with Active Evidence Acquisition

![arXiv](https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b.svg)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/bmbgsj/MMSeeker)

</div>

![MMSeeker framework](assets/main.jpg)

## Overview

**MMSeeker** is a multimodal deep search agent designed for **active evidence acquisition**. Rather than relying on static text/image extraction or indiscriminate page rendering, MMSeeker adapts its retrieval and inspection decisions to evolving information needs:

- **Multimodal Retrieval**: Combines text search, image search, and reverse image search (`SEARCH`, `IMAGE_SEARCH`, `VISUAL_SEARCH`) to discover textual and visual evidence sources.
- **Modality-Aware Inspection**: Dynamically selects whether to inspect a webpage via text, rendered visual tiles, or both—either in full or focused on a specific information need (`OPEN`)—and crops visual regions for fine-grained examination (`CROP`).
- **Multimodal Evidence Memory**: Maintains acquired observations and agent-written notes with compact context management and on-demand evidence revisiting (`READ`).

This subproject includes:

- [Core algorithm](../../openjiuwen_deepsearch/algorithm/mmseeker/) and [run.py](run.py): The MMSeeker inference pipeline for single-query multimodal web question answering.
- `data/`: The evidence-grounded multimodal query synthesis pipeline (`data/run.py`, with a sample input in `data/example.jsonl`).

## Installation

Choose **one** of the following options. Both use the same MMSeeker algorithm.
The commands assume Linux and start at the repository root.

### Option 1: Standalone

Use this option for inference and query synthesis without installing
openJiuwen AgentCore or the DeepSearch SDK. It requires Python 3.10 or newer.

If you download only part of the repository, keep both
`deepsearch/examples/mmseeker/` and `deepsearch/openjiuwen_deepsearch/algorithm/mmseeker/`
in their original relative locations.

```bash
cd deepsearch/examples/mmseeker
conda create -n mmseeker python=3.11 -y
conda activate mmseeker
python -m pip install -r requirements.txt
```

### Option 2: DeepSearch SDK and CLI

Use this option to run MMSeeker through the DeepSearch CLI or call it from
Python using `AgentFactory`. The SDK requires Python 3.11–3.13.

```bash
cd deepsearch
conda create -n deepsearch-mmseeker python=3.11 -y
conda activate deepsearch-mmseeker
python -m pip install -e '.[mmseeker]'
cd examples/mmseeker
```

### Shared configuration

Both options leave you in `deepsearch/examples/mmseeker/`. Install Chromium
for webpage rendering and create a local configuration file:

```bash
python -m playwright install chromium
umask 077
cp -n .env.example .env
chmod 600 .env
```

On systems using `yum`, install `mesa-libgbm` if Chromium cannot find `libgbm.so.1`.

Configure an OpenAI-compatible multimodal endpoint and web search in `.env`.
Exported environment variables take precedence.

| Variable | Value |
| --- | --- |
| `OPENAI_BASE_URL` | Inference API base URL, e.g. `http://127.0.0.1:8000/v1` locally. Use HTTPS for remote servers. |
| `MODEL_NAME` | Model ID advertised by your inference server. |
| `OPENAI_API_KEY` | API key for the inference endpoint. |
| `SERPER_API_KEY` | Serper API key for web and image search. |

Reverse image search (`VISUAL_SEARCH`) also requires a public crop host.
Enable it only for images you can share publicly.

## Quick Start

### Standalone inference

From `deepsearch/examples/mmseeker/`, try a text-only query:

```bash
python run.py "Who designed the Louvre Pyramid?"
```

Run a query with one image:

```bash
python run.py "Which building is shown?" --image /path/to/image.jpg
```

Repeat `--image` for multiple images:

```bash
python run.py "What connects these two images?" \
  --image /path/to/first.jpg \
  --image /path/to/second.jpg
```

### Multimodal Query Synthesis

Generate evidence-grounded multimodal queries from seed text QA pairs.
Choose a separate output file: the command overwrites it on each run.

```bash
python data/run.py --input data/example.jsonl --output data/output/generated_queries.jsonl
```

### DeepSearch CLI and SDK

With Option 2, run the following from `deepsearch/examples/mmseeker/`.
The CLI reads the same `.env` file as the standalone scripts.

```bash
cd ../..
python main.py --search_mode mmseeker --query "Who designed the Louvre Pyramid?"
```

For image questions, add `--image /path/to/image.jpg` once per image.

For direct SDK use, export the model and search variables before importing
the algorithm. The SDK does not read the example file automatically.

```python
import asyncio
import json
from uuid import uuid4

from openjiuwen_deepsearch.framework.openjiuwen.agent.agent_factory import AgentFactory


async def main():
    config = {"search_mode": "mmseeker"}
    agent = AgentFactory().create_agent(config)
    async for chunk in agent.run("Who designed the Louvre Pyramid?", str(uuid4()), config):
        print(json.loads(chunk)["prediction"])


asyncio.run(main())
```

Pass `images=["a.jpg", "b.jpg"]` to `agent.run` for trusted local images.
Each call returns one final result. Report generation, interactive feedback
and server-side uploads are outside this mode.

## Development and Design

From the DeepSearch project directory, run the offline paper tests with
`python -m unittest discover -s tests/mmseeker -p test_runtime_safety.py`.
With SDK and test dependencies installed, run `python -m pytest tests/mmseeker`.

By default, local trajectories include questions, model inputs and outputs,
and image references. Set `SAVE_TRAJECTORY=false` to skip trajectory files.
Image and search caches remain active. Use a private `CACHE_DIR` and run
`umask 077` in each new shell before generating data.

See [design and security notes](docs/design-and-security.md) for module
boundaries, external connections, image publication, runtime data, and current
deployment limits. Model calls send the question and selected images to the
configured model provider. Reverse image search can publish crops when
explicitly enabled; use only material you are authorized to share.

## License

This subproject uses the repository's [Apache License 2.0](../../LICENSE).

## Contact

For questions or feedback, please contact us at `wangzhao123@ruc.edu.cn`.
