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

Standalone inference and data generation do not require installing openJiuwen
AgentCore or the DeepSearch SDK. A full checkout works, or keep just these
two directories in their original relative locations:

- `deepsearch/examples/mmseeker/` (this example, including the data scripts)
- `deepsearch/openjiuwen_deepsearch/algorithm/mmseeker/` (shared algorithm)

From the repository root, run `cd deepsearch/examples/mmseeker`. Copying only
the example directory will leave the algorithm missing. Use a separate
environment for the optional SDK instructions below.

- Linux
- Python 3.10 or newer (Python 3.11 recommended)
- An OpenAI-compatible multimodal model endpoint
- A Serper API key

```bash
conda create -n mmseeker python=3.11 -y
conda activate mmseeker
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m playwright install chromium

umask 077
cp .env.example .env
chmod 600 .env
```

On systems using `yum`, install `mesa-libgbm` if Chromium cannot find `libgbm.so.1`.

### Model and credentials

Serve [bmbgsj/MMSeeker](https://huggingface.co/bmbgsj/MMSeeker) through an
OpenAI-compatible multimodal endpoint. Both commands below use the same `.env`:

- Set `OPENAI_BASE_URL` to the inference API base URL, such as
  `http://127.0.0.1:8000/v1` for a local server. Use HTTPS for remote servers.
- Set `MODEL_NAME` to the ID exposed by your server. The example assumes
  `bmbgsj/MMSeeker`; replace it if your server uses an alias.
- Set `OPENAI_API_KEY` and `SERPER_API_KEY` for your providers.

Inference saves questions, model inputs and outputs, and image references in
local trajectories by default. Set `SAVE_TRAJECTORY=false` in `.env` to skip
trajectory files. Image and search caches are still used. Use a private
`CACHE_DIR` and run `umask 077` in each new
shell before generating data. See [runtime data](docs/design-and-security.md#credentials-and-runtime-data)
for cleanup instructions. To enable reverse image search (`VISUAL_SEARCH`),
configure a crop host in `.env` only if you can share the images publicly.

## Quick Start

### Inference

Run a text-only query:

```bash
python run.py "Who designed the building shown in the article?"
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

## DeepSearch SDK and CLI

For integrated use, start in the **DeepSearch project directory** (run
`cd ../..` from this example) with Python 3.11–3.13 in a fresh environment.
Configure `examples/mmseeker/.env` as above. The CLI reads this file; exported
environment variables take precedence.

```bash
python -m pip install -e '.[mmseeker]'
python -m playwright install chromium
python main.py --search_mode mmseeker --query "Which building is shown?" --image /path/to/image.jpg
```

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

See [design and security notes](docs/design-and-security.md) for module
boundaries, external connections, image publication, runtime data, and current
deployment limits. Model calls send the question and selected images to the
configured model provider. Reverse image search can publish crops when
explicitly enabled; use only material you are authorized to share.

## License

This subproject uses the repository's [Apache License 2.0](../../LICENSE).

## Contact

For questions or feedback, please contact us at `wangzhao123@ruc.edu.cn`.
