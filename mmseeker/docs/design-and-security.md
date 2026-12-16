# MMSeeker design and security notes

## Scope and repository placement

MMSeeker is an independently installable paper implementation under
`openJiuwen/deepsearch/mmseeker/`, alongside the existing DeepSearch and
CodeSearch projects. It retains its own configuration, dependencies, inference
loop, and query-generation pipeline. It does not register an AgentFactory mode
or modify the sibling projects. Install it in a separate virtual environment to
avoid conflicts between independently pinned dependencies.

The port adds private cache creation, optional trajectory export, and an
input/output identity check for query generation. Prompt strings,
action protocols, model defaults, and inference budgets are retained.

## Components and public interfaces

| Component | Responsibility and interface |
| --- | --- |
| `run.py` | CLI: `python run.py QUERY [--image PATH ...]`; prints the answer. |
| `mmseeker/__init__.py` | Exports `MMSeeker` and `build_system`. |
| `mmseeker/pipeline.py` | `build_system()` constructs the agent; `run(question, user_img=None)` and `arun(...)` answer one query. The instance retains `last_trajectory` and, when enabled, its exported path after a successful run. |
| `mmseeker/agent.py`, `parsers.py`, `prompts.py` | Model decisions, structured action validation, and paper prompts. |
| `mmseeker/tools/search.py` | Text/image search and reverse image search; optional crop URL publication. |
| `mmseeker/tools/browser.py` | Playwright rendering, visible text, image tiling, and region crops. Browser operations run on a dedicated thread. |
| `mmseeker/evidence/` | Provenance-linked evidence objects and focused text/visual extraction. |
| `mmseeker/utils/llm.py` | OpenAI-compatible multimodal model calls; local images become image data URLs. |
| `data/run.py` | CLI: `python data/run.py --input INPUT --output OUTPUT`; generates JSONL and evidence assets. The output file is opened for writing and replaces an existing file at that path. |
| `data/` | Seed QA validation, evidence acquisition, and multimodal query generation. |

Inference follows a bounded action loop: search, inspect pages or images,
extract relevant evidence, revisit stored evidence, and finish with an answer.
The browser is closed in a `finally` block. The runtime has step, timeout,
image-size, and retry limits; they are not a substitute for network isolation.
Use a separate system instance per concurrent query because browser and
trajectory state belong to the instance.

## External communication

This command-line project does not start an inbound HTTP service or open a
listening port. The following outbound connections are used:

| Destination | Purpose and data |
| --- | --- |
| `OPENAI_BASE_URL` | Model requests containing prompts, questions, selected page text, and selected images; uses `OPENAI_API_KEY`. The port is determined by the configured URL. |
| `https://google.serper.dev` (443) | Web/image searches and Google Lens requests, using `SERPER_API_KEY`; sends search text or a public image URL. |
| Discovered page/image URLs | Browser navigation and evidence downloads over HTTP/HTTPS, using the URL's port (normally 80/443). |
| Optional GitHub API and returned image URLs | When `CROP_PUBLISHER=github`, checks a public repository and uploads crops using `CROP_GITHUB_TOKEN`; default API is `https://api.github.com` (443). |
| Optional `CROP_PUBLIC_BASE_URL` | Generates URLs for crops that the operator already serves; MMSeeker does not start that hosting service. |

Requests and browser contexts retain their normal TLS verification; the project
does not disable certificate verification. Use HTTPS for remote model endpoints
and crop hosting. The HTTP model endpoint in `.env.example` is a loopback-only
example, not a recommended remote transport.

## Credentials and runtime data

Credentials come from environment variables or the subproject's `.env`.
`.env.example` contains placeholders. Actual `.env` files, caches, generated
datasets, and trajectories are excluded from version control. Restrict `.env`
to its owner (`chmod 600 .env`) and use a private runtime directory. For example,
set the following in your shell before starting a run:

```bash
umask 077
export CACHE_DIR="$(mktemp -d /tmp/mmseeker.XXXXXXXX)"
```

`CACHE_DIR` defaults to `~/.cache/mmseeker`. New cache directories use mode
`0700` on POSIX. Existing directories retain their permissions. Older runs
under `/tmp/mmseeker_cache` are not moved or deleted. Cache contents include
archived user images, screenshots, crops, page text, and inference trajectories.
Query generation writes to `data/output/` by default; select another directory
with `DATA_OUTPUT_ROOT` or `--output`.

Set `SAVE_TRAJECTORY=false` to disable trajectory JSON export. This does not
disable in-memory state, evidence caches, or generated datasets.
Trajectories are enabled by default and can include the original question, page content, image paths,
model inputs/outputs, and notes. They are intended for paper reproducibility
and are not anonymized. Search caches have a reuse TTL, but files and
trajectories are not automatically deleted. Operators must delete runtime
directories and generated outputs when no longer needed, and keep them out of
PRs. Do not place credentials in questions or other model-visible content.

Reverse image search publication is disabled unless configured. Enabling the
GitHub backend publishes crops to a public repository with durable Git history;
deleting a crop later does not erase that history. Only use non-sensitive,
authorized material. Model/search providers and public hosts have their own
retention policies; local cleanup does not remove copies held by those services.

## Deployment boundaries

This is a local research CLI, not an authenticated multi-user service. It does
not provide user authorization, outbound private-address filtering, log
anonymization, automatic retention enforcement, or guaranteed in-memory secret
zeroization. Browser navigation and image retrieval can follow external URLs
and redirects. Run untrusted tasks in an isolated environment with suitable
egress restrictions. A service deployment needs its own security design and
controls before exposing these capabilities to remote users.

These notes document the implementation and its boundaries; they are not a
claim that every community security requirement has been certified.

## Style and contribution references

- [Community contribution guide](https://gitcode.com/openJiuwen/community/blob/main/CONTRIBUTING_zh.md).
- [Security design guide](https://gitcode.com/openJiuwen/community/blob/main/contribute/style-guide/openJiuwen-security-design-guide.md).
- [PEP 8](https://pep8.org/): Python naming, indentation, imports, and layout.
- [Subproject license](../LICENSE): Apache License 2.0.

Run `ruff check .` and `ruff format --check .` in this directory. Long prompt
strings are preserved, and the import-path bootstrap in `data/run.py` has an
explicit E402 exception so direct script execution continues to work. The W291
exception in `mmseeker/prompts.py` preserves whitespace in the paper prompt.
