"""Run repeated C2R generations against local vLLM replicas and resume by scene."""

import argparse
import asyncio
import fcntl
import json
from collections import Counter, defaultdict
from contextlib import AsyncExitStack
from itertools import islice
from pathlib import Path

import httpx
import ijson
from openai import AsyncOpenAI


def chat_messages(row, media_root):
    prompt = next(turn["value"] for turn in row["conversations"] if turn["from"] == "human")
    images = row["image"]
    if isinstance(images, str):
        images = [images]
    if not images or prompt.count("<image>") != len(images):
        raise ValueError("Image count does not match the annotation prompt.")
    content = []
    for relative in images:
        path = (media_root / relative).resolve()
        path.relative_to(media_root)
        if not path.is_file():
            raise FileNotFoundError(path)
        content.append({"type": "image_url", "image_url": {"url": path.as_uri()}})
    content.append({"type": "text", "text": prompt.replace("<image>", "").strip()})
    messages = [{"role": "system", "content": row["system"]}] if row.get("system") else []
    return messages + [{"role": "user", "content": content}]


def completed_samples(output):
    done = defaultdict(set)
    output.seek(0)
    while True:
        pos = output.tell()
        line = output.readline()
        if not line:
            break
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if line.endswith(b"\n"):
                raise
            output.truncate(pos)
            break
        if "predict" in record:
            done[record["id"], record.get("id_occurrence_index", 0)].add(record["repeat_index"])
        if not line.endswith(b"\n"):
            output.write(b"\n")
    return done


async def run(args, output):
    done = completed_samples(output)
    root = args.media_root.resolve()
    slots = args.num_servers * args.inflight_per_server
    queue = asyncio.Queue(maxsize=2 * slots)
    failures = 0
    written = 0

    async def produce():
        seen = Counter()
        with args.annotations.open("rb") as stream:
            for row in islice(ijson.items(stream, "item"), args.limit):
                token = row["id"]
                occurrence = row.get("id_occurrence_index", seen[token])
                seen[token] += 1
                missing = [i for i in range(args.samples) if i not in done.get((token, occurrence), ())]
                if missing:
                    await queue.put((row, occurrence, missing))
        for _ in range(slots):
            await queue.put(None)

    async def consume(client):
        nonlocal failures, written
        while (job := await queue.get()) is not None:
            row, occurrence, missing = job
            base = {"id": row["id"], "id_occurrence_index": occurrence}
            try:
                result = await client.chat.completions.create(
                    model=args.model, messages=chat_messages(row, root), n=len(missing),
                    temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                )
                choices = sorted(result.choices, key=lambda choice: choice.index)
                if [c.index for c in choices] != list(range(len(missing))):
                    raise RuntimeError("The server returned an incomplete set of choices.")
                records = []
                for index, choice in zip(missing, choices):
                    if choice.message.content is None:
                        raise ValueError("Empty completion.")
                    records.append({**base, "repeat_index": index, "predict": choice.message.content})
                written += len(records)
            except Exception as error:
                failures += len(missing)
                records = [{**base, "repeat_index": i, "error": str(error)} for i in missing]
            for record in records:
                output.write((json.dumps(record, ensure_ascii=False) + "\n").encode())
            output.flush()

    async with AsyncExitStack() as stack:
        workers = []
        for port in range(args.start_port, args.start_port + args.num_servers):
            client = await stack.enter_async_context(AsyncOpenAI(
                base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", max_retries=0,
                http_client=httpx.AsyncClient(trust_env=False, timeout=300),
            ))
            workers.extend(consume(client) for _ in range(args.inflight_per_server))
        await asyncio.gather(produce(), *workers)
    print(f"Wrote {written} generations; {failures} failed.", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--media-root", required=True, type=Path)
    parser.add_argument("--model", default="c2r")
    parser.add_argument("--num-servers", type=int, default=1)
    parser.add_argument("--start-port", type=int, default=8192)
    parser.add_argument("--inflight-per-server", type=int, default=8)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()
    if min(args.num_servers, args.inflight_per_server, args.samples, args.max_tokens) < 1:
        parser.error("Server, concurrency, sample and token counts must be positive.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a+b") as output:
        fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(asyncio.run(run(args, output)))
