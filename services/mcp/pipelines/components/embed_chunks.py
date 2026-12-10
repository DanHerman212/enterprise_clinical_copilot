"""embed_chunks — embed the chunk corpus with gemini-embedding-001 @ 768 dims
and emit the Vector Search ingest artifact (uncompressed .json).

Cloud home of scripts/embed_chunks.py. Reads chunks from the pipeline artifact
(no local data), optionally reuses embeddings from a previous ingest on GCS
(first-wins dedup by datapoint id — so the duplicate-id fix only re-embeds the
renumbered chunks), embeds the remainder via the Vertex batchEmbedContents
surface, and writes the clean ingest artifact. All embedding compute runs in
Vertex; this component is the driver.
"""

import gzip
import io
import json
import os
import random
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from google import genai
from google.cloud import storage
from google.genai import types
from kfp import dsl

from ._image import RAG_IMAGE, component

BATCH_SIZE = 100  # batchEmbedContents max requests per call


def _rss_mib() -> int:
    """Current process RSS in MiB (Linux /proc), for OOM debugging."""
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def _path_to_gcs_uri(path: str) -> str:
    """Map a KFP artifact path (mounted under /gcs/) to its gs:// URI."""
    if path.startswith("/gcs/"):
        return "gs://" + path[len("/gcs/"):]
    raise SystemExit(f"cannot derive gs:// URI from artifact path: {path}")


def _stream_count(client_s: storage.Client, uri: str) -> tuple[int, int]:
    """Stream a GCS ingest file once; return (record_count, unique_id_count)."""
    bucket_name, obj = uri.replace("gs://", "", 1).split("/", 1)
    blob = client_s.bucket(bucket_name).blob(obj)
    total = 0
    unique: set[str] = set()
    with blob.open("rb") as src:
        reader = gzip.open(src, "rt", encoding="utf-8") \
            if obj.endswith(".gz") else io.TextIOWrapper(src, encoding="utf-8")
        with reader as text:
            for line in text:
                total += 1
                unique.add(json.loads(line)["id"])
    return total, unique


def _ingest_exists(client_s: storage.Client, uri: str) -> bool:
    """True if the reuse candidate is actually there."""
    bucket_name, obj = uri.replace("gs://", "", 1).split("/", 1)
    return client_s.bucket(bucket_name).blob(obj).exists()


def _manifest_candidates(previous_ingest_uri: str) -> list[str]:
    """GCS locations that may describe a previous ingest artifact.

    Two conventions exist and both must be looked for. The standalone driver
    writes ``embed_ingest.jsonl.gz`` beside ``embed_ingest.manifest.json``; a
    pipeline run writes its ingest artifact beside a sibling named ``manifest``.
    """
    bucket, obj = previous_ingest_uri.replace("gs://", "", 1).split("/", 1)
    directory = obj.rsplit("/", 1)[0] if "/" in obj else ""
    stem = obj.rsplit("/", 1)[-1]
    for suffix in (".jsonl.gz", ".gz", ".json"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return [f"gs://{bucket}/{directory}/{name}" for name in (
        f"{stem}.manifest.json", "embed_ingest.manifest.json", "manifest"
    )]


def _verified_reuse_source(client_s: storage.Client, previous_ingest_uri: str) -> dict:
    """Read the manifest describing the reuse source, or refuse to reuse.

    Reuse is keyed on the datapoint id, and those ids are derived from the note,
    the section and an ordinal, so they are stable across runs, across corpora
    and across embedding models. An id match therefore says nothing about the
    vector that carries it: reuse an artifact built in a different vector space
    and the index holds two incompatible geometries, every count and dimension
    check still passes, and ranking degrades with no error anywhere. So the
    manifest is required, and a missing one is a refusal rather than a warning.
    """
    from services.mcp.retrieval.embed import (
        DOCUMENT_TASK_TYPE,
        EMBEDDING_MODEL,
        OUTPUT_DIMENSIONALITY,
    )

    wanted = (EMBEDDING_MODEL, OUTPUT_DIMENSIONALITY, DOCUMENT_TASK_TYPE)
    for candidate in _manifest_candidates(previous_ingest_uri):
        bucket_name, obj = candidate.replace("gs://", "", 1).split("/", 1)
        blob = client_s.bucket(bucket_name).blob(obj)
        if not blob.exists():
            continue
        described = json.loads(blob.download_as_text())
        recorded = (
            described.get("model"),
            described.get("output_dimensionality", described.get("dimensions")),
            described.get("task_type"),
        )
        if recorded != wanted:
            raise SystemExit(
                f"refusing to reuse {previous_ingest_uri}: its manifest at "
                f"{candidate} describes model/dimension/task_type {recorded}, "
                f"and this run embeds with {wanted}. Reusing it would mix two "
                f"vector spaces in one index. Pass PREVIOUS_INGEST_URI=\"\" to "
                f"embed the corpus from scratch, or point at an artifact built "
                f"in the same vector space."
            )
        print(f"reuse source verified: {candidate} describes {recorded}")
        return described

    raise SystemExit(
        f"refusing to reuse {previous_ingest_uri}: no manifest found beside it "
        f"(looked for {_manifest_candidates(previous_ingest_uri)}), so the vector "
        f"space it was built in cannot be established. Pass "
        f"PREVIOUS_INGEST_URI=\"\" for a full embed, or restore its manifest."
    )


def _load_chunks(chunks_path: str) -> list[dict[str, Any]]:
    """Stream-load chunks from the gzip-compressed JSONL artifact."""
    with gzip.open(chunks_path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _stage_reused_embeddings(
    project_id: str, previous_ingest_uri: str, base_path: str
) -> tuple[set[str], int]:
    """Verify and stream-deduplicate reusable embeddings from GCS into `base_path`."""
    client_s = storage.Client(project=project_id)
    if not _ingest_exists(client_s, previous_ingest_uri):
        # The default reuse path is a hint, not a promise: a corpus's first
        # ingest has nothing to reuse, and that is a full embed rather than
        # an error.
        print(f"no ingest at {previous_ingest_uri}: embedding from scratch")
        return set(), 0

    # The vector space is established BEFORE a single record is reused:
    # an id match alone does not make a stored embedding usable here.
    _verified_reuse_source(client_s, previous_ingest_uri)
    # Stream-decompress from GCS: the previous ingest is ~7-8 GB
    # decompressed, so loading it whole OOMs the component (hit on run 2).
    done: set[str] = set()
    reused = 0
    parts = previous_ingest_uri.replace("gs://", "").split("/", 1)
    blob = client_s.bucket(parts[0]).blob(parts[1])
    with blob.open("rb") as src:
        reader = gzip.open(src, "rt", encoding="utf-8") \
            if parts[1].endswith(".gz") else io.TextIOWrapper(src, encoding="utf-8")
        with reader as text, open(base_path, "w", encoding="utf-8") as out:
            for line in text:
                record = json.loads(line)
                if record["id"] in done:
                    continue
                done.add(record["id"])
                out.write(line)
                reused += 1
    print(f"reused {reused} embeddings from {previous_ingest_uri}")
    return done, reused


def _run_server_side_copy(
    *,
    project_id: str,
    previous_ingest_uri: str,
    ingest_path: str,
    manifest_path: str,
    n_total: int,
    data_fingerprint: str,
) -> None:
    """Copy a complete uncompressed reuse artifact via server-side GCS rewrite."""
    from services.mcp.retrieval.embed import (
        DOCUMENT_TASK_TYPE,
        EMBEDDING_MODEL,
        OUTPUT_DIMENSIONALITY,
    )

    started_fast = time.monotonic()
    client_s = storage.Client(project=project_id)
    total, unique = _stream_count(client_s, previous_ingest_uri)
    if total != n_total or len(unique) != n_total:
        raise SystemExit(
            f"previous ingest mismatch: {total} records / {len(unique)} unique "
            f"vs {n_total} chunks"
        )
    dst_uri = _path_to_gcs_uri(ingest_path)
    dst_bucket, dst_obj = dst_uri.replace("gs://", "", 1).split("/", 1)
    src_bucket, src_obj = previous_ingest_uri.replace("gs://", "", 1).split("/", 1)
    src_blob = client_s.bucket(src_bucket).blob(src_obj)
    dst_blob = client_s.bucket(dst_bucket).blob(dst_obj)
    dst_blob.rewrite(src_blob)  # server-side; no bytes through this pod
    elapsed_fast = time.monotonic() - started_fast
    manifest = {
        "chunks": n_total,
        "ingest": total,
        "new_embedded": 0,
        "data_fingerprint": data_fingerprint,
        "vector_space": {
            "model": EMBEDDING_MODEL,
            "dimensions": OUTPUT_DIMENSIONALITY,
            "task_type": DOCUMENT_TASK_TYPE,
        },
        "reuse_source": previous_ingest_uri,
        "retries": 0,
        "dimensions": OUTPUT_DIMENSIONALITY,
        "elapsed_seconds": round(elapsed_fast, 1),
        "path": "server-side copy",
    }
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"embed_chunks: {total} records via server-side copy in {elapsed_fast:.1f}s")


def _thread_local_client(
    thread_local: threading.local, project_id: str, location: str
) -> genai.Client:
    """One genai client per worker thread to avoid shared httpx deadlocks."""
    if not hasattr(thread_local, "client"):
        thread_local.client = genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
            http_options=types.HttpOptions(timeout=120_000),
        )
    return thread_local.client


def _request_batch_embeddings(
    client: genai.Client,
    texts: list[str],
    *,
    model: str,
    dimensions: int,
    task_type: str,
) -> tuple[list[Any], int]:
    """Call `embed_content` with bounded exponential backoff; return `(embeddings, retries)`."""
    batch_retries = 0
    config = types.EmbedContentConfig(
        output_dimensionality=dimensions,
        task_type=task_type,
    )
    for attempt in range(6):
        try:
            resp = client.models.embed_content(
                model=model,
                contents=texts,
                config=config,
            )
            return list(resp.embeddings or []), batch_retries
        except Exception as exc:
            batch_retries += 1
            if attempt == 5:
                raise SystemExit(f"embed batch failed after retries: {exc}") from exc
            time.sleep(2 ** attempt + random.uniform(0, 1))
    raise SystemExit("embed batch failed after retries")


def _watchdog_loop(stop_wd: threading.Event, state: dict[str, Any]) -> None:
    """Abort loudly if no embedding progress lands within 5 minutes."""
    while not stop_wd.wait(60):
        stalled = time.monotonic() - state["last_progress"]
        if stalled > 300:
            print(
                f"STALLED: no successful embed for {stalled/60:.1f} min; aborting",
                flush=True,
            )
            os._exit(1)


def _process_embed_batch(
    *,
    batch: list[dict[str, Any]],
    total_pending: int,
    thread_local: threading.local,
    project_id: str,
    location: str,
    new_path: str,
    lock: threading.Lock,
    state: dict[str, Any],
) -> None:
    """Embed one batch of pending chunks, verify vector shape, and append JSONL."""
    from services.mcp.retrieval.embed import (
        DOCUMENT_TASK_TYPE,
        EMBEDDING_MODEL,
        OUTPUT_DIMENSIONALITY,
        vector_search_record,
    )

    client = _thread_local_client(thread_local, project_id, location)
    embeddings, batch_retries = _request_batch_embeddings(
        client,
        [c["text"] for c in batch],
        model=EMBEDDING_MODEL,
        dimensions=OUTPUT_DIMENSIONALITY,
        task_type=DOCUMENT_TASK_TYPE,
    )
    if batch_retries:
        with lock:
            state["retries"] += batch_retries

    if len(embeddings) != len(batch):
        raise SystemExit(
            f"embed API returned {len(embeddings)} embeddings for "
            f"{len(batch)} inputs — refusing to silently drop chunks (ECC-38)"
        )
    records = [
        vector_search_record(c["chunk_id"], c["hadm_id"], list(e.values))
        for c, e in zip(batch, embeddings, strict=True)
    ]
    for rec in records:
        if len(rec["embedding"]) != OUTPUT_DIMENSIONALITY:
            raise SystemExit(f"bad dims for {rec['id']}: {len(rec['embedding'])}")

    with lock:
        state["last_progress"] = time.monotonic()
        with open(new_path, "a", encoding="utf-8") as out:
            for rec in records:
                out.write(json.dumps(rec) + "\n")
        state["embedded"] += len(records)
        if state["embedded"] % (BATCH_SIZE * 50) < BATCH_SIZE:
            rss_mib = _rss_mib()
            print(
                f"  …embedded {state['embedded']}/{total_pending} rss={rss_mib}MiB",
                flush=True,
            )


def _embed_pending_batches(
    *,
    pending: list[dict[str, Any]],
    project_id: str,
    location: str,
    workers: int,
    new_path: str,
    started: float,
) -> tuple[int, int]:
    """Run threaded batch embedding with watchdog monitoring; return `(embedded, retries)`."""
    lock = threading.Lock()
    state: dict[str, Any] = {"embedded": 0, "retries": 0, "last_progress": started}
    thread_local = threading.local()
    stop_wd = threading.Event()
    threading.Thread(
        target=_watchdog_loop, args=(stop_wd, state), daemon=True
    ).start()

    batches = [pending[i:i + BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _process_embed_batch,
                    batch=batch,
                    total_pending=len(pending),
                    thread_local=thread_local,
                    project_id=project_id,
                    location=location,
                    new_path=new_path,
                    lock=lock,
                    state=state,
                )
                for batch in batches
            ]
            for future in as_completed(futures):
                future.result()
    finally:
        stop_wd.set()
    return state["embedded"], state["retries"]


def _merge_scratch_to_ingest(base_path: str, new_path: str, ingest_path: str) -> None:
    """Stream-merge reused and newly embedded scratch JSONL files into `ingest_path`."""
    with open(ingest_path, "w", encoding="utf-8") as out:
        # Stream line-by-line: the base file is ~3 GB, and handle.read() would
        # load it all into memory (an OOM risk against the container limit).
        if os.path.exists(base_path):
            with open(base_path, encoding="utf-8") as handle:
                out.writelines(handle)
        # new_path only exists when there were pending chunks to embed; on a
        # full-reuse run (pending == 0) it is never created (hit on run 7).
        if os.path.exists(new_path):
            with open(new_path, encoding="utf-8") as handle:
                out.writelines(handle)


def _verify_ingest_file(ingest_path: str, n_total: int) -> tuple[int, int]:
    """Stream-verify final ingest record count and unique id count match `n_total`."""
    total = 0
    unique: set[str] = set()
    with open(ingest_path, encoding="utf-8") as handle:
        for line in handle:
            total += 1
            unique.add(json.loads(line)["id"])
    if total != n_total or len(unique) != n_total:
        raise SystemExit(
            f"ingest mismatch: {total} records / {len(unique)} unique vs {n_total} chunks"
        )
    return total, len(unique)


def run_embed_chunks(
    *,
    project_id: str,
    location: str,
    chunks_path: str,
    previous_ingest_uri: str,
    ingest_path: str,
    manifest_path: str,
    workers: int,
    data_fingerprint: str = "",
) -> None:
    from services.mcp.retrieval.embed import (
        DOCUMENT_TASK_TYPE,
        EMBEDDING_MODEL,
        OUTPUT_DIMENSIONALITY,
        datapoint_id,
    )

    chunks = _load_chunks(chunks_path)
    n_total = len(chunks)
    print(f"chunks: {n_total}")

    # Scratch in a private temp directory (local disk), NOT next to ingest_path:
    # ingest_path lives on the GCS FUSE mount and run 6 showed ~35 GB of slow
    # network I/O from writing .base/.new there. Copy the final file to
    # ingest_path once.
    done: set[str] = set()
    reused = 0
    started = time.monotonic()

    with tempfile.TemporaryDirectory() as tmp_dir:
        base_path = os.path.join(tmp_dir, "ingest.base")  # reused embeddings (deduped)
        new_path = os.path.join(tmp_dir, "ingest.new")    # freshly embedded records

        if previous_ingest_uri:
            done, reused = _stage_reused_embeddings(
                project_id, previous_ingest_uri, base_path
            )

        pending = [c for c in chunks if datapoint_id(c["chunk_id"]) not in done]
        print(f"pending embed: {len(pending)}")

        # FULL-REUSE FAST PATH: nothing left to embed, so skip the 9 GB
        # download-to-/tmp + GCS-FUSE re-upload that run 8 showed takes ~10 min of
        # pure I/O. Instead do a server-side GCS copy straight to the output object.
        if previous_ingest_uri and not pending and not previous_ingest_uri.endswith(".gz"):
            _run_server_side_copy(
                project_id=project_id,
                previous_ingest_uri=previous_ingest_uri,
                ingest_path=ingest_path,
                manifest_path=manifest_path,
                n_total=n_total,
                data_fingerprint=data_fingerprint,
            )
            return

        embedded, retries = _embed_pending_batches(
            pending=pending,
            project_id=project_id,
            location=location,
            workers=workers,
            new_path=new_path,
            started=started,
        )
        elapsed = time.monotonic() - started
        _merge_scratch_to_ingest(base_path, new_path, ingest_path)

    total, unique_count = _verify_ingest_file(ingest_path, n_total)
    manifest = {
        "chunks": n_total,
        "ingest": total,
        "unique_ids": unique_count,
        "reused": reused,
        "new_embedded": embedded,
        "data_fingerprint": data_fingerprint,
        "vector_space": {
            "model": EMBEDDING_MODEL,
            "dimensions": OUTPUT_DIMENSIONALITY,
            "task_type": DOCUMENT_TASK_TYPE,
        },
        "reuse_source": previous_ingest_uri,
        "retries": retries,
        "dimensions": OUTPUT_DIMENSIONALITY,
        "elapsed_seconds": round(elapsed, 1),
    }
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"embed_chunks: {total} records ({embedded} new, {reused} reused) in {elapsed/60:.1f} min")


@component(
    base_image=RAG_IMAGE,
    packages_to_install=["google-genai", "google-cloud-storage"],
)
def embed_chunks(
    project_id: str,
    location: str,
    chunks: dsl.Input[dsl.Artifact],
    previous_ingest_uri: str,
    workers: int,
    ingest: dsl.Output[dsl.Artifact],
    manifest: dsl.Output[dsl.Artifact],
    data_fingerprint: str = "",
) -> None:
    """KFP component: embed chunks and emit the Vector Search ingest artifact."""
    from pipelines.components.embed_chunks import run_embed_chunks

    run_embed_chunks(
        project_id=project_id,
        location=location,
        chunks_path=chunks.path,
        previous_ingest_uri=previous_ingest_uri,
        ingest_path=ingest.path,
        manifest_path=manifest.path,
        workers=workers,
        data_fingerprint=data_fingerprint,
    )
