"""Bounded OpenAI chat collection with a transactional resume journal."""
import fcntl
import json
import os
import sqlite3
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .io import json_line, read_rows, sha256_file, write_rows

MAX_REPLY_BYTES = 2_000_000


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_json(url, payload, timeout, *, dry_run=False):
    parsed = urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Expected an HTTP(S) endpoint without credentials, query or fragment")
    headers = {"Content-Type": "application/json"}
    key = None if dry_run else os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    opener = build_opener(NoRedirect(), ProxyHandler({}))
    request = Request(url, data=json_line(payload).encode(), headers=headers)
    with opener.open(request, timeout=timeout) as response:
        body = response.read(MAX_REPLY_BYTES + 1)
        if len(body) > MAX_REPLY_BYTES:
            raise ValueError("Endpoint response exceeds the byte cap")
        return json.loads(body)


def make_payload(row, model, profile, max_tokens):
    payload = {
        "model": model, "messages": row["messages"], "n": 1, "stream": False,
        "max_tokens": max_tokens, "temperature": 0,
    }
    if profile == "hy4":
        payload["chat_template_kwargs"] = {"reasoning_effort": "high" if row["think"] else "no_think"}
    return payload


def complete(url, payload, timeout, attempts, *, dry_run):
    for attempt in range(attempts):
        try:
            reply = post_json(url, payload, timeout, dry_run=dry_run)
            break
        except HTTPError as exc:
            with exc:
                status = exc.code
            if status not in {408, 429, 500, 502, 503, 504} or attempt + 1 == attempts:
                raise RuntimeError(f"Chat completion failed with HTTP {status}") from None
        except (URLError, TimeoutError, ConnectionError) as exc:
            if attempt + 1 == attempts:
                raise RuntimeError(f"Chat completion transport failed ({type(exc).__name__})") from None
        time.sleep(0.25 * (2 ** attempt))

    try:
        choice = reply["choices"][0]
        message = choice["message"]
        usage = reply.get("usage") or {}
        reason = choice["finish_reason"]
        if not isinstance(reason, str) or not reason:
            raise ValueError("Malformed OpenAI-compatible finish reason")
        result = {
            "content": message.get("content"),
            "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
            "finish_reason": reason,
            "tool_calls": bool(message.get("tool_calls") or message.get("function_call")),
            "refusal": bool(message.get("refusal")),
            "completion_tokens": usage.get("completion_tokens"),
        }
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ValueError("Malformed OpenAI-compatible response") from None
    return result


class StubHandler(BaseHTTPRequestHandler):
    """Deterministic fake response for a dry run with no upstream traffic."""

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        response = json_line({
            "model": request["model"],
            "choices": [{"finish_reason": "stop", "message": {"content": "Final answer: 42"}}],
            "usage": {"completion_tokens": 5},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, *args):
        pass


@contextmanager
def fake_endpoint(handler=StubHandler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        finally:
            server.shutdown()
            thread.join()


def jobs(pool, done, args, codec):
    seen = set()
    for row in read_rows(pool):
        prompt_id = row["id"]
        if prompt_id in seen:
            raise ValueError(f"Duplicate pool ID {prompt_id}")
        seen.add(prompt_id)
        if (prompt_id in done or (args.splits and row["split"] not in args.splits)
                or (args.buckets and row["bucket"] not in args.buckets)):
            continue
        row["think"] = args.profile == "hy4" and row["think"]
        limit = args.max_tokens
        if codec:
            if any(codec.has_controls(message["content"]) for message in row["messages"]):
                yield row, -1
                continue
            prefix = codec.encode(codec.render(row, generation=True))
            limit = min(limit, args.sequence_length - len(prefix) - 1)
        yield row, limit


def collect(args, url, codec=None):
    if args.journal.resolve() in {args.output.resolve(), args.pool.resolve()}:
        raise ValueError("Journal, pool and output must have distinct paths")
    if args.output.resolve() == args.pool.resolve():
        raise ValueError("Output must differ from the prompt pool")
    args.journal.parent.mkdir(parents=True, exist_ok=True)
    config = json_line({
        "pool": sha256_file(args.pool), "model": args.model, "profile": args.profile,
        "endpoint": "dry-run" if args.dry_run else url, "teacher": args.teacher,
        "max_tokens": args.max_tokens, "sequence_length": args.sequence_length,
        "tokenizer": codec.fingerprint if codec else None, "dry_run": args.dry_run,
    })
    lock_path = args.journal.with_suffix(args.journal.suffix + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another collector owns this journal") from None
        with closing(sqlite3.connect(args.journal)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS run (config TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, row TEXT NOT NULL)")
            previous = db.execute("SELECT config FROM run").fetchone()
            if previous is None:
                db.execute("INSERT INTO run VALUES (?)", (config,))
                db.commit()
            elif previous[0] != config:
                raise ValueError("Journal settings differ. Resume with the original settings or use a new journal.")
            done = {row[0] for row in db.execute("SELECT id FROM results")}
            source = jobs(args.pool, done, args, codec)
            try:
                collected = collect_pending(args, db, url, source)
            finally:
                write_rows(args.output, (json.loads(row[0]) for row in
                                         db.execute("SELECT row FROM results ORDER BY id")))
    return {"new": collected, "previous": len(done)}


def save_result(db, row, result, args):
    record = {**row, "completion": result, "teacher": args.teacher,
              "model": args.model, "profile": args.profile, "dry_run": args.dry_run}
    with db:
        db.execute("INSERT INTO results VALUES (?, ?)", (row["id"], json_line(record)))


def collect_pending(args, db, url, source):
    pending = {}
    scheduled = 0
    completed = 0
    exhausted = False
    with ThreadPoolExecutor(max_workers=args.clients) as executor:
        while pending or not exhausted:
            while not exhausted and len(pending) < args.clients:
                if args.max_new is not None and scheduled >= args.max_new:
                    exhausted = True
                    break
                task = next(source, None)
                if task is None:
                    exhausted = True
                    break
                row, limit = task
                if limit <= 0:
                    save_result(db, row, {"finish_reason": "prompt_too_long_or_control_token"}, args)
                    completed += 1
                    continue
                payload = make_payload(row, args.model, args.profile, limit)
                future = executor.submit(
                    complete, url, payload, args.timeout, args.attempts, dry_run=args.dry_run
                )
                pending[future] = row
                scheduled += 1
            if pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                errors = []
                for future in finished:
                    row = pending.pop(future)
                    try:
                        result = future.result()
                    except (RuntimeError, ValueError) as exc:
                        errors.append(f"{row['id']}: {exc}")
                    else:
                        save_result(db, row, result, args)
                        completed += 1
                if errors:
                    # Stop scheduling. Save the small in-flight batch that succeeds.
                    for future, row in pending.items():
                        try:
                            result = future.result()
                        except (RuntimeError, ValueError):
                            continue
                        save_result(db, row, result, args)
                    raise RuntimeError(errors[0])
    return completed
