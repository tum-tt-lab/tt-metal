# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Batch loading on other machines: loader servers (e.g. JURECA CPU nodes) feed the training process over TCP.

The device node has too few CPU cores to decode and augment ImageNet as fast as 8+ chips train. Here S loader
servers (one per CPU node) each run data.Loader-s with shard (k, S): server k makes batches k, k + S, k + 2S, ...
of every pass. The trainer's RemoteLoader asks all servers for a pass and yields their batches in order, so a run
sees exactly the batches local workers would make (data.py: a batch is a pure function of seed, epoch and index).

Rendezvous through a shared directory (the sbatch uses <run dir>/loaders-<job id>):

1. the trainer writes spec.json (connect()): dataset, batch size, seed, patch layout, and the loaders by name
   (split, augment, mixup);
2. each server (main() below) reads it, builds its loaders (their workers fork before any thread starts), listens
   on an ephemeral port and writes server-<k>.addr ("host port");
3. for each pass the trainer opens one connection per server and sends {token, loader, op, arg}; the server streams
   that pass's batches of its shard, then an end frame. Closing the connection abandons the pass.

Frames: an 8-byte length, a JSON header, then the raw bytes of the header's arrays. No pickle, and every request must
carry the job's LOADER_TOKEN (the sbatch draws it), so other users on the network can neither run code in the job nor
read its data.

numpy, torch and PIL only, no ttnn: the CPU nodes cannot import ttnn (built against a newer glibc). patchify comes from
ttml/models/vit/inputs.py, loaded by path for the same reason.

Server (normally started by train_vit.sbatch, once per CPU node):
    python remote_loader.py --dir RUN_DIR/loaders-JOB --rank K --world S [--host IP] [--workers N]
"""

from __future__ import annotations

import argparse
import functools
import hmac
import importlib.util
import json
import os
import queue
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

TOKEN_ENV = "LOADER_TOKEN"
INPUTS_PY = Path(__file__).resolve().parents[2] / "ttml" / "ttml" / "models" / "vit" / "inputs.py"
MAX_REQUEST = 1 << 16  # bytes; requests are small JSON objects
_LEN = struct.Struct("!Q")


# ---------------------------------------------------------------- frames


def _recv_into(sock: socket.socket, view: memoryview) -> None:
    while view.nbytes:
        n = sock.recv_into(view)
        if n == 0:
            raise ConnectionError("connection closed by the peer")
        view = view[n:]


def _recv_header(sock: socket.socket, limit: int | None = None) -> dict:
    size = bytearray(_LEN.size)
    _recv_into(sock, memoryview(size))
    (n,) = _LEN.unpack(size)
    if limit is not None and n > limit:
        raise ValueError(f"header of {n} bytes (limit {limit})")
    buf = bytearray(n)
    _recv_into(sock, memoryview(buf))
    return json.loads(buf)


def _send_header(sock: socket.socket, header: dict) -> None:
    raw = json.dumps(header).encode()
    sock.sendall(_LEN.pack(len(raw)) + raw)


def _send_batch(sock: socket.socket, batch: data.Batch) -> None:
    arrays = {k: np.ascontiguousarray(v) for k, v in batch._asdict().items() if isinstance(v, np.ndarray)}
    scalars = {k: v for k, v in batch._asdict().items() if k not in arrays}
    _send_header(sock, {"arrays": [[k, a.dtype.str, a.shape] for k, a in arrays.items()], "scalars": scalars})
    for a in arrays.values():
        if a.nbytes:
            sock.sendall(memoryview(a).cast("B"))


def _recv_batch(sock: socket.socket, header: dict) -> data.Batch:
    fields = dict(header["scalars"])
    for name, dtype, shape in header["arrays"]:
        a = np.empty(shape, dtype=np.dtype(dtype))
        if a.nbytes:
            _recv_into(sock, memoryview(a).cast("B"))
        fields[name] = a
    return data.Batch(**fields)


# ---------------------------------------------------------------- trainer side


class _Stream:
    """One server's part of a pass: a thread receives its batches into a bounded queue."""

    _END = object()
    _SHUT_RDWR = socket.SHUT_RDWR  # close() may run at interpreter exit, when module globals are already gone

    def __init__(self, addr: tuple[str, int], request: dict, depth: int) -> None:
        self.sock = socket.create_connection(addr)
        _send_header(self.sock, request)
        self.queue: queue.Queue = queue.Queue(depth)
        self.closed = threading.Event()
        self.addr = addr
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self) -> None:
        try:
            while True:
                header = _recv_header(self.sock)
                if "error" in header:
                    raise RuntimeError(f"loader server {self.addr[0]}:{self.addr[1]} failed:\n{header['error']}")
                item = self._END if header.get("end") else _recv_batch(self.sock, header)
                self._put(item)
                if item is self._END:
                    return
        except Exception as e:  # noqa: BLE001 (handed to the consumer)
            if not self.closed.is_set():
                self._put(e)

    def _put(self, item) -> None:
        while not self.closed.is_set():
            try:
                self.queue.put(item, timeout=0.5)
                return
            except queue.Full:
                pass

    def get(self) -> data.Batch | None:
        """The next batch; None at the end of the pass."""
        item = self.queue.get()
        if isinstance(item, Exception):
            raise item
        return None if item is self._END else item

    def close(self) -> None:
        self.closed.set()
        try:
            self.sock.shutdown(self._SHUT_RDWR)  # unblocks the receiving thread
        except OSError:
            pass
        self.sock.close()


class RemoteLoader:
    """A data.Loader (epoch(), in_order()) whose batches come from the loader servers' loader `name`.

    A pass starts on the servers when epoch() / in_order() is called; up to `depth` batches per server wait in memory.
    """

    def __init__(self, servers: list[tuple[str, int]], name: str, token: str, depth: int = 2) -> None:
        self.servers, self.name, self.token, self.depth = servers, name, token, depth

    def epoch(self, epoch: int) -> Iterator[data.Batch]:
        return self._run("epoch", epoch)

    def in_order(self, max_batches: int = 0) -> Iterator[data.Batch]:
        return self._run("in_order", max_batches)

    def _run(self, op: str, arg: int) -> Iterator[data.Batch]:
        request = {"token": self.token, "loader": self.name, "op": op, "arg": arg}
        streams = []
        try:
            for addr in self.servers:
                streams.append(_Stream(addr, request, self.depth))
        except BaseException:
            for s in streams:
                s.close()
            raise
        return self._merge(streams)

    @staticmethod
    def _merge(streams: list[_Stream]) -> Iterator[data.Batch]:
        """Batch i comes from server i % S; the first end frame in that order ends the pass."""
        try:
            i = 0
            while (batch := streams[i % len(streams)].get()) is not None:
                yield batch
                i += 1
        finally:
            for s in streams:
                s.close()


def connect(rendezvous: Path, servers: int, spec: dict, timeout: float = 900.0) -> dict[str, RemoteLoader]:
    """Publish spec (see the module docstring) to the servers, wait for their addresses; one RemoteLoader per loader."""
    token = os.environ.get(TOKEN_ENV)
    if not token:
        raise RuntimeError(f"remote loading needs ${TOKEN_ENV} (train_vit.sbatch sets it)")
    rendezvous.mkdir(parents=True, exist_ok=True)
    tmp = rendezvous / "spec.json.tmp"
    tmp.write_text(json.dumps(spec, indent=1))
    os.replace(tmp, rendezvous / "spec.json")  # servers never read a partial spec
    paths = [rendezvous / f"server-{k}.addr" for k in range(servers)]
    t0 = time.time()
    while not all(p.exists() for p in paths):
        if time.time() - t0 > timeout:
            missing = [p.name for p in paths if not p.exists()]
            raise TimeoutError(f"loader servers not up after {timeout:.0f} s: no {', '.join(missing)} in {rendezvous}")
        time.sleep(1.0)
    addrs = []
    for p in paths:
        host, port = p.read_text().split()
        addrs.append((host, int(port)))
    print(f"remote loading: {servers} server(s) " + " ".join(f"{h}:{p}" for h, p in addrs)
          + f" (up after {time.time() - t0:.0f} s)", flush=True)  # fmt: skip
    return {name: RemoteLoader(addrs, name, token) for name in spec["loaders"]}


# ---------------------------------------------------------------- server side


def _load_inputs_module():
    """ttml/models/vit/inputs.py without importing the ttml package (which imports ttnn)."""
    spec = importlib.util.spec_from_file_location("vit_inputs", INPUTS_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_loaders(spec: dict, rank: int, world: int, workers: int, eval_workers: int, prefetch: int):
    """The server's shard of every loader in spec. The first loader is the training one and gets `workers`."""
    import cifar10
    import imagenet

    dataset_cls = {"cifar10": cifar10.CIFAR10, "imagenet": imagenet.ImageNet}[spec["dataset"]]
    data_dir = Path(spec["data_dir"]) if spec["data_dir"] else None
    prepare = functools.partial(_load_inputs_module().patchify, config=SimpleNamespace(**spec["layout"]))
    if spec.get("bf16"):  # train_vit --input fp32 --host-bf16 loader
        prepare = functools.partial(data.then_bf16, prepare)
    reads = {"read_threads": spec["read_threads"]} if spec["dataset"] == "imagenet" and "read_threads" in spec else {}
    loaders = {}
    for i, (name, ls) in enumerate(spec["loaders"].items()):
        loaders[name] = data.Loader(
            dataset_cls(ls["split"], data_dir, **reads),
            spec["batch_size"],
            prepare,
            workers=workers if i == 0 else eval_workers,
            seed=spec["seed"],
            augment=ls["augment"],
            mixup=ls["mixup"],
            shard=(rank, world),
            prefetch=prefetch,
            host_float=spec.get("host_float", False),  # train_vit --input fp32
            mix_groups=spec.get("mix_groups", 1),  # and --mixup-partner
        )
    return loaders


class Server:
    def __init__(self, loaders: dict[str, data.Loader], token: str, rank: int) -> None:
        self.loaders, self.token, self.rank = loaders, token, rank
        self.locks = {name: threading.Lock() for name in loaders}  # one pass per loader at a time

    def handle(self, conn: socket.socket, peer) -> None:
        with conn:
            try:
                req = _recv_header(conn, MAX_REQUEST)
                if not hmac.compare_digest(str(req.get("token", "")), self.token):
                    print(f"server {self.rank}: rejected a request from {peer[0]} (bad token)", flush=True)
                    _send_header(conn, {"error": "bad token"})
                    return
                name, op, arg = req["loader"], req["op"], int(req["arg"])
                if name not in self.loaders or op not in ("epoch", "in_order"):
                    raise ValueError(f"unknown loader {name!r} or op {op!r}")
            except Exception:  # noqa: BLE001 (a bad request ends only its connection)
                traceback.print_exc()
                return
            with self.locks[name]:  # waits for an abandoned pass of this loader to notice its closed connection
                t, n, images = time.time(), 0, 0
                batches = getattr(self.loaders[name], op)(arg)
                try:
                    for b in batches:
                        _send_batch(conn, b)
                        n, images = n + 1, images + len(b.labels)
                    _send_header(conn, {"end": True})
                    status = "done"
                except (BrokenPipeError, ConnectionError):
                    status = "abandoned by the trainer"
                except Exception:  # noqa: BLE001 (reported to the trainer, which raises it)
                    err = traceback.format_exc()
                    print(err, flush=True)
                    try:
                        _send_header(conn, {"error": err})
                    except OSError:
                        pass
                    status = "failed"
                finally:
                    batches.close()
                dt = time.time() - t
                print(f"server {self.rank}: {name} {op}({arg}) {status}: {n} batches, {images} images in {dt:.0f} s "
                      f"({images / max(dt, 1e-9):.0f} img/s)", flush=True)  # fmt: skip

    def serve(self, host: str, addr_file: Path) -> None:
        listener = socket.create_server((host, 0), backlog=64)
        port = listener.getsockname()[1]
        tmp = addr_file.with_suffix(".tmp")
        tmp.write_text(f"{host} {port}\n")
        os.replace(tmp, addr_file)
        print(f"server {self.rank}: listening on {host}:{port}", flush=True)
        while True:
            conn, peer = listener.accept()
            threading.Thread(target=self.handle, args=(conn, peer), daemon=True).start()


def main() -> None:
    p = argparse.ArgumentParser(description="ViT loader server (see the module docstring)")
    p.add_argument("--dir", type=Path, required=True, help="rendezvous directory (spec.json, server-<rank>.addr)")
    p.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    p.add_argument("--world", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    p.add_argument("--host", default=None, help="address to listen on and publish (default: this host's name)")
    p.add_argument(
        "--workers",
        type=int,
        default=len(os.sched_getaffinity(0)) // int(os.environ.get("SLURM_NTASKS_PER_NODE", 1)),
        help="worker processes of the training loader (default: this node's CPUs / servers per node)",
    )
    p.add_argument("--eval-workers", type=int, default=16, help="worker processes of each eval loader")
    p.add_argument("--prefetch", type=int, default=1, help="batches in flight per worker")
    args = p.parse_args()
    token = os.environ.get(TOKEN_ENV)
    if not token:
        sys.exit(f"${TOKEN_ENV} is not set")
    # The sbatch stops the servers with SIGTERM once training ends: that is a normal exit (Slurm kills the workers).
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    host = args.host or socket.gethostbyname(socket.gethostname())
    spec_path = args.dir / "spec.json"
    print(f"server {args.rank}/{args.world} on {socket.gethostname()}: waiting for {spec_path}", flush=True)
    while not spec_path.exists():
        time.sleep(1.0)
    spec = json.loads(spec_path.read_text())
    t = time.time()
    loaders = build_loaders(spec, args.rank, args.world, args.workers, args.eval_workers, args.prefetch)
    print(f"server {args.rank}: loaders {', '.join(loaders)} ready in {time.time() - t:.0f} s "
          f"({args.workers} training workers)", flush=True)  # fmt: skip
    Server(loaders, token, args.rank).serve(host, args.dir / f"server-{args.rank}.addr")


if __name__ == "__main__":
    main()
