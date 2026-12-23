"""PR-00 baseline manifest for Qwen4 tiered-QSA; builder and tests.

One immutable BaselineRow is produced per attempt from basalt-bench -o json, a refused preflight, or a failed log.
The report schema follows src/program/bench_report.cpp. No engine, GPU, network or human output parsing here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unittest
from dataclasses import FrozenInstanceError, dataclass, replace

BASELINE_SEED = 5070
BASELINE_FORMATS = frozenset({"nvfp4", "int8"})
BASELINE_BACKINGS = frozenset({"ram", "disk"})
BASELINE_DECODE_FIXTURES = ("conv", "struct", "prose")
BASELINE_FIXTURE_NAMES = BASELINE_DECODE_FIXTURES + ("prefill",)
BASELINE_FIXTURE_SHA256 = {
    "conv": "d11820f93433545689cb29d964b924bb8dccae38ce3513ae07c8e33352705ca0",
    "struct": "e18d5aa0114ed9669ad552c7762a657b2e8dca2b2a87cd3715b60af1bd76350f",
    "prose": "0677b11b48ba92d4aedcfa19fb1b4cb33c20fb560b8e72f0fcd4a7e8a410521f",
    "prefill": "90c2ed956c20d970fc6086c668f510c1e4e51a301fcb9e2c29e1159bd7108252",
}
BASELINE_DEFAULT_SIZING_WIDTH = 8
BASELINE_PREFILL_DEPTHS = (16384, 65536)
BASELINE_PLACEMENTS = frozenset({"fixed", "auto"})
BASELINE_REFUSAL_ALLOWLIST = (
    "memory plan refuses this context",
    "unsupported disk flag",
    "insufficient RAM above reserve",
    "insufficient VRAM above reserve",
    "insufficient disk space above reserve",
    "no valid preflight plan",
)
BASELINE_PREFILL_PARTS = (6, 16647, 19)
BASELINE_PREFILL_NONCE = 4
BASELINE_PREFILL_PROMPT_TOKENS = {16384: 16676, 65536: 66617}
BASELINE_PREFILL_MAX_NEW = {16384: 32, 65536: 1}
BASELINE_DECODE_PROMPT_TOKENS = {"conv": 38, "struct": 98, "prose": 19}
BASELINE_DECODE_MAX_NEW = {"conv": 1200, "struct": 8192, "prose": 1200}
BASELINE_FIXTURE_MAX_ID = 248069
BASELINE_MIN_CONTEXT = 66618
BASELINE_MAX_WINDOW_WIDTH = 32
BASELINE_GLUE_MAX_T = 8
BASELINE_DEFAULT_SUFFIX_DRAFT = 3
BASELINE_KV_PAGE_CELLS = 4
BASELINE_KV_RESIDENT_FLOOR = 20480
BASELINE_KV_WINDOW_BLOCKS_PER_ROW = 514
MANIFEST_SCHEMA = "basalt-qsa-baseline-v1"
SYNTHETIC_MODEL = "/synthetic/models/fixture pack.basalt"
SYNTHETIC_DRAFT_LOG = "/synthetic/work dir/draft.log"
SYNTHETIC_DISK = "/synthetic/disk dir"

_TOP_KEYS = frozenset({
    "engine_version", "commit", "build_type", "cuda_toolkit", "power_limit", "repetitions", "seed",
    "driver", "cuda_driver", "gpus", "model", "engine_info", "peer_tier", "engine_args", "lossy",
    "summary", "results",
})
_GPU_KEYS = frozenset({"name", "power_limit_w", "power_max_w", "sm_mhz", "mem_mhz"})
_PREFILL_KEYS = frozenset({
    "repetition", "test", "depth_tokens", "prompt_tokens", "reused_tokens", "prompt_ms", "wall_s",
    "first_token_s", "wall_tok_s", "engine_tok_s", "sm_mhz_after", "mem_mhz_after",
})
_DECODE_KEYS = frozenset({
    "repetition", "test", "tok_s", "tokens", "decode_ms", "drafted", "accepted", "acceptance_pct",
    "tokens_per_pass", "mean_draft_len", "finish", "hit_pct", "hits", "lookups", "windows", "mean_t",
    "tokens_per_window", "ms_per_window", "passes_per_s", "mix_verify_ms", "verify_ms_by_t",
    "window_share_by_t", "sm_mhz_after", "mem_mhz_after",
})
_SUMMARY_PREFILL_KEYS = frozenset({"test", "tok_s_mean", "tok_s_stddev"})
_SUMMARY_DECODE_KEYS = frozenset({"test", "tok_s_mean", "tok_s_stddev", "accept_pct_mean", "draft_len_mean"})
_DECODE_TEST = re.compile(r"tg (conv|struct|prose)")
_PREFILL_TEST = re.compile(r"pp([1-9][0-9]*)")
_ENGINE_VERSION = r"(?:unknown|[0-9]+(?:\.[0-9]+)*(?:[-+][A-Za-z0-9.-]{1,20})?)"
_BUILD_TYPE = r"(?:unknown|Release|Debug|RelWithDebInfo|MinSizeRel)"
_TOOLKIT_VERSION = r"(?:unknown|[0-9]+(?:\.[0-9]+)*)"
_DRIVER_VERSION = r"(?:unknown|[0-9]+(?:\.[0-9]+)*)"
_POWER_LIMIT = r"(?:unknown|[1-9][0-9]{0,5} W)"
_GPU_NAME = r"[A-Za-z0-9][A-Za-z0-9 .,+()_-]{0,79}"
_FINISHES = frozenset({"length", "stop"})


def _text(v, path, *, max_len=200, allow_empty=False, no_path=False, pattern=None):
    if type(v) is not str:
        raise ValueError(f"{path} must be a string")
    if not allow_empty and not v.strip():
        raise ValueError(f"{path} must not be empty")
    if len(v) > max_len:
        raise ValueError(f"{path} is too long")
    if any(ord(c) < 0x20 or ord(c) == 0x7f for c in v):
        raise ValueError(f"{path} has control characters")
    if no_path and ("/" in v or "\\" in v or v.startswith("~") or re.match(r"^[A-Za-z]:", v)):
        raise ValueError(f"{path} must not contain a path")
    if pattern is not None and re.fullmatch(pattern, v) is None:
        raise ValueError(f"{path} has an invalid form")
    return v


def _reason(v):
    if type(v) is not str or v not in BASELINE_REFUSAL_ALLOWLIST:
        raise ValueError("refusal reason must be a documented baseline refusal code")
    return v


def _int(v, path, *, minimum=None):
    if type(v) is not int:
        raise ValueError(f"{path} must be an integer")
    if minimum is not None and v < minimum:
        raise ValueError(f"{path} must be >= {minimum}")
    return v


def _num(v, path, *, minimum=None, maximum=None, positive=False):
    if type(v) not in (int, float):
        raise ValueError(f"{path} must be a number")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{path} must be finite")
    if positive and not f > 0:
        raise ValueError(f"{path} must be > 0")
    if minimum is not None and f < minimum:
        raise ValueError(f"{path} must be >= {minimum}")
    if maximum is not None and f > maximum:
        raise ValueError(f"{path} must be <= {maximum}")
    return f


def _fixture_map(value, path):
    if value is None:
        return ()
    if type(value) is dict:
        items = list(value.items())
    elif type(value) in (tuple, list):
        items = list(value)
    else:
        raise ValueError(f"{path} must map fixture names to SHA256 digests")
    if len(items) > 16:
        raise ValueError(f"{path} has too many fixtures")
    out = []
    seen = set()
    for item in items:
        if type(item) not in (tuple, list) or len(item) != 2:
            raise ValueError(f"{path} entries must be fixture and SHA256 pairs")
        name, digest = item
        if type(name) is not str or type(digest) is not str:
            raise ValueError(f"{path} entries must be strings")
        if len(name) > 16 or len(digest) > 128:
            raise ValueError(f"{path} entry is too long")
        if any(ord(c) < 0x20 or ord(c) == 0x7f for c in name + digest) or "/" in name or "\\" in name:
            raise ValueError(f"{path} has invalid characters")
        if name in seen:
            raise ValueError(f"{path} repeats fixture {name!r}")
        seen.add(name)
        out.append((name, digest))
    return tuple(sorted(out))


def _fixture_sha256(observation):
    before = dict(observation.fixture_sha256_before)
    after = dict(observation.fixture_sha256_after)
    names = set(BASELINE_FIXTURE_SHA256)
    if not before or not after:
        raise ValueError("successful observation needs captured fixture SHA256s before and after")
    for phase, hashes in (("before", before), ("after", after)):
        if set(hashes) != names:
            raise ValueError(f"fixture SHA256s {phase} must cover all four selected inputs")
        for name in BASELINE_FIXTURE_NAMES:
            digest = hashes[name]
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"fixture SHA256 {name} {phase} is not a lowercase SHA256")
            if digest != BASELINE_FIXTURE_SHA256[name]:
                raise ValueError(f"fixture SHA256 {name} {phase} does not match the pinned fixture")
    return tuple((name, before[name]) for name in BASELINE_FIXTURE_NAMES)


def _exact_keys(value, path, keys):
    if type(value) is not dict:
        raise ValueError(f"{path} must be an object")
    missing = sorted(set(keys) - set(value))
    extra = sorted(set(value) - set(keys))
    if missing or extra:
        raise ValueError(f"{path} keys: missing {missing}, unknown {extra}")


def _close(a, b, *, rel=1e-3, abs_=1e-9):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def _no_constant(token):
    raise ValueError(f"non-finite JSON constant {token}")


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _read_json(text):
    if type(text) is not str or not text.strip():
        raise ValueError("empty report")
    try:
        doc = json.loads(text, parse_constant=_no_constant, object_pairs_hook=_no_duplicates)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON report: {exc}") from None
    if type(doc) is not dict:
        raise ValueError("report must be a JSON object")
    return doc


@dataclass(frozen=True, slots=True)
class GpuInfo:
    name: str
    power_limit_w: float
    power_max_w: float
    sm_mhz: int
    mem_mhz: int

    def _as_dict(self):
        return {"name": self.name, "power_limit_w": self.power_limit_w, "power_max_w": self.power_max_w,
                "sm_mhz": self.sm_mhz, "mem_mhz": self.mem_mhz}


@dataclass(frozen=True, slots=True)
class PrefillSample:
    test: str
    depth_tokens: int
    prompt_tokens: int
    reused_tokens: int
    prompt_ms: float
    wall_s: float
    first_token_s: float
    wall_tok_s: float
    engine_tok_s: float
    sm_mhz_after: int
    mem_mhz_after: int

    def _as_dict(self):
        return {"test": self.test, "depth_tokens": self.depth_tokens, "prompt_tokens": self.prompt_tokens,
                "reused_tokens": self.reused_tokens, "prompt_ms": self.prompt_ms, "wall_s": self.wall_s,
                "first_token_s": self.first_token_s, "wall_tok_s": self.wall_tok_s,
                "engine_tok_s": self.engine_tok_s, "sm_mhz_after": self.sm_mhz_after,
                "mem_mhz_after": self.mem_mhz_after}


@dataclass(frozen=True, slots=True)
class DecodeSample:
    test: str
    tok_s: float
    tokens: int
    decode_ms: float
    drafted: int
    accepted: int
    acceptance_pct: float
    tokens_per_pass: float
    mean_draft_len: float
    finish: str
    hit_pct: float
    hits: int
    lookups: int
    windows: int
    mean_t: float
    tokens_per_window: float
    ms_per_window: float
    passes_per_s: float
    mix_verify_ms: float
    verify_ms_by_t: tuple[tuple[int, float], ...]
    window_share_by_t: tuple[tuple[int, float], ...]
    sm_mhz_after: int
    mem_mhz_after: int

    def _as_dict(self):
        return {
            "test": self.test, "tok_s": self.tok_s, "tokens": self.tokens, "decode_ms": self.decode_ms,
            "drafted": self.drafted, "accepted": self.accepted, "acceptance_pct": self.acceptance_pct,
            "tokens_per_pass": self.tokens_per_pass, "mean_draft_len": self.mean_draft_len,
            "finish": self.finish, "hit_pct": self.hit_pct, "hits": self.hits, "lookups": self.lookups,
            "windows": self.windows, "mean_t": self.mean_t, "tokens_per_window": self.tokens_per_window,
            "ms_per_window": self.ms_per_window, "passes_per_s": self.passes_per_s,
            "mix_verify_ms": self.mix_verify_ms,
            "verify_ms_by_t": {str(k): v for k, v in self.verify_ms_by_t},
            "window_share_by_t": {str(k): v for k, v in self.window_share_by_t},
            "sm_mhz_after": self.sm_mhz_after, "mem_mhz_after": self.mem_mhz_after,
        }


@dataclass(frozen=True, slots=True)
class BaselineMetrics:
    engine_version: str
    build_type: str
    cuda_toolkit: str
    power_limit: str
    driver: str
    cuda_driver: str
    gpus: tuple[GpuInfo, ...]
    prefill: tuple[PrefillSample, ...]
    decode: tuple[DecodeSample, ...]

    def _as_dict(self):
        return {
            "engine_version": self.engine_version, "build_type": self.build_type,
            "cuda_toolkit": self.cuda_toolkit, "power_limit": self.power_limit,
            "driver": self.driver, "cuda_driver": self.cuda_driver,
            "gpus": [g._as_dict() for g in self.gpus],
            "prefill": [p._as_dict() for p in self.prefill],
            "decode": [d._as_dict() for d in self.decode],
        }


@dataclass(frozen=True, slots=True)
class RunSpec:
    sha: str
    pack_id: str
    ctx: int
    format: str
    resident: int
    placement: str
    backing: str
    seed: int = BASELINE_SEED

    def __post_init__(self):
        _text(self.sha, "sha", max_len=40, pattern=r"[0-9a-f]{40}")
        _text(self.pack_id, "pack_id", max_len=80, pattern=r"[A-Za-z0-9][A-Za-z0-9._-]*")
        if ".." in self.pack_id:
            raise ValueError("pack_id must be an opaque identifier, not a path")
        _int(self.ctx, "ctx", minimum=1)
        if self.format not in BASELINE_FORMATS:
            raise ValueError(f"format must be one of {sorted(BASELINE_FORMATS)}")
        _int(self.resident, "resident", minimum=1)
        _text(self.placement, "placement", max_len=40, pattern=r"[A-Za-z0-9][A-Za-z0-9._-]*")
        if self.placement not in BASELINE_PLACEMENTS:
            raise ValueError(f"placement must be one of {sorted(BASELINE_PLACEMENTS)}")
        if self.backing not in BASELINE_BACKINGS:
            raise ValueError(f"backing must be one of {sorted(BASELINE_BACKINGS)}")
        if self.backing == "disk" and self.format != "int8":
            raise ValueError("disk backing supports int8 only")
        if type(self.seed) is not int or self.seed != BASELINE_SEED:
            raise ValueError(f"seed must be {BASELINE_SEED}")


@dataclass(frozen=True, slots=True)
class Observation:
    exit: int
    output: str = ""
    refusal: str | None = None
    argv: tuple[str, ...] = ()
    fixture_sha256_before: tuple[tuple[str, str], ...] = ()
    fixture_sha256_after: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        _int(self.exit, "exit")
        if type(self.output) is not str:
            raise ValueError("output must be a string")
        if self.refusal is not None and type(self.refusal) is not str:
            raise ValueError("refusal must be a string or None")
        if type(self.argv) not in (tuple, list):
            raise ValueError("argv must be a sequence of strings")
        argv = tuple(self.argv)
        if len(argv) > 1024:
            raise ValueError("argv is too long")
        for word in argv:
            if type(word) is not str or not word:
                raise ValueError("argv words must be non-empty strings")
            if len(word) > 4096 or any(ord(c) < 0x20 or ord(c) == 0x7f for c in word):
                raise ValueError("argv word has invalid characters")
        object.__setattr__(self, "argv", argv)
        object.__setattr__(self, "fixture_sha256_before",
                           _fixture_map(self.fixture_sha256_before, "fixture_sha256_before"))
        object.__setattr__(self, "fixture_sha256_after",
                           _fixture_map(self.fixture_sha256_after, "fixture_sha256_after"))


_REQUIRED_ARGV = {
    "--gpu": "0",
    "--ple-io": "direct",
    "--max-running": "1",
    "--pool-workers": "8",
    "--vram-reserve-mib": "700",
    "--ram-reserve-mib": "4096",
    "--conversation-cache-mib": "0",
    "--conversation-cache-disk-mib": "0",
}
_ARG_FLAGS = frozenset(_REQUIRED_ARGV) | frozenset({
    "--model", "--draft-log", "--max-context", "--kv", "--kv-resident", "--kv-disk",
    "--expert-cache", "--adapt-swaps", "--adapt-every", "--suffix-draft", "--mtp-max-t", "--spec",
})


def _parse_argv(argv):
    if not argv:
        raise ValueError("successful observation needs the captured engine argv")
    if len(argv) % 2:
        raise ValueError("captured argv must be exact flag and value pairs")
    args = {}
    for i in range(0, len(argv), 2):
        flag, value = argv[i], argv[i + 1]
        if flag not in _ARG_FLAGS:
            raise ValueError(f"captured argv has unsupported option {flag!r}")
        if flag in args:
            raise ValueError(f"captured argv repeats {flag}")
        if not value or value.startswith("--"):
            raise ValueError(f"captured argv has no value for {flag}")
        args[flag] = value
    return args


def _positive_decimal(value, flag):
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise ValueError(f"captured argv {flag} must have a positive integer")
    return int(value)


def _nonnegative_decimal(value, flag):
    if re.fullmatch(r"0|[1-9][0-9]*", value) is None:
        raise ValueError(f"captured argv {flag} must have a non-negative integer")
    return int(value)


def _path_arg(value, flag):
    if any(word.startswith("--") for word in value.split()):
        raise ValueError(f"captured argv {flag} must not contain embedded option tokens")
    return value


def _window_spec(raw_spec, suffix_draft, mtp_max_t):
    if raw_spec < 2:
        return 1
    if suffix_draft > 0 and mtp_max_t == 0:
        cap = BASELINE_MAX_WINDOW_WIDTH if raw_spec > BASELINE_GLUE_MAX_T else BASELINE_GLUE_MAX_T
        return min(raw_spec + 2, cap)
    return raw_spec


def _kv_resident_min_cells(window_rows):
    return max(BASELINE_KV_RESIDENT_FLOOR,
               max(1, window_rows) * BASELINE_KV_WINDOW_BLOCKS_PER_ROW * BASELINE_KV_PAGE_CELLS)


def _expected_kv_resident(spec, window_rows):
    pages = (spec.ctx + BASELINE_KV_PAGE_CELLS - 1) // BASELINE_KV_PAGE_CELLS
    cells = max(spec.resident, _kv_resident_min_cells(window_rows))
    slots = (cells + BASELINE_KV_PAGE_CELLS - 1) // BASELINE_KV_PAGE_CELLS
    if slots >= pages:
        return 0
    return slots * BASELINE_KV_PAGE_CELLS


def _info_count(engine_info, key):
    value = engine_info.get(key)
    if type(value) is not str or re.fullmatch(r"0|[1-9][0-9]*", value) is None:
        raise ValueError(f"engine_info.{key} must be a non-negative decimal string")
    return int(value)


def _check_argv(spec, argv):
    args = _parse_argv(argv)
    required = set(_REQUIRED_ARGV) | {"--model", "--draft-log", "--max-context", "--kv", "--kv-resident"}
    missing = sorted(required - set(args))
    if missing:
        raise ValueError(f"captured argv is missing {missing}")
    for flag, expected in _REQUIRED_ARGV.items():
        if args[flag] != expected:
            raise ValueError(f"captured argv requires {flag} {expected}")
    model = _path_arg(args["--model"], "--model")
    draft_log = _path_arg(args["--draft-log"], "--draft-log")
    max_context = _positive_decimal(args["--max-context"], "--max-context")
    if max_context != spec.ctx:
        raise ValueError(f"captured --max-context {max_context} != expected {spec.ctx}")
    kv = args["--kv"]
    if kv != spec.format:
        raise ValueError(f"captured --kv {kv!r} != expected {spec.format!r}")
    resident = _positive_decimal(args["--kv-resident"], "--kv-resident")
    if resident != spec.resident:
        raise ValueError(f"captured --kv-resident {resident} != expected {spec.resident}")
    disk = args.get("--kv-disk")
    if disk is not None:
        disk = _path_arg(disk, "--kv-disk")
    if spec.backing == "ram":
        if disk is not None:
            raise ValueError("ram backing must not carry --kv-disk")
    elif disk is None:
        raise ValueError("disk backing must carry --kv-disk DIR")
    suffix_draft = args.get("--suffix-draft")
    suffix_draft = (BASELINE_DEFAULT_SUFFIX_DRAFT if suffix_draft is None
                    else _nonnegative_decimal(suffix_draft, "--suffix-draft"))
    mtp_max_t = args.get("--mtp-max-t")
    mtp_max_t = 0 if mtp_max_t is None else _nonnegative_decimal(mtp_max_t, "--mtp-max-t")
    raw_spec = args.get("--spec")
    if raw_spec is None:
        sizing_width = BASELINE_DEFAULT_SIZING_WIDTH
    else:
        raw_spec = _nonnegative_decimal(raw_spec, "--spec")
        if raw_spec > BASELINE_MAX_WINDOW_WIDTH:
            raise ValueError(f"captured --spec must be 0..{BASELINE_MAX_WINDOW_WIDTH}")
        sizing_width = _window_spec(raw_spec, suffix_draft, mtp_max_t)
    expert_cache = args.get("--expert-cache")
    adapt_swaps = args.get("--adapt-swaps")
    adapt_every = args.get("--adapt-every")
    fixed_slots = None
    if spec.placement == "fixed":
        if expert_cache is None or adapt_swaps is None:
            raise ValueError("fixed placement requires --expert-cache and --adapt-swaps")
        fixed_slots = _positive_decimal(expert_cache, "--expert-cache")
        if adapt_swaps != "0":
            raise ValueError("fixed placement requires --adapt-swaps 0")
        if adapt_every is not None:
            _nonnegative_decimal(adapt_every, "--adapt-every")
    else:
        if expert_cache is not None and expert_cache not in ("auto", "0"):
            raise ValueError("auto placement must not pin --expert-cache N")
        if adapt_swaps is not None:
            _positive_decimal(adapt_swaps, "--adapt-swaps")
        if adapt_every is not None:
            _positive_decimal(adapt_every, "--adapt-every")
    return {"model": model, "draft_log": draft_log, "fixed_expert_slots": fixed_slots,
            "sizing_width": sizing_width, "pool_workers": int(args["--pool-workers"])}


def _width_map(value, path, *, max_width=BASELINE_MAX_WINDOW_WIDTH, fractions=False, positive=False):
    if type(value) is not dict or not value:
        raise ValueError(f"{path} must be a non-empty object")
    out = []
    for key, raw in value.items():
        if type(key) is not str or re.fullmatch(r"[1-9][0-9]*", key) is None:
            raise ValueError(f"{path} keys must be positive window widths")
        width = int(key)
        if not 1 <= width <= max_width:
            raise ValueError(f"{path} window width must be 1..{max_width}")
        if fractions:
            val = _num(raw, f"{path}.{key}", minimum=0.0, maximum=1.0, positive=True)
        else:
            val = _num(raw, f"{path}.{key}", minimum=0.0, positive=positive)
        out.append((width, val))
    return tuple(sorted(out))


def _parse_prefill(obj, path):
    _exact_keys(obj, path, _PREFILL_KEYS)
    repetition = _int(obj["repetition"], f"{path}.repetition", minimum=1)
    if repetition != 1:
        raise ValueError(f"{path}.repetition must be 1")
    test = _text(obj["test"], f"{path}.test", max_len=32, pattern=r"pp[1-9][0-9]*")
    match = _PREFILL_TEST.fullmatch(test)
    depth = _int(obj["depth_tokens"], f"{path}.depth_tokens", minimum=1)
    if int(match.group(1)) != depth:
        raise ValueError(f"{path}.test disagrees with depth_tokens")
    expected_prompt = BASELINE_PREFILL_PROMPT_TOKENS.get(depth)
    if expected_prompt is None:
        raise ValueError(f"{path}.depth_tokens is not a pinned prefill depth")
    prompt_tokens = _int(obj["prompt_tokens"], f"{path}.prompt_tokens", minimum=1)
    if prompt_tokens != expected_prompt:
        raise ValueError(f"{path}.prompt_tokens {prompt_tokens} != pinned fixture {expected_prompt}")
    reused = _int(obj["reused_tokens"], f"{path}.reused_tokens", minimum=0)
    if reused != 0:
        raise ValueError(f"{path}.reused_tokens must be 0 for a cold baseline attempt")
    prompt_ms = _num(obj["prompt_ms"], f"{path}.prompt_ms", positive=True)
    wall_s = _num(obj["wall_s"], f"{path}.wall_s", positive=True)
    first_token_s = _num(obj["first_token_s"], f"{path}.first_token_s", minimum=-1.0)
    wall_tok_s = _num(obj["wall_tok_s"], f"{path}.wall_tok_s", positive=True)
    engine_tok_s = _num(obj["engine_tok_s"], f"{path}.engine_tok_s", positive=True)
    sm = _int(obj["sm_mhz_after"], f"{path}.sm_mhz_after", minimum=1)
    mem = _int(obj["mem_mhz_after"], f"{path}.mem_mhz_after", minimum=1)
    fresh = prompt_tokens - reused
    if not _close(engine_tok_s, fresh / (prompt_ms / 1000.0)):
        raise ValueError(f"{path}.engine_tok_s disagrees with tokens and prompt_ms")
    wall_clock = first_token_s if first_token_s > 0 else wall_s
    if not _close(wall_tok_s, prompt_tokens / wall_clock):
        raise ValueError(f"{path}.wall_tok_s disagrees with prompt_tokens and wall time")
    return PrefillSample(test, depth, prompt_tokens, reused, prompt_ms, wall_s, first_token_s, wall_tok_s,
                         engine_tok_s, sm, mem)


def _parse_decode(obj, path, *, max_width):
    _exact_keys(obj, path, _DECODE_KEYS)
    repetition = _int(obj["repetition"], f"{path}.repetition", minimum=1)
    if repetition != 1:
        raise ValueError(f"{path}.repetition must be 1")
    test = _text(obj["test"], f"{path}.test", max_len=32, pattern=r"tg (conv|struct|prose)")
    if _DECODE_TEST.fullmatch(test) is None:
        raise ValueError(f"{path}.test is not a decode fixture")
    tok_s = _num(obj["tok_s"], f"{path}.tok_s", positive=True)
    tokens = _int(obj["tokens"], f"{path}.tokens", minimum=1)
    fixture = test.split(" ", 1)[1]
    max_new = BASELINE_DECODE_MAX_NEW[fixture]
    if tokens > max_new:
        raise ValueError(f"{path}.tokens {tokens} exceeds fixture budget {max_new}")
    decode_ms = _num(obj["decode_ms"], f"{path}.decode_ms", positive=True)
    drafted = _int(obj["drafted"], f"{path}.drafted", minimum=0)
    accepted = _int(obj["accepted"], f"{path}.accepted", minimum=0)
    if accepted > drafted or accepted > tokens:
        raise ValueError(f"{path}: accepted must not exceed drafted or tokens")
    acceptance_pct = _num(obj["acceptance_pct"], f"{path}.acceptance_pct", minimum=0.0, maximum=100.0)
    tokens_per_pass = _num(obj["tokens_per_pass"], f"{path}.tokens_per_pass", minimum=0.0)
    mean_draft_len = _num(obj["mean_draft_len"], f"{path}.mean_draft_len", minimum=0.0)
    finish = _text(obj["finish"], f"{path}.finish", max_len=16)
    if finish not in _FINISHES:
        raise ValueError(f"{path}.finish must be length or stop")
    hit_pct = _num(obj["hit_pct"], f"{path}.hit_pct", minimum=0.0, maximum=100.0)
    hits = _int(obj["hits"], f"{path}.hits", minimum=0)
    lookups = _int(obj["lookups"], f"{path}.lookups", minimum=0)
    if hits > lookups:
        raise ValueError(f"{path}: hits must not exceed lookups")
    windows = _int(obj["windows"], f"{path}.windows", minimum=1)
    mean_t = _num(obj["mean_t"], f"{path}.mean_t", minimum=1.0, maximum=float(max_width))
    tokens_per_window = _num(obj["tokens_per_window"], f"{path}.tokens_per_window", minimum=1.0)
    ms_per_window = _num(obj["ms_per_window"], f"{path}.ms_per_window", positive=True)
    passes_per_s = _num(obj["passes_per_s"], f"{path}.passes_per_s", positive=True)
    mix_verify_ms = _num(obj["mix_verify_ms"], f"{path}.mix_verify_ms", minimum=0.0)
    verify_map = _width_map(obj["verify_ms_by_t"], f"{path}.verify_ms_by_t", max_width=max_width,
                            positive=True)
    share_map = _width_map(obj["window_share_by_t"], f"{path}.window_share_by_t", max_width=max_width,
                           fractions=True)
    sm = _int(obj["sm_mhz_after"], f"{path}.sm_mhz_after", minimum=1)
    mem = _int(obj["mem_mhz_after"], f"{path}.mem_mhz_after", minimum=1)
    if not _close(tok_s, tokens / (decode_ms / 1000.0)):
        raise ValueError(f"{path}.tok_s disagrees with tokens and decode_ms")
    expected_accept = 100.0 * accepted / drafted if drafted else 0.0
    if not _close(acceptance_pct, expected_accept):
        raise ValueError(f"{path}.acceptance_pct disagrees with accepted/drafted")
    expected_tpp = tokens / (tokens - accepted) if tokens > accepted else 0.0
    if not _close(tokens_per_pass, expected_tpp):
        raise ValueError(f"{path}.tokens_per_pass disagrees with tokens and accepted")
    expected_dl = drafted / windows if drafted else 0.0
    if not _close(mean_draft_len, expected_dl):
        raise ValueError(f"{path}.mean_draft_len disagrees with drafted and windows")
    expected_hit = 100.0 * hits / lookups if lookups else 0.0
    if not _close(hit_pct, expected_hit):
        raise ValueError(f"{path}.hit_pct disagrees with hits/lookups")
    if not _close(ms_per_window, decode_ms / windows):
        raise ValueError(f"{path}.ms_per_window disagrees with decode_ms and windows")
    if not _close(passes_per_s, 1000.0 * windows / decode_ms):
        raise ValueError(f"{path}.passes_per_s disagrees with decode_ms and windows")
    if not _close(sum(v for _, v in share_map), 1.0, rel=1e-3, abs_=1e-5):
        raise ValueError(f"{path}.window_share_by_t must sum to 1")
    if not {k for k, _ in verify_map}.issubset({k for k, _ in share_map}):
        raise ValueError(f"{path}.verify_ms_by_t has widths outside window_share_by_t")
    verify_by_width = dict(verify_map)
    expected_mix = sum(share * verify_by_width.get(width, 0.0) for width, share in share_map)
    if not _close(mix_verify_ms, expected_mix):
        raise ValueError(f"{path}.mix_verify_ms disagrees with width maps")
    return DecodeSample(test, tok_s, tokens, decode_ms, drafted, accepted, acceptance_pct, tokens_per_pass,
                        mean_draft_len, finish, hit_pct, hits, lookups, windows, mean_t, tokens_per_window,
                        ms_per_window, passes_per_s, mix_verify_ms, verify_map, share_map, sm, mem)


def _parse_report(spec, text, argv, facts):
    doc = _read_json(text)
    if "results" not in doc and any(k in doc for k in ("memory", "memory_reason", "cards", "verdict")):
        raise ValueError("preflight/planner JSON is not a basalt-bench -o json report")
    _exact_keys(doc, "report", _TOP_KEYS)
    engine_version = _text(doc["engine_version"], "engine_version", max_len=64, no_path=True,
                           pattern=_ENGINE_VERSION)
    expected_commit = spec.sha[:10]
    commit = _text(doc["commit"], "commit", max_len=40, no_path=True, pattern=r"[0-9a-f]+")
    if commit != expected_commit:
        raise ValueError(f"bench commit {commit!r} != sha prefix {expected_commit!r}")
    if spec.ctx < BASELINE_MIN_CONTEXT:
        raise ValueError(f"ctx must cover the pinned fixture geometry ({BASELINE_MIN_CONTEXT})")
    build_type = _text(doc["build_type"], "build_type", max_len=64, no_path=True, pattern=_BUILD_TYPE)
    cuda_toolkit = _text(doc["cuda_toolkit"], "cuda_toolkit", max_len=64, no_path=True,
                         pattern=_TOOLKIT_VERSION)
    power_limit = _text(doc["power_limit"], "power_limit", max_len=16, no_path=True,
                        pattern=_POWER_LIMIT)
    driver = _text(doc["driver"], "driver", max_len=64, no_path=True, pattern=_DRIVER_VERSION)
    cuda_driver = _text(doc["cuda_driver"], "cuda_driver", max_len=64, no_path=True,
                        pattern=_DRIVER_VERSION)
    if doc["seed"] != str(BASELINE_SEED) or type(doc["seed"]) is not str:
        raise ValueError(f"report seed must be the string {BASELINE_SEED!r}")
    repetitions = _int(doc["repetitions"], "repetitions", minimum=1)
    if repetitions != 1:
        raise ValueError("report repetitions must be 1 for one baseline attempt")
    model = _text(doc["model"], "model", max_len=4096)
    if facts["model"] != model:
        raise ValueError("captured --model disagrees with report model")
    if type(doc["peer_tier"]) is not str or len(doc["peer_tier"]) > 4096:
        raise ValueError("peer_tier must be a string")
    if type(doc["engine_info"]) is not dict:
        raise ValueError("engine_info must be an object")
    for key, value in doc["engine_info"].items():
        _text(key, "engine_info key", max_len=80)
        if type(value) is not str or len(value) > 4096 or any(ord(c) < 0x20 or ord(c) == 0x7f for c in value):
            raise ValueError("engine_info values must be short plain strings")
    engine_info = doc["engine_info"]
    if engine_info.get("commit") != expected_commit:
        raise ValueError(f"engine commit {engine_info.get('commit')!r} != sha prefix {expected_commit!r}")
    if engine_info.get("context") != str(spec.ctx):
        raise ValueError(f"engine context {engine_info.get('context')!r} != expected {spec.ctx}")
    if engine_info.get("kv") != spec.format:
        raise ValueError(f"engine kv {engine_info.get('kv')!r} != expected {spec.format!r}")
    logit_bias = engine_info.get("logit_bias")
    if logit_bias is None or re.fullmatch(r"[1-9][0-9]*", logit_bias) is None or int(logit_bias) <= BASELINE_FIXTURE_MAX_ID:
        raise ValueError("engine_info.logit_bias must cover the pinned fixture vocabulary")
    if "engine" in engine_info and engine_info["engine"] != engine_version:
        raise ValueError("engine_info.engine disagrees with engine_version")
    gpus_info = engine_info.get("gpus")
    if type(gpus_info) is not str or re.fullmatch(
            r"[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]", gpus_info) is None:
        raise ValueError("engine_info.gpus must report exactly one active GPU bus id")
    pool_workers = _info_count(engine_info, "pool_workers")
    if pool_workers != facts["pool_workers"]:
        raise ValueError(f"engine_info.pool_workers {pool_workers} != --pool-workers {facts['pool_workers']}")
    observed_spec = _info_count(engine_info, "spec")
    if not 1 <= observed_spec <= BASELINE_MAX_WINDOW_WIDTH:
        raise ValueError(f"engine_info.spec must be 1..{BASELINE_MAX_WINDOW_WIDTH}")
    sizing_width = facts["sizing_width"]
    if observed_spec > sizing_width:
        raise ValueError(f"engine_info.spec {observed_spec} exceeds captured sizing width {sizing_width}")
    if "batch_slots" in engine_info and _info_count(engine_info, "batch_slots") != 1:
        raise ValueError("baseline profile supports one slot only")
    min_cells = _kv_resident_min_cells(sizing_width)
    if spec.backing == "disk" and spec.resident < min_cells:
        raise ValueError(f"disk backing requires captured --kv-resident >= CLI minimum {min_cells} "
                         f"for sizing width {sizing_width}")
    expected_resident = _expected_kv_resident(spec, sizing_width)
    kv_resident = _info_count(engine_info, "kv_resident")
    if kv_resident != expected_resident:
        raise ValueError(f"engine_info.kv_resident {kv_resident} != expected effective {expected_resident}")
    expert_slots = _info_count(engine_info, "expert_slots")
    if spec.placement == "fixed" and expert_slots != facts["fixed_expert_slots"]:
        raise ValueError(f"engine_info.expert_slots {expert_slots} != --expert-cache {facts['fixed_expert_slots']}")
    if spec.backing == "disk" and (expected_resident <= 0 or kv_resident <= 0 or kv_resident >= spec.ctx):
        raise ValueError("disk backing requires a streamed --kv-resident below the whole cache")
    engine_args = doc["engine_args"]
    if type(engine_args) is not str or not engine_args.strip() or len(engine_args) > 100000:
        raise ValueError("engine_args must be a non-empty plain diagnostic string")
    if any(ord(c) < 0x20 or ord(c) == 0x7f for c in engine_args):
        raise ValueError("engine_args has control characters")
    if engine_args != " ".join(argv):
        raise ValueError("engine_args must equal the space-joined captured perf args")
    if type(doc["lossy"]) is not list or any(type(x) is not str or len(x) > 120 or
                                              any(ord(c) < 0x20 or ord(c) == 0x7f for c in x) for x in doc["lossy"]):
        raise ValueError("lossy must be a list of plain flag names")
    if doc["lossy"]:
        raise ValueError("lossy flags are not allowed in a stock baseline")

    gpus_raw = doc["gpus"]
    if type(gpus_raw) is not list or not gpus_raw:
        raise ValueError("gpus must be a non-empty list")
    gpus = []
    for i, gpu in enumerate(gpus_raw):
        p = f"gpus[{i}]"
        _exact_keys(gpu, p, _GPU_KEYS)
        gpus.append(GpuInfo(
            _text(gpu["name"], f"{p}.name", max_len=80, no_path=True, pattern=_GPU_NAME),
            _num(gpu["power_limit_w"], f"{p}.power_limit_w", positive=True),
            _num(gpu["power_max_w"], f"{p}.power_max_w", positive=True),
            _int(gpu["sm_mhz"], f"{p}.sm_mhz", minimum=1),
            _int(gpu["mem_mhz"], f"{p}.mem_mhz", minimum=1),
        ))

    results_raw = doc["results"]
    if type(results_raw) is not list or not results_raw:
        raise ValueError("results must be a non-empty list")
    by_test = {}
    prefills = []
    decodes = []
    for i, item in enumerate(results_raw):
        p = f"results[{i}]"
        if type(item) is not dict or type(item.get("test")) is not str:
            raise ValueError(f"{p} must be an object with a string test")
        test = item["test"]
        if test.startswith("pp"):
            sample = _parse_prefill(item, p)
            prefills.append(sample)
        elif test.startswith("tg "):
            sample = _parse_decode(item, p, max_width=observed_spec)
            decodes.append(sample)
        else:
            raise ValueError(f"{p}.test is neither a prefill depth nor a decode fixture")
        if test in by_test:
            raise ValueError(f"duplicate result test {test!r}")
        by_test[test] = sample
    required_prefill = {f"pp{d}" for d in BASELINE_PREFILL_DEPTHS}
    if {p.test for p in prefills} != required_prefill:
        raise ValueError(f"results must cover prefill depths {sorted(required_prefill)}")
    required_decode = {f"tg {n}" for n in BASELINE_DECODE_FIXTURES}
    have_decode = {d.test for d in decodes}
    if not required_decode <= have_decode:
        raise ValueError(f"results must cover decode fixtures {sorted(required_decode)}")
    expected_results = ([f"tg {n}" for n in BASELINE_DECODE_FIXTURES] +
                        [f"pp{d}" for d in BASELINE_PREFILL_DEPTHS])
    observed_results = [item["test"] for item in results_raw]
    if observed_results != expected_results:
        raise ValueError(f"results must follow the producer order {expected_results}")

    summary_raw = doc["summary"]
    if type(summary_raw) is not list or not summary_raw:
        raise ValueError("summary must be a non-empty list")
    seen_summary = set()
    observed_summary = []
    for i, row in enumerate(summary_raw):
        p = f"summary[{i}]"
        if type(row) is not dict or type(row.get("test")) is not str:
            raise ValueError(f"{p} must be an object with a string test")
        test = row["test"]
        if test not in by_test or test in seen_summary:
            raise ValueError(f"{p}.test must name one result exactly once")
        seen_summary.add(test)
        observed_summary.append(test)
        result = by_test[test]
        if test.startswith("pp"):
            _exact_keys(row, p, _SUMMARY_PREFILL_KEYS)
            mean = _num(row["tok_s_mean"], f"{p}.tok_s_mean", positive=True)
            sd = _num(row["tok_s_stddev"], f"{p}.tok_s_stddev", minimum=0.0)
            if not _close(mean, result.engine_tok_s) or sd != 0.0:
                raise ValueError(f"{p} disagrees with its prefill result")
        else:
            _exact_keys(row, p, _SUMMARY_DECODE_KEYS)
            mean = _num(row["tok_s_mean"], f"{p}.tok_s_mean", positive=True)
            sd = _num(row["tok_s_stddev"], f"{p}.tok_s_stddev", minimum=0.0)
            acc = _num(row["accept_pct_mean"], f"{p}.accept_pct_mean", minimum=0.0, maximum=100.0)
            dlen = _num(row["draft_len_mean"], f"{p}.draft_len_mean", minimum=0.0)
            if (not _close(mean, result.tok_s) or sd != 0.0 or not _close(acc, result.acceptance_pct) or
                    not _close(dlen, result.mean_draft_len)):
                raise ValueError(f"{p} disagrees with its decode result")
    if seen_summary != set(by_test):
        raise ValueError("summary must cover every result exactly once")
    expected_summary = ([f"pp{d}" for d in BASELINE_PREFILL_DEPTHS] +
                        [f"tg {n}" for n in BASELINE_DECODE_FIXTURES])
    if observed_summary != expected_summary:
        raise ValueError(f"summary must follow the producer order {expected_summary}")

    return BaselineMetrics(engine_version, build_type, cuda_toolkit, power_limit, driver, cuda_driver,
                           tuple(gpus), tuple(prefills), tuple(decodes))


_OBSERVED = object()


class BaselineRow:
    __slots__ = ("sha", "pack_id", "ctx", "format", "resident", "placement", "exit", "metrics",
                 "seed", "backing", "refusal", "fixture_sha256")

    def __init__(self, sha, pack_id, ctx, format, resident, placement, exit, metrics,
                 seed=BASELINE_SEED, backing="ram", refusal=None, fixture_sha256=None, *, _token=None):
        if _token is not _OBSERVED:
            raise TypeError("BaselineRow is constructed by BaselineRow.observe")
        RunSpec(sha, pack_id, ctx, format, resident, placement, backing, seed)
        _int(exit, "exit")
        if refusal is not None:
            _reason(refusal)
            if metrics is not None:
                raise ValueError("a refusal row cannot carry metrics")
        elif exit == 0:
            if not isinstance(metrics, BaselineMetrics):
                raise ValueError("a successful row needs validated metrics")
        elif metrics is not None:
            raise ValueError("a failed row cannot carry metrics")
        success = refusal is None and exit == 0
        if success:
            if type(fixture_sha256) not in (tuple, list):
                raise ValueError("a successful row needs fixture SHA256 pairs")
            pairs = tuple(fixture_sha256)
            if tuple(name for name, _ in pairs) != BASELINE_FIXTURE_NAMES:
                raise ValueError("a successful row needs the pinned fixture SHA256s")
            for name, digest in pairs:
                if type(digest) is not str or digest != BASELINE_FIXTURE_SHA256.get(name):
                    raise ValueError(f"fixture SHA256 {name} does not match the pinned fixture")
            fixture_sha256 = pairs
        elif fixture_sha256 is not None:
            raise ValueError("only a successful row carries fixture SHA256s")
        for name, value in (("sha", sha), ("pack_id", pack_id), ("ctx", ctx), ("format", format),
                            ("resident", resident), ("placement", placement), ("exit", exit),
                            ("metrics", metrics), ("seed", seed), ("backing", backing), ("refusal", refusal),
                            ("fixture_sha256", fixture_sha256)):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name):
        raise FrozenInstanceError(f"cannot delete field {name!r}")

    @property
    def outcome(self):
        if self.refusal is not None:
            return "refusal"
        return "failure" if self.exit != 0 else "success"

    @classmethod
    def observe(cls, spec, observation):
        if not isinstance(spec, RunSpec):
            raise ValueError("spec must be a RunSpec")
        if not isinstance(observation, Observation):
            raise ValueError("observation must be an Observation")
        if observation.refusal is not None:
            reason = _reason(observation.refusal)
            if observation.output.strip():
                raise ValueError("a refusal must not carry benchmark output")
            return cls(spec.sha, spec.pack_id, spec.ctx, spec.format, spec.resident, spec.placement,
                       observation.exit, None, spec.seed, spec.backing, reason, _token=_OBSERVED)
        if observation.exit != 0:
            if not observation.output.strip():
                raise ValueError("failed observation has an empty log")
            return cls(spec.sha, spec.pack_id, spec.ctx, spec.format, spec.resident, spec.placement,
                       observation.exit, None, spec.seed, spec.backing, None, _token=_OBSERVED)
        if not observation.output.strip():
            raise ValueError("successful observation has an empty report")
        fixture_sha256 = _fixture_sha256(observation)
        facts = _check_argv(spec, observation.argv)
        metrics = _parse_report(spec, observation.output, observation.argv, facts)
        return cls(spec.sha, spec.pack_id, spec.ctx, spec.format, spec.resident, spec.placement,
                   0, metrics, spec.seed, spec.backing, None, fixture_sha256, _token=_OBSERVED)


def _row_dict(row):
    return {
        "sha": row.sha, "pack_id": row.pack_id, "ctx": row.ctx, "format": row.format,
        "resident": row.resident, "placement": row.placement, "exit": row.exit,
        "seed": row.seed, "backing": row.backing, "refusal": row.refusal,
        "fixture_sha256": None if row.fixture_sha256 is None else
                          {name: digest for name, digest in row.fixture_sha256},
        "metrics": None if row.metrics is None else row.metrics._as_dict(),
    }


class ManifestBuilder:
    """Collects one BaselineRow per observation in attempt order."""

    def __init__(self):
        self._rows = []

    def add(self, spec, observation):
        row = BaselineRow.observe(spec, observation)
        self._rows.append(row)
        return row

    @property
    def rows(self):
        return tuple(self._rows)

    def as_dict(self):
        return {"schema": MANIFEST_SCHEMA, "rows": [_row_dict(row) for row in self._rows]}

    def to_json(self):
        return json.dumps(self.as_dict(), indent=2, allow_nan=False) + "\n"


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.test_bench_fixtures import BENCH, ids

        cls.fixture_ids = {name: ids(BENCH / f"{name}.ids") for name in BASELINE_DECODE_FIXTURES}
        cls.fixture_sha256 = {
            name: hashlib.sha256((BENCH / f"{name}.ids").read_bytes()).hexdigest()
            for name in BASELINE_FIXTURE_NAMES
        }
        cls.prefill_parts = [
            [int(x) for x in line.split(",")]
            for line in (BENCH / "prefill.ids").read_text().splitlines() if line.strip()
        ]
        for name, toks in cls.fixture_ids.items():
            assert toks, f"{name} fixture is empty"
        assert len(cls.prefill_parts) == 3, "prefill fixture needs three lines"

    def spec(self, **change):
        return replace(RunSpec(
            "f773e7c39c77c974798318764a39435337874b4c", "pack-a", 262144, "nvfp4", 32768, "fixed", "ram"
        ), **change)

    def argv(self, spec):
        words = [
            "--model", SYNTHETIC_MODEL,
            "--gpu", "0",
            "--max-running", "1",
            "--ple-io", "direct",
            "--pool-workers", "8",
            "--vram-reserve-mib", "700",
            "--ram-reserve-mib", "4096",
            "--conversation-cache-mib", "0",
            "--conversation-cache-disk-mib", "0",
            "--max-context", str(spec.ctx),
            "--kv", spec.format,
            "--kv-resident", str(spec.resident),
        ]
        if spec.backing == "disk":
            words += ["--kv-disk", SYNTHETIC_DISK]
        if spec.placement == "fixed":
            words += ["--expert-cache", "96", "--adapt-swaps", "0"]
        words += ["--draft-log", SYNTHETIC_DRAFT_LOG]
        return tuple(words)

    def decode_result(self, name, tokens=1200, tok_s=120.0):
        windows = 100
        drafted = 200
        accepted = 100
        decode_ms = tokens / tok_s * 1000.0
        return {
            "repetition": 1, "test": f"tg {name}", "tok_s": tok_s, "tokens": tokens,
            "decode_ms": decode_ms, "drafted": drafted, "accepted": accepted,
            "acceptance_pct": 100.0 * accepted / drafted,
            "tokens_per_pass": tokens / (tokens - accepted), "mean_draft_len": drafted / windows,
            "finish": "length", "hit_pct": 25.0, "hits": 25, "lookups": 100, "windows": windows,
            "mean_t": 2.0, "tokens_per_window": 2.0, "ms_per_window": decode_ms / windows,
            "passes_per_s": 1000.0 * windows / decode_ms, "mix_verify_ms": 2.5,
            "verify_ms_by_t": {"2": 2.0, "3": 4.0}, "window_share_by_t": {"2": 0.75, "3": 0.25},
            "sm_mhz_after": 2000, "mem_mhz_after": 1000,
        }

    def prefill_result(self, depth):
        body = (BASELINE_PREFILL_PARTS[1] * depth + 8192) // 16384
        prompt_tokens = BASELINE_PREFILL_PROMPT_TOKENS.get(
            depth, BASELINE_PREFILL_PARTS[0] + BASELINE_PREFILL_NONCE + body + BASELINE_PREFILL_PARTS[2])
        prompt_ms = 1000.0 if depth == 16384 else 2000.0
        return {
            "repetition": 1, "test": f"pp{depth}", "depth_tokens": depth, "prompt_tokens": prompt_tokens,
            "reused_tokens": 0, "prompt_ms": prompt_ms, "wall_s": prompt_ms / 1000.0 + 0.1,
            "first_token_s": prompt_ms / 1000.0, "wall_tok_s": prompt_tokens / (prompt_ms / 1000.0),
            "engine_tok_s": prompt_tokens / (prompt_ms / 1000.0), "sm_mhz_after": 2000,
            "mem_mhz_after": 1000,
        }

    def report(self, spec=None, argv=None):
        spec = spec or self.spec()
        argv = tuple(self.argv(spec) if argv is None else argv)
        results = [self.decode_result(name, 8192 if name == "struct" else 1200, 80.0 + i * 20.0)
                   for i, name in enumerate(self.fixture_ids)]
        results += [self.prefill_result(depth) for depth in BASELINE_PREFILL_DEPTHS]
        by_test = {r["test"]: r for r in results}
        summary = []
        for depth in BASELINE_PREFILL_DEPTHS:
            r = by_test[f"pp{depth}"]
            summary.append({"test": r["test"], "tok_s_mean": r["engine_tok_s"], "tok_s_stddev": 0.0})
        for name in self.fixture_ids:
            r = by_test[f"tg {name}"]
            summary.append({"test": r["test"], "tok_s_mean": r["tok_s"], "tok_s_stddev": 0.0,
                            "accept_pct_mean": r["acceptance_pct"], "draft_len_mean": r["mean_draft_len"]})
        return {
            "engine_version": "0.10.0", "commit": spec.sha[:10], "build_type": "Release",
            "cuda_toolkit": "13.5", "power_limit": "100 W", "repetitions": 1, "seed": "5070",
            "driver": "620.85.02", "cuda_driver": "13.5",
            "gpus": [{"name": "NVIDIA GeForce RTX 5070", "power_limit_w": 100.0,
                      "power_max_w": 100.0, "sm_mhz": 2000, "mem_mhz": 1000}],
            "model": SYNTHETIC_MODEL,
            "engine_info": {"commit": spec.sha[:10], "context": str(spec.ctx), "kv": spec.format,
                            "logit_bias": "248320", "gpus": "0000:01:00.0", "engine": "0.10.0",
                            "pool_workers": "8", "spec": "8",
                            "kv_resident": str(_expected_kv_resident(spec, 8)),
                            "expert_slots": "96" if spec.placement == "fixed" else "128"},
            "peer_tier": "", "engine_args": " ".join(argv), "lossy": [], "summary": summary,
            "results": results,
        }

    def observe_report(self, doc=None, spec=None, **observation):
        spec = spec or self.spec()
        text = json.dumps(doc if doc is not None else self.report(spec), allow_nan=False)
        defaults = {"exit": 0, "output": text, "argv": self.argv(spec),
                    "fixture_sha256_before": self.fixture_sha256,
                    "fixture_sha256_after": self.fixture_sha256}
        defaults.update(observation)
        return BaselineRow.observe(spec, Observation(**defaults))

    def assert_rejects(self, doc=None, spec=None, **observation):
        with self.assertRaises(ValueError):
            self.observe_report(doc, spec, **observation)

    def test_successful_rows_cover_supported_ram_and_disk_formats(self):
        cases = (("fixed", "nvfp4", "ram"), ("fixed", "int8", "ram"), ("fixed", "int8", "disk"),
                 ("auto", "nvfp4", "ram"), ("auto", "int8", "disk"))
        for placement, fmt, backing in cases:
            with self.subTest(placement=placement, format=fmt, backing=backing):
                spec = self.spec(format=fmt, backing=backing, placement=placement)
                row = self.observe_report(spec=spec)
                self.assertEqual(row.outcome, "success")
                self.assertEqual((row.seed, row.backing, row.placement, row.exit), (5070, backing, placement, 0))
                self.assertIsNotNone(row.metrics)
                self.assertEqual([p.test for p in row.metrics.prefill], ["pp16384", "pp65536"])
                self.assertEqual([d.test for d in row.metrics.decode],
                                 ["tg conv", "tg struct", "tg prose"])
        auto = self.spec(placement="auto")
        row = self.observe_report(self.report(auto), auto, argv=list(self.argv(auto)))
        self.assertEqual(row.outcome, "success")

    def test_refusal_failure_and_success_stay_distinct(self):
        spec = self.spec()
        builder = ManifestBuilder()
        ok = builder.add(spec, Observation(
            0, json.dumps(self.report(spec), allow_nan=False), argv=self.argv(spec),
            fixture_sha256_before=self.fixture_sha256, fixture_sha256_after=self.fixture_sha256))
        refused = builder.add(spec, Observation(2, refusal="memory plan refuses this context"))
        failed = builder.add(spec, Observation(1, output="engine exited before READY\n"))
        self.assertEqual([r.outcome for r in builder.rows], ["success", "refusal", "failure"])
        self.assertIsNotNone(ok.metrics)
        self.assertIsNone(refused.metrics)
        self.assertIsNone(failed.metrics)
        self.assertEqual(refused.exit, 2)
        self.assertEqual(refused.refusal, "memory plan refuses this context")
        self.assertIsNone(failed.refusal)
        self.assertEqual(failed.exit, 1)

    def test_stderr_only_failure_and_zero_exit_refusal_are_distinct(self):
        spec = self.spec()
        failed = BaselineRow.observe(spec, Observation(2, output="basalt-bench: [error: ] unknown argument --kv-disk\n"))
        self.assertEqual((failed.outcome, failed.exit, failed.metrics, failed.refusal), ("failure", 2, None, None))
        refused = BaselineRow.observe(spec, Observation(0, refusal="memory plan refuses this context"))
        self.assertEqual((refused.outcome, refused.exit, refused.metrics, refused.refusal),
                         ("refusal", 0, None, "memory plan refuses this context"))

    def test_nonzero_exit_with_valid_report_remains_failure(self):
        row = BaselineRow.observe(self.spec(), Observation(1, json.dumps(self.report(), allow_nan=False)))
        self.assertEqual(row.outcome, "failure")
        self.assertEqual(row.exit, 1)
        self.assertIsNone(row.metrics)
        self.assertIsNone(row.refusal)

    def test_empty_reports_and_ignored_error_codes_are_rejected(self):
        spec = self.spec()
        for observation in (
            Observation(0, ""), Observation(0, " \n"), Observation(2, ""), Observation(2, " \n"),
            Observation(2, refusal=""), Observation(2, refusal="path /synthetic/x"),
            Observation(2, refusal="two\nlines"),
            Observation(0, json.dumps(self.report(), allow_nan=False), argv=self.argv(spec),
                        refusal="memory plan refused"),
        ):
            with self.subTest(observation=observation), self.assertRaises(ValueError):
                BaselineRow.observe(spec, observation)

    def test_refusal_reasons_use_documented_finite_allowlist(self):
        from tools import test_qsa_baseline as module
        allowlist = getattr(module, "BASELINE_REFUSAL_ALLOWLIST", None)
        self.assertIsInstance(allowlist, (tuple, frozenset))
        self.assertTrue(allowlist)
        self.assertEqual(len(allowlist), len(set(allowlist)))
        for reason in ("memory plan refuses this context", "unsupported disk flag",
                       "insufficient RAM above reserve"):
            self.assertIn(reason, allowlist)
        spec = self.spec()
        for reason in allowlist:
            with self.subTest(allowed=reason):
                builder = ManifestBuilder()
                row = builder.add(spec, Observation(2, refusal=reason))
                self.assertEqual((row.outcome, row.refusal), ("refusal", reason))
                self.assertEqual(json.loads(builder.to_json())["rows"][0]["refusal"], reason)
                zero_exit = BaselineRow.observe(spec, Observation(0, refusal=reason))
                self.assertEqual((zero_exit.outcome, zero_exit.exit), ("refusal", 0))
        for bad in ("Cannot open C:private-cache.bin",
                    "Preflight refused" + chr(8232) + "Additional detail",
                    "memory plan refused", "path /synthetic/x", "two\nlines", "",
                    " memory plan refuses this context", "memory plan refuses this context ",
                    "memory plan refuses this context\u2028", "free text from the planner"):
            with self.subTest(rejected=bad):
                with self.assertRaises(ValueError):
                    ManifestBuilder().add(spec, Observation(2, refusal=bad))

    def test_required_profile_argv_flags_are_exact_and_present(self):
        spec = self.spec()
        base = list(self.argv(spec))
        required = {
            "--gpu": ("0", ("1", "2", "0,1")),
            "--ple-io": ("direct", ("ram",)),
            "--max-running": ("1", ("0", "2")),
            "--pool-workers": ("8", ("4", "16")),
            "--vram-reserve-mib": ("700", ("0", "1")),
            "--ram-reserve-mib": ("4096", ("0", "2048")),
            "--conversation-cache-mib": ("0", ("1", "64")),
            "--conversation-cache-disk-mib": ("0", ("1", "64")),
        }
        for flag, (good, bad_values) in required.items():
            with self.subTest(flag=flag, case="required"):
                self.assertIn(flag, base)
                self.assertEqual(base[base.index(flag) + 1], good)
            for bad in bad_values:
                argv = list(base)
                argv[argv.index(flag) + 1] = bad
                doc = self.report(spec, argv=tuple(argv))
                if flag == "--pool-workers":
                    doc["engine_info"]["pool_workers"] = bad
                with self.subTest(flag=flag, bad=bad), self.assertRaises(ValueError):
                    self.observe_report(doc, spec, argv=tuple(argv))
            index = base.index(flag)
            argv = tuple(base[:index] + base[index + 2:])
            doc = self.report(spec, argv=argv)
            with self.subTest(flag=flag, case="missing"), self.assertRaises(ValueError):
                self.observe_report(doc, spec, argv=argv)

    def test_argv_parser_is_closed_exact_pairs(self):
        spec = self.spec()
        base = list(self.argv(spec))
        bad_argvs = (
            base + ["stray"], ["stray"] + base, base + ["--unknown", "1"],
            base + ["--spec-corrupt", "0"], base + ["--spec-corrupt", "3"],
            base + ["--resident-experts"], base + ["--resident-experts", "1"],
            base + ["--mmap-experts"], base + ["--resident-cpu-experts"],
            base + ["--resident-budget-gib", "16"], base + ["--peer-exclusive"],
            base + ["--gpu-mode", "split"], base + ["--gpu-share", "1"],
            base + ["--kv-pool", "full"], base + ["--expert-profile", "/synthetic/profile"],
            base + ["--no-pool"], base + ["--ple-io", "direct"], base + ["--gpu", "0"],
            base + ["--spec", "8", "--spec", "8"], base[:-1], base + ["--adapt-every"],
            base + ["--gpu=0"], base + ["--model=/synthetic/other.basalt"],
            base + ["--model", "--resident-experts"],
        )
        for argv in bad_argvs:
            with self.subTest(argv=argv):
                doc = self.report(spec, argv=tuple(argv))
                with self.assertRaises(ValueError):
                    self.observe_report(doc, spec, argv=tuple(argv))
        pairs = [(base[i], base[i + 1]) for i in range(0, len(base), 2)]
        reordered = tuple(word for pair in reversed(pairs) for word in pair)
        self.assertEqual(self.observe_report(self.report(spec, argv=reordered), spec,
                                             argv=reordered).outcome, "success")
        spaced_model = "/synthetic/models/fixture  two pack.basalt"
        spaced = list(base)
        spaced[spaced.index("--model") + 1] = spaced_model
        doc = self.report(spec, argv=tuple(spaced))
        doc["model"] = spaced_model
        self.assertEqual(self.observe_report(doc, spec, argv=tuple(spaced)).outcome, "success")

    def test_invalid_specs_are_rejected(self):
        base = self.spec()
        for change in (
            {"sha": "f773e7c"}, {"sha": base.sha.upper()}, {"pack_id": "/home/someone/pack"},
            {"pack_id": "two words"}, {"pack_id": ""}, {"placement": "/tmp/fixed"},
            {"placement": "manual"}, {"placement": "Fixed"},
            {"format": "fp16"}, {"resident": 0}, {"resident": True}, {"ctx": 0}, {"ctx": False},
            {"backing": "nvme"}, {"seed": 0}, {"seed": True}, {"format": "nvfp4", "backing": "disk"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(base, **change)

    def test_seed_schedule_and_fixtures_are_required(self):
        spec = self.spec()
        doc = self.report()
        del doc["seed"]
        self.assert_rejects(doc, spec)
        for seed in ("5071", 5070, None, "5070 "):
            doc = self.report()
            doc["seed"] = seed
            self.assert_rejects(doc, spec)
        for reps in (0, 2, True):
            doc = self.report()
            doc["repetitions"] = reps
            self.assert_rejects(doc, spec)
        for fixture in BASELINE_DECODE_FIXTURES:
            doc = self.report()
            doc["results"] = [r for r in doc["results"] if r["test"] != f"tg {fixture}"]
            doc["summary"] = [s for s in doc["summary"] if s["test"] != f"tg {fixture}"]
            self.assert_rejects(doc, spec)
        for depth in BASELINE_PREFILL_DEPTHS:
            doc = self.report()
            doc["results"] = [r for r in doc["results"] if r["test"] != f"pp{depth}"]
            doc["summary"] = [s for s in doc["summary"] if s["test"] != f"pp{depth}"]
            self.assert_rejects(doc, spec)
        doc = self.report()
        doc["results"].append(self.prefill_result(32768))
        doc["summary"].append({"test": "pp32768", "tok_s_mean": 1.0, "tok_s_stddev": 0.0})
        self.assert_rejects(doc, spec)
        doc = self.report()
        doc["results"][3]["test"] = "pp65536"
        self.assert_rejects(doc, spec)
        doc = self.report()
        doc["lossy"] = ["--relaxed-drafting"]
        self.assert_rejects(doc, spec)

    def test_results_and_summary_must_follow_producer_order(self):
        spec = self.spec()
        row = self.observe_report(spec=spec)
        self.assertEqual([d.test for d in row.metrics.decode], ["tg conv", "tg struct", "tg prose"])
        self.assertEqual([p.test for p in row.metrics.prefill], ["pp16384", "pp65536"])
        doc = self.report(spec)
        doc["results"][-2:] = list(reversed(doc["results"][-2:]))
        self.assert_rejects(doc, spec)
        doc = self.report(spec)
        doc["results"][0], doc["results"][1] = doc["results"][1], doc["results"][0]
        self.assert_rejects(doc, spec)
        doc = self.report(spec)
        doc["summary"][-3:] = list(reversed(doc["summary"][-3:]))
        self.assert_rejects(doc, spec)

    def test_fourth_grammar_result_and_summary_are_rejected(self):
        spec = self.spec()
        result = self.decode_result("grammar")
        summary = {"test": "tg grammar", "tok_s_mean": result["tok_s"], "tok_s_stddev": 0.0,
                   "accept_pct_mean": result["acceptance_pct"], "draft_len_mean": result["mean_draft_len"]}
        doc = self.report(spec)
        doc["results"].insert(3, result)
        doc["summary"].append(summary)
        self.assert_rejects(doc, spec)

    def test_pinned_fixture_geometry_matches_checked_in_fixtures(self):
        self.assertEqual(tuple(len(part) for part in self.prefill_parts), BASELINE_PREFILL_PARTS)
        for depth in BASELINE_PREFILL_DEPTHS:
            body = (BASELINE_PREFILL_PARTS[1] * depth + 8192) // 16384
            expected = BASELINE_PREFILL_PARTS[0] + BASELINE_PREFILL_NONCE + body + BASELINE_PREFILL_PARTS[2]
            self.assertEqual(BASELINE_PREFILL_PROMPT_TOKENS[depth], expected)
        for name, toks in self.fixture_ids.items():
            self.assertEqual(len(toks), BASELINE_DECODE_PROMPT_TOKENS[name])
        max_id = max(max(toks) for toks in (*self.fixture_ids.values(), *self.prefill_parts))
        self.assertEqual(max_id, BASELINE_FIXTURE_MAX_ID)
        minimum = max(
            max(prompt + BASELINE_PREFILL_MAX_NEW[depth] for depth, prompt in BASELINE_PREFILL_PROMPT_TOKENS.items()),
            max(BASELINE_DECODE_PROMPT_TOKENS[name] + BASELINE_DECODE_MAX_NEW[name]
                for name in BASELINE_DECODE_FIXTURES),
        )
        self.assertEqual(BASELINE_MIN_CONTEXT, minimum)

    def test_prefill_rejects_warm_truncated_and_overlong_requests(self):
        spec = self.spec()
        for index, depth in ((3, 16384), (4, 65536)):
            expected = BASELINE_PREFILL_PROMPT_TOKENS[depth]
            for prompt, reused, label in ((depth + 11, 0, "old"), (expected - 1, 0, "truncated"),
                                          (expected + 1, 0, "overlong"), (expected, 1, "warm")):
                doc = self.report(spec)
                row = doc["results"][index]
                row["prompt_tokens"] = prompt
                row["reused_tokens"] = reused
                row["engine_tok_s"] = (prompt - reused) / (row["prompt_ms"] / 1000.0)
                wall = row["first_token_s"] if row["first_token_s"] > 0 else row["wall_s"]
                row["wall_tok_s"] = prompt / wall
                for summary in doc["summary"]:
                    if summary["test"] == row["test"]:
                        summary["tok_s_mean"] = row["engine_tok_s"]
                with self.subTest(depth=depth, case=label), self.assertRaises(ValueError):
                    self.observe_report(doc, spec)
        small = self.spec(ctx=65536)
        self.assert_rejects(self.report(small), small)
        for bad in (str(BASELINE_FIXTURE_MAX_ID), "0", "abc", ""):
            doc = self.report(spec)
            doc["engine_info"]["logit_bias"] = bad
            with self.subTest(logit_bias=bad), self.assertRaises(ValueError):
                self.observe_report(doc, spec)

    def test_decode_budgets_and_window_mix_arithmetic(self):
        spec = self.spec()
        for index, name in enumerate(BASELINE_DECODE_FIXTURES):
            doc = self.report(spec)
            row = doc["results"][index]
            tokens = BASELINE_DECODE_MAX_NEW[name] + 1
            row["tokens"] = tokens
            row["tok_s"] = tokens / (row["decode_ms"] / 1000.0)
            row["tokens_per_pass"] = tokens / (tokens - row["accepted"])
            for summary in doc["summary"]:
                if summary["test"] == row["test"]:
                    summary["tok_s_mean"] = row["tok_s"]
            with self.subTest(fixture=name), self.assertRaises(ValueError):
                self.observe_report(doc, spec)
        for change in ({"mix_verify_ms": 9.0}, {"verify_ms_by_t": {"2": 0.0, "3": 4.0}},
                       {"verify_ms_by_t": {"3": 4.0}, "window_share_by_t": {"2": 0.75, "3": 0.25}}):
            doc = self.report(spec)
            doc["results"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.observe_report(doc, spec)

    def test_bench_and_engine_identity_are_observed_separately(self):
        spec = self.spec()
        for key in ("commit", "context", "kv", "logit_bias", "spec", "kv_resident", "expert_slots"):
            doc = self.report(spec)
            del doc["engine_info"][key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.observe_report(doc, spec)
        for key, value in (("commit", "0000000000"), ("commit", spec.sha[:10] + "-dirty"),
                           ("context", str(spec.ctx - 1)), ("kv", "int8"), ("engine", "other-engine"),
                           ("logit_bias", str(BASELINE_FIXTURE_MAX_ID)),
                           ("spec", "0"), ("spec", "33"), ("spec", "8 "), ("spec", "abc"),
                           ("batch_slots", "2"),
                           ("kv_resident", "65536"), ("kv_resident", "0"), ("kv_resident", "32768 "),
                           ("expert_slots", "97"), ("expert_slots", "0"), ("expert_slots", "abc")):
            doc = self.report(spec)
            doc["engine_info"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.observe_report(doc, spec)

    def test_captured_argv_controls_configuration_and_placement(self):
        spec = self.spec()
        base = list(self.argv(spec))

        def replaced(argv, flag, value):
            out = list(argv)
            out[out.index(flag) + 1] = value
            return out

        def without(argv, flag):
            out = []
            i = 0
            while i < len(argv):
                if argv[i] == flag:
                    i += 2
                else:
                    out.append(argv[i])
                    i += 1
            return out

        cases = (
            replaced(base, "--max-context", "131072"),
            replaced(base, "--kv", "int8"),
            replaced(base, "--kv-resident", "65536"),
            base + ["--max-context", "262144"],
            base + ["--kv", "nvfp4"],
            base + ["--kv-resident", "32768"],
            base + ["--max-context"],
            without(base, "--max-context"),
            without(base, "--kv"),
            without(base, "--kv-resident"),
            base + ["--kv-disk", "/synthetic/disk"],
            without(base, "--expert-cache"),
            without(base, "--adapt-swaps"),
            replaced(base, "--expert-cache", "auto"),
            replaced(base, "--expert-cache", "0"),
            replaced(base, "--adapt-swaps", "96"),
            base + ["--expert-cache", "96"],
            [],
        )
        for argv in cases:
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                self.observe_report(self.report(spec), spec, argv=tuple(argv))

        disk = self.spec(format="int8", backing="disk")
        disk_argv = list(self.argv(disk))
        for argv in (without(disk_argv, "--kv-disk"), disk_argv + ["--kv-disk", "/synthetic/other"],
                     disk_argv + ["--kv-disk"]):
            with self.subTest(disk_argv=argv), self.assertRaises(ValueError):
                self.observe_report(self.report(disk), disk, argv=tuple(argv))

        auto = self.spec(placement="auto")
        auto_argv = list(self.argv(auto))
        for argv in (auto_argv + ["--expert-cache", "96"], auto_argv + ["--adapt-swaps", "0"]):
            with self.subTest(auto_argv=argv), self.assertRaises(ValueError):
                self.observe_report(self.report(auto), auto, argv=tuple(argv))
        for argv in (auto_argv + ["--expert-cache", "auto"], auto_argv + ["--expert-cache", "0"],
                     auto_argv + ["--adapt-swaps", "96"]):
            with self.subTest(auto_ok=argv):
                doc = self.report(auto, argv=argv)
                self.assertEqual(self.observe_report(doc, auto, argv=tuple(argv)).outcome, "success")
        for bad in ("--kv nvfp4", ("--kv", 3), ("--kv", ""), ("--kv", "two\nlines")):
            with self.subTest(bad_argv=bad), self.assertRaises(ValueError):
                self.observe_report(self.report(spec), spec, argv=bad)

    def test_observed_spec_controls_resident_floor_disk_minimum_and_mean_t(self):
        base = self.spec()
        wide = self.spec(resident=65536)
        wide_argv = tuple(list(self.argv(wide)) + ["--spec", "32"])
        doc = self.report(wide, argv=wide_argv)
        doc["engine_info"]["spec"] = "32"
        doc["engine_info"]["kv_resident"] = "65792"
        self.assertEqual(self.observe_report(doc, wide, argv=wide_argv).outcome, "success")
        doc = self.report(wide, argv=wide_argv)
        doc["engine_info"]["spec"] = "32"
        self.assert_rejects(doc, wide, argv=wide_argv)

        floor = self.spec(resident=20000)
        floor_argv = tuple(list(self.argv(floor)) + ["--spec", "10", "--suffix-draft", "0"])
        doc = self.report(floor, argv=floor_argv)
        doc["engine_info"]["spec"] = "10"
        doc["engine_info"]["kv_resident"] = "20560"
        self.assertEqual(self.observe_report(doc, floor, argv=floor_argv).outcome, "success")
        doc = self.report(floor, argv=floor_argv)
        doc["engine_info"]["spec"] = "10"
        doc["engine_info"]["kv_resident"] = "20480"
        self.assert_rejects(doc, floor, argv=floor_argv)

        rounded = self.spec(resident=20481)
        doc = self.report(rounded)
        doc["engine_info"]["kv_resident"] = "20484"
        self.assertEqual(self.observe_report(doc, rounded).outcome, "success")
        doc = self.report(rounded)
        doc["engine_info"]["kv_resident"] = "20481"
        self.assert_rejects(doc, rounded)

        disk_wide = self.spec(format="int8", backing="disk", resident=65792)
        disk_argv = tuple(list(self.argv(disk_wide)) + ["--spec", "32"])
        doc = self.report(disk_wide, argv=disk_argv)
        doc["engine_info"]["spec"] = "32"
        doc["engine_info"]["kv_resident"] = "65792"
        self.assertEqual(self.observe_report(doc, disk_wide, argv=disk_argv).outcome, "success")
        below = self.spec(format="int8", backing="disk", resident=65536)
        below_argv = tuple(list(self.argv(below)) + ["--spec", "32"])
        doc = self.report(below, argv=below_argv)
        doc["engine_info"]["spec"] = "32"
        doc["engine_info"]["kv_resident"] = "65792"
        self.assert_rejects(doc, below, argv=below_argv)

        doc = self.report(base)
        doc["results"][0]["mean_t"] = 0.0
        self.assert_rejects(doc, base)
        doc = self.report(base)
        doc["results"][0]["mean_t"] = 9.0
        self.assert_rejects(doc, base)
        doc = self.report(base)
        doc["results"][0]["verify_ms_by_t"] = {"2": 2.0, "9": 4.0}
        doc["results"][0]["window_share_by_t"] = {"2": 0.75, "9": 0.25}
        self.assert_rejects(doc, base)
        for bad in ("0", "33", "abc"):
            doc = self.report(base)
            doc["engine_info"]["spec"] = bad
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                self.observe_report(doc, base)
        mismatch = tuple(list(self.argv(base)) + ["--spec", "16"])
        doc = self.report(base, argv=mismatch)
        self.assert_rejects(doc, base, argv=mismatch)

    def test_supported_single_slot_profile_modes_are_rejected(self):
        spec = self.spec()
        base = list(self.argv(spec))
        for extra in (("--max-running", "2"), ("--conversation-cache-mib", "1"),
                      ("--conversation-cache-disk-mib", "1"), ("--gpu", "0,1"),
                      ("--gpu-mode", "split"), ("--gpu-share", "1,1"), ("--spec", "33"),
                      ("--spec", "8", "--spec", "8")):
            argv = tuple(base + list(extra))
            doc = self.report(spec, argv=argv)
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.observe_report(doc, spec, argv=argv)
        self.assertEqual(self.observe_report(spec=spec).outcome, "success")

    def test_path_arguments_reject_embedded_option_tokens_and_keep_spaces(self):
        spec = self.spec()
        disk = self.spec(format="int8", backing="disk")
        for field, value in (("--model", "/synthetic/model --kv-disk /synthetic/other"),
                             ("--draft-log", "/tmp/r/draft.log --kv-disk /tmp/d/draft.log"),
                             ("--kv-disk", "/synthetic/disk --kv-disk /synthetic/other")):
            target = disk if field == "--kv-disk" else spec
            argv = list(self.argv(target))
            argv[argv.index(field) + 1] = value
            doc = self.report(target, argv=tuple(argv))
            if field == "--model":
                doc["model"] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.observe_report(doc, target, argv=tuple(argv))
        self.assertTrue(all(" " in word for word in (SYNTHETIC_MODEL, SYNTHETIC_DRAFT_LOG, SYNTHETIC_DISK)))
        self.assertEqual(self.observe_report(spec=disk).outcome, "success")
        self.assertEqual(self.observe_report(spec=spec).outcome, "success")

    def test_report_and_draft_log_join_effective_kv_and_fixed_slots(self):
        spec = self.spec()
        base = list(self.argv(spec))

        def replaced(argv, flag, value):
            out = list(argv)
            out[out.index(flag) + 1] = value
            return out

        def without(argv, flag):
            out = []
            i = 0
            while i < len(argv):
                if argv[i] == flag:
                    i += 2
                else:
                    out.append(argv[i])
                    i += 1
            return out

        for argv in (without(base, "--draft-log"), base + ["--draft-log", "/synthetic/extra/draft.log"],
                     without(base, "--model"), base + ["--model", SYNTHETIC_MODEL]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                self.observe_report(self.report(spec), spec, argv=tuple(argv))

        changed_argv = replaced(base, "--pool-workers", "9")
        self.assert_rejects(self.report(spec), spec, argv=tuple(changed_argv))
        doc = self.report(spec)
        doc["engine_args"] = doc["engine_args"].replace(" --draft-log " + SYNTHETIC_DRAFT_LOG, "")
        self.assert_rejects(doc, spec)
        doc = self.report(spec)
        doc["model"] = "/synthetic/other pack.basalt"
        self.assert_rejects(doc, spec)
        for field, value in (("kv_resident", "65536"), ("kv_resident", "0"), ("expert_slots", "97")):
            doc = self.report(spec)
            doc["engine_info"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.observe_report(doc, spec)

        auto = self.spec(placement="auto")
        auto_doc = self.report(auto)
        auto_doc["engine_info"]["kv_resident"] = str(spec.resident)
        auto_doc["engine_info"]["expert_slots"] = "96"
        self.assert_rejects(auto_doc, spec, argv=self.argv(spec))
        self.assert_rejects(self.report(spec), auto, argv=self.argv(auto))
        auto_int8_ram = self.spec(format="int8", placement="auto", backing="ram")
        fixed_int8_disk = self.spec(format="int8", placement="fixed", backing="disk")
        self.assert_rejects(self.report(auto_int8_ram), fixed_int8_disk, argv=self.argv(fixed_int8_disk))
        self.assert_rejects(self.report(fixed_int8_disk), auto_int8_ram, argv=self.argv(auto_int8_ram))
        self.assert_rejects(self.report(fixed_int8_disk), fixed_int8_disk,
                            argv=self.argv(self.spec(format="int8", placement="fixed", backing="ram")))

        full_ram = self.spec(format="int8", backing="ram", resident=self.spec().ctx)
        self.assertEqual(self.observe_report(self.report(full_ram), full_ram).outcome, "success")
        full_disk = self.spec(format="int8", backing="disk", resident=self.spec().ctx)
        self.assert_rejects(self.report(full_disk), full_disk)
        near_disk = self.spec(format="int8", backing="disk", resident=self.spec().ctx - 1)
        self.assert_rejects(self.report(near_disk), near_disk)
        doc = self.report(full_disk)
        doc["engine_info"]["kv_resident"] = str(spec.resident)
        self.assert_rejects(doc, full_disk)
        disk = self.spec(format="int8", backing="disk")
        doc = self.report(disk)
        doc["engine_info"]["kv_resident"] = "0"
        self.assert_rejects(doc, disk)

    def test_verify_window_widths_are_limited_to_producer_range(self):
        spec = self.spec()
        argv32 = tuple(list(self.argv(spec)) + ["--spec", "32"])
        good = self.report(spec, argv=argv32)
        good["engine_info"]["spec"] = "32"
        good["engine_info"]["kv_resident"] = "65792"
        good["results"][0].update({
            "verify_ms_by_t": {"1": 2.0, "32": 4.0},
            "window_share_by_t": {"1": 0.75, "32": 0.25},
        })
        self.assertEqual(self.observe_report(good, spec, argv=argv32).outcome, "success")
        for update in (
            {"verify_ms_by_t": {"2": 2.0, "33": 4.0}, "window_share_by_t": {"2": 0.75, "33": 0.25}},
            {"verify_ms_by_t": {"2": 2.0}, "window_share_by_t": {"2": 0.75, "33": 0.25},
             "mix_verify_ms": 1.5},
            {"verify_ms_by_t": {"0": 2.0, "3": 4.0}, "window_share_by_t": {"0": 0.75, "3": 0.25}},
        ):
            doc = self.report(spec, argv=argv32)
            doc["engine_info"]["spec"] = "32"
            doc["engine_info"]["kv_resident"] = "65792"
            doc["results"][0].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.observe_report(doc, spec, argv=argv32)
        doc = self.report(spec)
        doc["results"][0].update({"verify_ms_by_t": {"1": 2.0, "9": 4.0},
                                   "window_share_by_t": {"1": 0.75, "9": 0.25}})
        self.assert_rejects(doc, spec)

    def test_human_output_planner_json_and_strict_json_are_rejected(self):
        spec = self.spec()
        markdown = "| test | t/s |\n| --- | ---: |\n| tg conv | 1 |\n"
        planner = json.dumps({"memory": {"verdict": "ram"}, "max_context": 262144})
        for text in (markdown, planner, "{", "[]", "null"):
            with self.subTest(text=text[:20]), self.assertRaises(ValueError):
                BaselineRow.observe(spec, Observation(
                    0, text, argv=self.argv(spec), fixture_sha256_before=self.fixture_sha256,
                    fixture_sha256_after=self.fixture_sha256))
        doc = self.report()
        text = json.dumps(doc, allow_nan=False).replace('"seed": "5070"', '"seed": "5070", "seed": "5070"')
        with self.assertRaises(ValueError):
            BaselineRow.observe(spec, Observation(
                0, text, argv=self.argv(spec), fixture_sha256_before=self.fixture_sha256,
                fixture_sha256_after=self.fixture_sha256))
        text = json.dumps(doc, allow_nan=False).replace('"sm_mhz": 2000', '"sm_mhz": NaN')
        with self.assertRaises(ValueError):
            BaselineRow.observe(spec, Observation(
                0, text, argv=self.argv(spec), fixture_sha256_before=self.fixture_sha256,
                fixture_sha256_after=self.fixture_sha256))

    def test_metrics_validation_rejects_bad_samples(self):
        spec = self.spec()
        mutations = (
            ("result", 0, "tokens", 0), ("result", 0, "decode_ms", 0.0),
            ("result", 0, "tok_s", 999.0), ("result", 0, "acceptance_pct", 1.0),
            ("result", 0, "tokens_per_pass", 99.0), ("result", 0, "finish", "error"),
            ("result", 0, "hits", 101), ("result", 0, "hit_pct", 1.0),
            ("result", 0, "mean_draft_len", 99.0), ("result", 0, "ms_per_window", 999.0),
            ("result", 0, "passes_per_s", 999.0), ("result", 0, "window_share_by_t", {"2": 0.5}),
            ("result", 0, "mean_t", 0.0), ("result", 0, "mean_t", 9.0),
            ("result", 0, "mix_verify_ms", 9.0), ("result", 0, "verify_ms_by_t", {"7": 1.0}),
            ("result", 0, "sm_mhz_after", 0),
            ("result", 3, "prompt_tokens", 100), ("result", 3, "engine_tok_s", 999.0),
            ("result", 3, "prompt_ms", 0.0), ("result", 3, "mem_mhz_after", -1),
        )
        for kind, index, key, value in mutations:
            with self.subTest(key=key, index=index):
                doc = self.report(spec)
                doc["results"][index][key] = value
                self.assert_rejects(doc, spec)
        for gpu_change in ({"gpus": []}, {"power_limit_w": 0.0}, {"sm_mhz": 0}, {"name": "/synthetic/gpu"}):
            with self.subTest(gpu_change=gpu_change):
                doc = self.report(spec)
                doc["gpus"][0].update(gpu_change)
                self.assert_rejects(doc, spec)
        for summary_value in (0.0, 999.0):
            doc = self.report(spec)
            doc["summary"][0]["tok_s_mean"] = summary_value
            self.assert_rejects(doc, spec)
        doc = self.report(spec)
        doc["summary"].append(dict(doc["summary"][0]))
        self.assert_rejects(doc, spec)
        doc = self.report(spec)
        doc["commit"] = "0000000000"
        self.assert_rejects(doc, spec)

    def test_rows_metrics_and_manifest_are_immutable_and_private_data_free(self):
        spec = self.spec(format="int8", backing="disk")
        row = self.observe_report(spec=spec)
        with self.assertRaises(FrozenInstanceError):
            row.exit = 9
        with self.assertRaises(FrozenInstanceError):
            Observation(0, "{}").exit = 1
        with self.assertRaises(FrozenInstanceError):
            row.metrics.decode[0].tok_s = 1.0
        builder = ManifestBuilder()
        builder.add(spec, Observation(
            0, json.dumps(self.report(spec), allow_nan=False), argv=self.argv(spec),
            fixture_sha256_before=self.fixture_sha256, fixture_sha256_after=self.fixture_sha256))
        builder.add(spec, Observation(2, refusal="memory plan refuses this context"))
        builder.add(spec, Observation(1, output="engine exited before READY\n"))
        with self.assertRaises(TypeError):
            replace(row, sha="0" * 40)
        with self.assertRaises(TypeError):
            BaselineRow(spec.sha, spec.pack_id, spec.ctx, spec.format, spec.resident, spec.placement,
                        row.exit, row.metrics, spec.seed, spec.backing, None)
        self.assertFalse(hasattr(row, "as_dict"))
        from tools import test_qsa_baseline as module
        self.assertFalse(hasattr(module, "manifest_dict"))
        self.assertFalse(hasattr(module, "manifest_json"))
        text = builder.to_json()
        self.assertNotIn("/synthetic", text)
        self.assertNotIn("fixture pack", text)
        self.assertNotIn("work dir", text)
        self.assertNotIn("draft.log", text)
        self.assertNotIn("disk dir", text)
        self.assertNotIn('"engine_args"', text)
        self.assertNotIn('"model"', text)
        parsed = json.loads(text)
        self.assertEqual(parsed["schema"], MANIFEST_SCHEMA)
        self.assertEqual(len(parsed["rows"]), 3)
        self.assertEqual([r["exit"] for r in parsed["rows"]], [0, 2, 1])
        self.assertIsNone(parsed["rows"][1]["metrics"])
        self.assertIsNone(parsed["rows"][2]["metrics"])
        self.assertEqual(parsed["rows"][1]["refusal"], "memory plan refuses this context")
        self.assertIsNone(parsed["rows"][2]["refusal"])
        for toks in self.fixture_ids.values():
            joined = ",".join(map(str, toks))
            self.assertNotIn(joined, text)

    def test_fixture_sha256_capture_pins_all_four_inputs(self):
        from tools.test_bench_fixtures import BENCH
        from tools import test_qsa_baseline as module
        expected = {
            name: hashlib.sha256((BENCH / f"{name}.ids").read_bytes()).hexdigest()
            for name in ("conv", "struct", "prose", "prefill")
        }
        self.assertEqual(getattr(module, "BASELINE_FIXTURE_SHA256", None), expected)
        spec = self.spec()
        text = json.dumps(self.report(spec), allow_nan=False)
        with self.assertRaises(ValueError):
            BaselineRow.observe(spec, Observation(0, text, argv=self.argv(spec)))
        builder = ManifestBuilder()
        row = builder.add(spec, Observation(
            0, text, argv=self.argv(spec),
            fixture_sha256_before=expected, fixture_sha256_after=expected))
        self.assertEqual(row.outcome, "success")
        serialized = builder.to_json()
        for digest in expected.values():
            self.assertIn(digest, serialized)
        self.assertNotIn(str(BENCH), serialized)
        for field in ("fixture_sha256_before", "fixture_sha256_after"):
            for bad in ({**expected, "conv": "0" * 64},
                        {k: v for k, v in expected.items() if k != "prefill"},
                        {**expected, "grammar": expected["conv"]},
                        {**expected, "conv": expected["conv"].upper()}):
                kwargs = {field: bad,
                          ("fixture_sha256_after" if field == "fixture_sha256_before"
                           else "fixture_sha256_before"): expected}
                with self.subTest(field=field, keys=sorted(bad)), self.assertRaises(ValueError):
                    BaselineRow.observe(spec, Observation(0, text, argv=self.argv(spec), **kwargs))

    def test_width_narrowing_sizes_kv_from_requested_width(self):
        spec = self.spec(resident=65536)
        argv = tuple(list(self.argv(spec)) + ["--spec", "32"])
        doc = self.report(spec, argv=argv)
        doc["engine_info"]["spec"] = "8"
        doc["engine_info"]["kv_resident"] = "65792"
        self.assertEqual(self.observe_report(doc, spec, argv=argv).outcome, "success")
        disk = self.spec(format="int8", backing="disk", resident=65792)
        disk_argv = tuple(list(self.argv(disk)) + ["--spec", "32"])
        doc = self.report(disk, argv=disk_argv)
        doc["engine_info"]["spec"] = "8"
        doc["engine_info"]["kv_resident"] = "65792"
        self.assertEqual(self.observe_report(doc, disk, argv=disk_argv).outcome, "success")
        below = self.spec(format="int8", backing="disk", resident=65536)
        below_argv = tuple(list(self.argv(below)) + ["--spec", "32"])
        doc = self.report(below, argv=below_argv)
        doc["engine_info"]["spec"] = "8"
        doc["engine_info"]["kv_resident"] = "65792"
        self.assert_rejects(doc, below, argv=below_argv)
        narrow = self.spec()
        doc = self.report(narrow)
        doc["engine_info"]["spec"] = "16"
        self.assert_rejects(doc, narrow)

    def test_auto_adaptation_single_bus_and_pool_workers_are_checked(self):
        auto = self.spec(placement="auto")
        auto_argv = list(self.argv(auto))
        for extra in (("--adapt-every", "0"), ("--adapt-swaps", "0"),
                      ("--adapt-every", "-1"), ("--adapt-every", "abc")):
            argv = tuple(auto_argv + list(extra))
            doc = self.report(auto, argv=argv)
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.observe_report(doc, auto, argv=argv)
        argv = tuple(auto_argv + ["--adapt-every", "2", "--adapt-swaps", "4"])
        doc = self.report(auto, argv=argv)
        self.assertEqual(self.observe_report(doc, auto, argv=argv).outcome, "success")
        spec = self.spec()
        for gpus in ("0000:01:00.0,0000:02:00.0", "", "0000:01:00.0,", "gpu0"):
            doc = self.report(spec)
            doc["engine_info"]["gpus"] = gpus
            with self.subTest(gpus=gpus), self.assertRaises(ValueError):
                self.observe_report(doc, spec)
        for key, value in (("gpus", None), ("pool_workers", "4"), ("pool_workers", "0"),
                           ("pool_workers", None)):
            doc = self.report(spec)
            if value is None:
                del doc["engine_info"][key]
            else:
                doc["engine_info"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.observe_report(doc, spec)
        base = list(self.argv(spec))
        for flag in ("--gpu", "--pool-workers"):
            i = base.index(flag)
            argv = tuple(base[:i] + base[i + 2:])
            doc = self.report(spec, argv=argv)
            with self.subTest(missing=flag), self.assertRaises(ValueError):
                self.observe_report(doc, spec, argv=argv)

    def test_power_limit_and_serialized_identity_text_are_constrained(self):
        spec = self.spec()
        for good in ("unknown", "250 W"):
            doc = self.report(spec)
            doc["power_limit"] = good
            self.assertEqual(self.observe_report(doc, spec).outcome, "success")
        for bad in ("home 100 W", "lab", "100.0 W", "0 W", "100W", "100 W extra",
                    "100 w", "-5 W", "1 W 2 W"):
            doc = self.report(spec)
            doc["power_limit"] = bad
            with self.subTest(power=bad), self.assertRaises(ValueError):
                self.observe_report(doc, spec)
        for field, bad in (("engine_version", "my laptop"), ("build_type", "Release custom"),
                           ("cuda_toolkit", "test-toolkit"), ("driver", "someone driver"),
                           ("cuda_driver", "test-cuda-driver")):
            doc = self.report(spec)
            doc[field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                self.observe_report(doc, spec)
        doc = self.report(spec)
        doc["gpus"][0]["name"] = "gpu; personal label"
        self.assert_rejects(doc, spec)

    def test_window_averages_must_be_at_least_one(self):
        spec = self.spec()
        for field, value in (("mean_t", 0.5), ("mean_t", 0.999),
                             ("tokens_per_window", 0.5), ("tokens_per_window", 0.0)):
            doc = self.report(spec)
            doc["results"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.observe_report(doc, spec)
        doc = self.report(spec)
        doc["results"][0]["mean_t"] = 1.0
        doc["results"][0]["tokens_per_window"] = 1.0
        self.assertEqual(self.observe_report(doc, spec).outcome, "success")

    def test_generated_malformed_inputs_with_real_builder_and_actual_fixtures(self):
        spec = self.spec()
        base = self.report(spec)
        actual_ids = [toks for toks in self.fixture_ids.values()]
        for key in sorted(base):
            with self.subTest(missing=key):
                doc = self.report(spec)
                del doc[key]
                self.assert_rejects(doc, spec)
            with self.subTest(wrong_type=key):
                doc = self.report(spec)
                old = doc[key]
                doc[key] = {} if isinstance(old, list) else ([] if isinstance(old, (dict, str, int)) else "x")
                self.assert_rejects(doc, spec)
        for payload in actual_ids:
            doc = self.report(spec)
            doc["prompt_ids"] = payload
            self.assert_rejects(doc, spec)
            doc = self.report(spec)
            doc["results"][0]["prompt_ids"] = payload
            self.assert_rejects(doc, spec)
            doc = self.report(spec)
            doc["gpus"][0]["ids"] = payload
            self.assert_rejects(doc, spec)
        for key in sorted(_GPU_KEYS):
            doc = self.report(spec)
            del doc["gpus"][0][key]
            self.assert_rejects(doc, spec)
        for key in ("commit", "context", "kv", "logit_bias", "spec", "kv_resident", "expert_slots"):
            doc = self.report(spec)
            del doc["engine_info"][key]
            self.assert_rejects(doc, spec)
        for bad_args in ("", " \n", "--kv\x00nvfp4"):
            doc = self.report(spec)
            doc["engine_args"] = bad_args
            self.assert_rejects(doc, spec)
        for index in range(len(base["results"])):
            for key in sorted(base["results"][index]):
                with self.subTest(index=index, missing=key):
                    doc = self.report(spec)
                    del doc["results"][index][key]
                    self.assert_rejects(doc, spec)
        for index in range(len(base["summary"])):
            for key in sorted(base["summary"][index]):
                with self.subTest(summary=index, missing=key):
                    doc = self.report(spec)
                    del doc["summary"][index][key]
                    self.assert_rejects(doc, spec)


if __name__ == "__main__":
    unittest.main()
