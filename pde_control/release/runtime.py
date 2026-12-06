"""Local files, immutable bindings, and transactional phase journals."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3

from pde_control.records import canonical, digest as record_digest, file_hash, read_json
from pde_control.release.seeds import e10_seed, e11_seed

KINDS = ("seal", "free_model", "free_controller", "decision", "outcome", "primary_truth", "truth")


REHEARSAL_NAMESPACE = "e10/rehearsal"



@contextmanager
def bundle_transaction(lock_path):
    """Serialize writers of one immutable dataset across local controller jobs."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lease, fcntl.LOCK_UN)


def digest(value) -> str:
    return hashlib.sha256(_encode(value).encode()).hexdigest()


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class _UnitLedger:
    def __init__(self, path: Path, *, namespace: str, registration_hash: str | None = None):
        self.path = Path(path)
        self.namespace = namespace
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""CREATE TABLE IF NOT EXISTS binding(
                namespace TEXT PRIMARY KEY, registration_sha256 TEXT)""")
            rows = connection.execute("SELECT namespace, registration_sha256 FROM binding").fetchall()
            if rows and rows != [(namespace, registration_hash)]:
                raise ValueError("Ledger is bound to a different protocol or scope")
            connection.execute("""CREATE TABLE IF NOT EXISTS unit(
                id TEXT PRIMARY KEY, methods TEXT NOT NULL)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS event(
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                unit TEXT NOT NULL REFERENCES unit(id),
                kind TEXT NOT NULL, method TEXT NOT NULL,
                at_utc TEXT NOT NULL, sha256 TEXT NOT NULL,
                UNIQUE(unit, kind, method))""")
            connection.execute("""CREATE TABLE IF NOT EXISTS payload(
                seq INTEGER PRIMARY KEY REFERENCES event(seq), body TEXT NOT NULL)""")
            if not rows:
                if registration_hash is not None and connection.execute("SELECT 1 FROM unit LIMIT 1").fetchone():
                    raise ValueError("Production binding requires a fresh ledger")
                connection.execute("INSERT INTO binding VALUES(?,?)", (namespace, registration_hash))

    def add_unit(self, unit: str, methods: tuple[str, ...]) -> None:
        if not unit.startswith(self.namespace + "/"):
            raise ValueError("Unit is outside this ledger's namespace")
        if (not methods or len(set(methods)) != len(methods)
                or any(not method for method in methods)):
            raise ValueError("Each unit requires distinct declared controller methods")
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            encoded = json.dumps(sorted(methods))
            declared = connection.execute("SELECT methods FROM unit WHERE id=?", (unit,)).fetchone()
            if declared is None:
                connection.execute("INSERT INTO unit VALUES(?,?)", (unit, encoded))
            elif declared[0] != encoded:
                raise ValueError("Existing unit declares different controller methods")

    def record(self, unit: str, kind: str, payload, *, method: str = "") -> dict:
        if kind not in KINDS:
            raise ValueError(f"Unexpected event kind: {kind}")
        encoded = _encode(payload)
        sha = hashlib.sha256(encoded.encode()).hexdigest()
        with sqlite3.connect(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            unit_row = connection.execute("SELECT methods FROM unit WHERE id=?", (unit,)).fetchone()
            if unit_row is None:
                raise ValueError("Unit must be declared before measurement")
            methods = set(json.loads(unit_row[0]))
            events = list(connection.execute(
                "SELECT kind, method, at_utc, sha256, seq FROM event WHERE unit=? ORDER BY seq", (unit,)))
            existing = {(row[0], row[1]): row for row in events}
            prior = existing.get((kind, method))
            if prior:
                if prior[3] != sha:
                    raise ValueError("Event already recorded with a different payload")
                return {"unit": unit, "kind": kind, "method": method, "at_utc": prior[2], "sha256": sha}
            if kind in {"seal", "free_controller", "outcome"}:
                if method not in methods:
                    raise ValueError("Event requires a predeclared controller")
            elif method:
                raise ValueError("Event must use unit scope")
            sealed = all(("seal", m) in existing for m in methods)
            decided = ("decision", "") in existing
            fully_read = all(("free_controller", m) in existing for m in methods)
            primary = methods - {"MPC"}
            conditions = {
                "seal": True,
                "free_model": sealed,
                "free_controller": decided,
                "decision": ("free_model", "") in existing,
                "outcome": fully_read,
                "primary_truth": bool(primary) and all(("outcome", m) in existing for m in primary)
                and ("truth", "") not in existing,
                "truth": all(("outcome", m) in existing for m in methods),
            }
            if not conditions[kind]:
                raise ValueError(f"Prerequisite event missing: {kind}/{method}")
            if kind == "decision":
                reads = payload.get("controller_reading_sha256") if isinstance(payload, dict) else None
                if reads is not None and set(reads) != methods:
                    raise ValueError("Decision must bind all declared controller reading payloads")
            elif kind == "free_controller":
                sequence = existing[("decision", "")][4]
                body = connection.execute("SELECT body FROM payload WHERE seq=?", (sequence,)).fetchone()
                decision = json.loads(body[0]) if body is not None else None
                reads = decision.get("controller_reading_sha256") if isinstance(decision, dict) else None
                if reads is not None and reads[method] != sha:
                    raise ValueError("Controller reading differs from its precommitted decision binding")
            elif kind == "truth" and ("primary_truth", "") in existing:
                if existing["primary_truth", ""][3] != sha:
                    raise ValueError("Final truth diagnostics differ from the sealed primary diagnostics")
            at = utcnow()
            if events and at <= events[-1][2]:
                raise RuntimeError("Recording clock did not advance")
            inserted = connection.execute("INSERT INTO event(unit, kind, method, at_utc, sha256) VALUES(?,?,?,?,?)",
                                          (unit, kind, method, at, sha))
            connection.execute("INSERT INTO payload VALUES(?,?)", (inserted.lastrowid, encoded))
            return {"unit": unit, "kind": kind, "method": method, "at_utc": at, "sha256": sha}

    def payload(self, unit, kind, method=""):
        with sqlite3.connect(self.path) as connection:
            row = connection.execute("""SELECT payload.body, event.sha256 FROM event JOIN payload USING(seq)
                WHERE unit=? AND kind=? AND method=?""", (unit, kind, method)).fetchone()
        if row is None:
            raise KeyError((unit, kind, method))
        value = json.loads(row[0])
        if digest(value) != row[1]:
            raise ValueError("Ledger payload does not match its sealed digest")
        return value

    def export(self) -> list[dict]:
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute("SELECT * FROM event ORDER BY seq")]


class RehearsalLedger(_UnitLedger):
    def __init__(self, path: Path):
        if "production" in Path(path).resolve().parts:
            raise ValueError("A rehearsal ledger requires an isolated path")
        super().__init__(path, namespace=REHEARSAL_NAMESPACE)


NATURAL = ("LR", "DPC")


CORRECTED = ("corrected_LR", "corrected_DPC")


METHODS = NATURAL + CORRECTED


METHOD_PHASES = frozenset({"natural_design", "corrected_design", "reading", "outcome"})


def all_methods(kind, methods):
    return {(kind, method) for method in methods}


PREREQUISITES = {
    "fit": set(), "estimate": {("fit", "")}, "natural_design": {("estimate", "")},
    "identify": all_methods("natural_design", NATURAL), "corrected_design": {("identify", "")},
    "free_model": all_methods("corrected_design", CORRECTED), "decision": {("free_model", "")},
    "reading": {("decision", "")}, "outcome": all_methods("reading", METHODS),
    "truth": all_methods("outcome", METHODS),
}


def verify_key(kind, method):
    if kind not in PREREQUISITES:
        raise ValueError(f"Unknown E11 phase: {kind}")
    expected = (NATURAL if kind == "natural_design" else CORRECTED if kind == "corrected_design"
                else METHODS if kind in METHOD_PHASES else ("",))
    if method not in expected:
        raise ValueError(f"Wrong scope for E11 phase {kind}: {method}")


def validate_append(existing, kind, method, payload):
    verify_key(kind, method)
    if missing := PREREQUISITES[kind] - existing.keys():
        raise ValueError(f"E11 phase {kind}/{method} requires {sorted(missing)}")
    if kind == "decision":
        commits = payload.get("controller_reading_sha256")
        if not isinstance(commits, dict) or set(commits) != set(METHODS) or any(
                not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value)
                for value in commits.values()):
            raise ValueError("E11 decisions must commit all four controller reading payloads")
    elif kind == "reading" and record_digest(payload) != existing["decision", ""]["payload"]["controller_reading_sha256"][method]:
        raise ValueError("E11 controller reading differs from its committed decision digest")
    elif kind in {"outcome", "truth"} and payload.get("information") != "truth":
        raise ValueError("Evaluation and truth diagnostics require a truth label")


class E11Ledger:
    def __init__(self, path, binding):
        self.path = Path(path)
        self.binding = binding
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS binding(value TEXT NOT NULL)")
            first = db.execute("SELECT value FROM binding").fetchall()
            if not first:
                db.execute("INSERT INTO binding VALUES(?)", (canonical(binding),))
            elif first != [(canonical(binding),)]:
                raise ValueError("E11 ledger binds a different release, identity or frozen input")
            db.execute("CREATE TABLE IF NOT EXISTS event(seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, "
                       "method TEXT NOT NULL, at_utc TEXT NOT NULL, sha256 TEXT NOT NULL, body TEXT NOT NULL, "
                       "UNIQUE(kind, method))")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    @staticmethod
    def read_events(db):
        output = {}
        last = None
        for kind, method, at, checksum, body in db.execute(
                "SELECT kind,method,at_utc,sha256,body FROM event ORDER BY seq"):
            payload = json.loads(body)
            if (last is not None and at <= last) or record_digest(payload) != checksum:
                raise ValueError("E11 event chronology or payload digest differs from the seal")
            validate_append(output, kind, method, payload)
            output[kind, method] = {"kind": kind, "method": method, "at_utc": at,
                                     "sha256": checksum, "payload": payload}
            last = at
        return output

    def events(self):
        with closing(self.connect()) as db:
            return self.read_events(db)

    def get(self, kind, method=""):
        return self.events()[kind, method]["payload"]

    def require(self, kind, method=""):
        verify_key(kind, method)
        if missing := PREREQUISITES[kind] - self.events().keys():
            raise ValueError(f"E11 computation {kind}/{method} requires {sorted(missing)}")

    def record(self, kind, payload, method=""):
        encoded = canonical(payload)
        frozen = json.loads(encoded)
        checksum = record_digest(frozen)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = self.read_events(db)
            prior = existing.get((kind, method))
            if prior is not None:
                if prior["sha256"] != checksum:
                    raise ValueError("E11 cannot replace an already sealed payload")
                return prior
            validate_append(existing, kind, method, frozen)
            at = utcnow()
            if existing and at <= next(reversed(existing.values()))["at_utc"]:
                raise RuntimeError("E11 recording clock did not advance")
            db.execute("INSERT INTO event(kind,method,at_utc,sha256,body) VALUES(?,?,?,?,?)",
                       (kind, method, at, checksum, encoded))
        return {"kind": kind, "method": method, "at_utc": at, "sha256": checksum, "payload": frozen}

    def receipt(self):
        events = self.events()
        if ("truth", "") not in events:
            raise ValueError("E11 unit receipt requires the final truth diagnostic seal")
        get = lambda kind, method="": events[kind, method]["payload"]
        return {"schema": "e11-oned-unit-v1", **self.binding["identity"], "binding": self.binding,
                "free_model": get("free_model"), "decisions": get("decision"),
                "controller_readings": {method: get("reading", method) for method in METHODS},
                "outcomes": {method: get("outcome", method) for method in METHODS},
                "truth": get("truth"), "events": list(events.values())}


ROOT = Path("runs/e11/oned")


DOCS = Path("docs/e11/oned")


PLATFORMS = ("P1", "P2", "P3", "P4")


ARCHITECTURES = {"deeponet": "DeepONet", "fno": "FNO", "unet": "U-Net"}


TIERS = ("LOG0", "LOG2", "LOG3", "LOG4", "EP3", "EP4")


SEED_COUNT = 12


def utc(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("E11 authorization requires UTC-offset timestamps")
    return result


def confined(path, parent=None):
    path = Path(path)
    if (path.is_absolute() or ".." in path.parts or path.resolve() != Path.cwd() / path or
            (parent is not None and (not path.is_relative_to(parent) or path == parent))):
        raise ValueError(f"Invalid E11 project path: {path}")
    return path


def pin(path):
    path = confined(path)
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": file_hash(path)}


def checked(record):
    actual = pin(record["path"])
    if actual != record:
        raise ValueError(f"E11 input differs from sealed bytes: {record['path']}")
    return Path(record["path"])


def identity(platform, architecture, tier, index, *, mode="production"):
    if (platform not in PLATFORMS or architecture not in ARCHITECTURES or tier not in TIERS or
            type(index) is not int or not 0 <= index < SEED_COUNT or mode not in {"production", "rehearsal"}):
        raise ValueError("E11 model is outside the admitted A-prime grid")
    key = f"A/{platform}/{architecture}/{tier}/{index:02d}"
    return {"unit_id": f"e11/oned/{mode}/{key}", "cluster_id": f"{platform}/{tier}/{index}",
            "platform": platform, "architecture": architecture, "backbone": ARCHITECTURES[architecture],
            "tier": tier, "seed_index": index}


INPUT_MANIFEST_SCHEMA = "closed-loop-surrogates-science-inputs-v1"
ANALYSIS_SETTINGS = Path("docs/e10/preregistration/analysis_config.json")
PORTABLE = Path("docs/e10/preregistration/frozen_platform_inputs.json")
MPC_ROUTES = Path("docs/e10/preregistration/a100_mpc_reference_routes.json")
GATES = {"P1": "old01-fixed5Q-p1-mpc-revision", "P2": "old01-fixed5Q",
         "P3": "old02-fixed5Q", "P4": "old02-fixed5Q"}
LOCAL_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


class FrozenInputs:
    """Verify release pins before reading registered scientific settings."""

    def __init__(self, manifest, *, root=Path(".")):
        self.manifest = Path(manifest).resolve(strict=True)
        self.root = Path(root).resolve(strict=True)
        self.sha256 = file_hash(self.manifest)
        body = read_json(self.manifest)
        if body.get("schema") != INPUT_MANIFEST_SCHEMA or not body.get("files"):
            raise ValueError("Expected the public one-dimensional input manifest")
        self.files = body["files"]

    def pin(self, name):
        relative = Path(name)
        path = self.root / relative
        if (relative.is_absolute() or ".." in relative.parts or
                not path.resolve().is_relative_to(self.root) or
                path.resolve() != path or not path.is_file()):
            raise FileNotFoundError(f"Missing or non-confined frozen scientific input: {relative}")
        record = self.files[relative.as_posix()]
        observed = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        if observed != {key: record[key] for key in ("bytes", "sha256")}:
            raise ValueError(f"Frozen input does not match public manifest: {relative}")
        return {"path": relative.as_posix(), **observed}

    def read(self, name):
        file = self.pin(name)
        return read_json(self.root / file["path"])

    def sigma(self, platform, tier):
        if platform not in PLATFORMS or tier not in TIERS:
            raise ValueError("Unknown registered platform or data tier")
        if tier == "LOG0":
            return 0.
        bands = self.read(f"runs/e10/stage0/calibration/{platform}/decisions/sigma_bands.json")
        return float(bands["sigma" + tier[-1]])

    def gate(self, platform, architecture, *, include_mpc, only_dpc=False):
        if platform not in PLATFORMS:
            raise ValueError("Unknown platform")
        base = Path(f"runs/e10/stage0/platforms/{platform.lower()}")
        path = base / "gates12" / f"{GATES[platform]}.json"
        gate, gate_pin = self.read(path), self.pin(path)
        if not gate["passed"]:
            raise ValueError("Frozen platform admission did not pass")
        if "MPC" in gate["matched_references"]:
            if include_mpc:
                route = self.read(MPC_ROUTES)["platforms"][platform]
                mpc = route["matched_mpc_reference"]
                if self.pin(mpc["path"])["sha256"] != mpc["sha256"]:
                    raise ValueError("A100 MPC reference does not match its admitted digest")
                gate = {**gate, "matched_references": {**gate["matched_references"], "MPC": mpc["path"]},
                        "matched_reference_sha256": {**gate["matched_reference_sha256"], "MPC": mpc["sha256"]},
                        "public_reference": {**gate["public_reference"], "mpc64": route["public_reference_mpc64"]},
                        "mpc_admission_route": self.pin(MPC_ROUTES)}
        if not include_mpc:
            keepers = {"DPC"} if only_dpc else {"DPC", "LR"}
            gate = {**gate, "matched_references": {method: path for method, path in gate["matched_references"].items()
                                                 if method in keepers}}
        for method, reference in gate["matched_references"].items():
            reference = self.pin(reference)
            if reference["sha256"] != gate["matched_reference_sha256"][method]:
                raise ValueError(f"Matched {method} reference differs from admission")
        recipe = None
        if architecture != "truth":
            for i in (1, 2):
                path = base / "positive" / architecture / f"recipe{i:02}" / "gate3_verdict.json"
                if path.as_posix() in self.files and self.read(path)["passed"]:
                    recipe = self.pin(path)
                    break
            if recipe is None:
                raise ValueError("No admitted training recipe for this platform and backbone")
        return gate, gate_pin, recipe

    def plant(self, platform, gate):
        from pde_control.e10.platforms import HISTORICAL_INPUTS
        from pde_control.e10.platforms.frozen_inputs import admitted_platform

        admission = self.pin(gate["admission"])
        if admission["sha256"] != gate["admission_sha256"]:
            raise ValueError("Admission input differs from the platform gate")
        values = self.read(admission["path"])
        if platform in HISTORICAL_INPUTS:
            for path in HISTORICAL_INPUTS[platform]:
                self.pin(path)
            # Historical constructors resolve inputs from the active work tree.
            return admitted_platform(platform, values)
        portable = self.read(PORTABLE)["platforms"][platform]
        if portable["admitted_feedback"]["sha256"] != admission["sha256"]:
            raise ValueError("The portable bank belongs to another frozen admission")
        previous = self.pin(portable["first_attempt_feedback"]["path"])
        banks = self.pin(portable["initial_banks"]["path"])
        if any(pin["sha256"] != portable[key]["sha256"] for pin, key in (
                (previous, "first_attempt_feedback"), (banks, "initial_banks"))):
            raise ValueError("Portable starting policy or initial bank differs from its binding")
        return admitted_platform(platform, values, original_admission=self.read(previous["path"]), banks=banks["path"])


class ProductionLedger(_UnitLedger):
    """Per-unit transactional journal bound to a locally verified registration."""

    def __init__(self, path, registration_sha256):
        super().__init__(path, namespace="e10/production", registration_hash=registration_sha256)

    def seed(self, identity, stream):
        return e10_seed(identity, stream)


class Release:
    """Lightweight binding used by the one-dimensional worker."""

    def __init__(self, frozen):
        self.registered_at = LOCAL_EPOCH
        self.receipt = {"sha256": frozen.sha256}
        self.dependencies = frozen.files

    @staticmethod
    def seed(identity, label):
        return e11_seed(identity, label)


class E10Context:
    train_rows = 10_000
    validation_rows = 2_000
    lease_reduced_unet = False

    def __init__(self, frozen, *, smoke=False):
        self.frozen = frozen
        self.rehearsal = smoke
        self.base = Path("runs/e10/drill/m6") if smoke else Path("runs/e10/production")
        self.namespace = "e10/rehearsal" if smoke else "e10/production"
        self.config_path = ANALYSIS_SETTINGS
        self.config = frozen.read(self.config_path)
        self.registered_at = LOCAL_EPOCH
        self.release = "local-smoke" if smoke else frozen.sha256
        self.seed_ledger = None
        if smoke:
            self.train_rows = 1000
            self.validation_rows = 1000

    def scoped_path(self, path):
        path = Path(path)
        if path.is_absolute() or ".." in path.parts or path.resolve() != Path.cwd() / path or not (
                path.is_relative_to(self.base) and path != self.base):
            raise ValueError(f"Path falls outside the active local run: {path}")
        return path

    def ledger(self, directory):
        path = self.scoped_path(directory / "ledger.sqlite3")
        return RehearsalLedger(path) if self.rehearsal else ProductionLedger(path, self.release)

    def attach_ledger(self, directory):
        self.seed_ledger = self.ledger(directory)
        return self.seed_ledger

    def seed(self, identity, stream):
        if self.rehearsal:
            from pde_control.e10.protocol import draft_seed

            return draft_seed("rehearsal", identity, stream)
        if self.seed_ledger is None:
            raise RuntimeError("A unit or dataset must be bound before seed derivation")
        full = identity if identity.startswith(self.namespace + "/") else self.namespace + "/" + identity
        return self.seed_ledger.seed(full, stream)

    def sigma(self, platform, tier):
        return self.frozen.sigma(platform, tier)

    def gate(self, platform, architecture):
        gate, gate_pin, recipe = self.frozen.gate(platform, architecture, include_mpc=not self.rehearsal)
        revision = None if recipe is None else int(Path(recipe["path"]).parent.name[-2:])
        return gate, {"path": gate_pin["path"], "sha256": gate_pin["sha256"]}, revision

    def natural_path(self, platform, tier, index):
        return self.base / "data" / "A" / platform / tier / f"{index:02}" / "bundle.json"

    def plant(self, platform, gate):
        return self.frozen.plant(platform, gate)

    def anchor_route(self, platform):
        return "serial"

    def require_mpc_device(self, device):
        if self.rehearsal:
            return
        import torch

        if device != "cuda" or not torch.cuda.is_available() or "A100-SXM4-80GB" not in torch.cuda.get_device_name():
            raise ValueError("The registered MPC route requires an NVIDIA A100-SXM4-80GB")


class E11Context:
    rehearsal = False
    train_rows = 10_000
    validation_rows = 2_000

    def __init__(self, frozen):
        self.frozen = frozen
        self.authorization = Release(frozen)
        self.release = self.authorization.receipt["sha256"]
        self.config = frozen.read(ANALYSIS_SETTINGS)

    @staticmethod
    def scoped_path(path):
        return confined(path, ROOT / "production")

    def seed(self, assignment, label):
        key = assignment if assignment.startswith("e11/oned/production/") else f"e11/oned/production/{assignment}"
        return self.authorization.seed(key, label)


def historical_platform(platform, **options):
    from pde_control.e10.platforms import make_platform

    return make_platform(platform, root=Path.cwd(), **options)
