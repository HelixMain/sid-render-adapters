"""Provider selection through a registry document (§8).

Today's dispatch picks an adapter directly. This module makes the choice come
from a **registry document**: one small JSON file per company/project that names
adapters, enables or disables them, and maps roles to adapters. The file is
re-read at job time, so swapping a provider is a config edit, not a redeploy.

Document shape (``sid-render/provider-registry/1``)::

    {
      "schema": "sid-render/provider-registry/1",
      "company": "acme",
      "project": "launch",
      "adapters": {
        "flux":   {"enabled": true, "credential_ref": "vault:acme/flux"},
        "zimage": {"enabled": true}
      },
      "roles": {
        "final": {"adapter": "flux", "required_traits": ["camera_angles"]},
        "draft": {"adapter": "zimage"}
      }
    }

Rules this module enforces:

- **Credential references only.** A credential field must be a reference with an
  allowed scheme (``vault:``, ``env:``, ``kms:``, ``file:``). A value is never
  stored here, and keys that imply a value (``token``, ``api_key``, ``secret``,
  ...) are rejected outright. Nothing in this module resolves or reads one.
- **Named refusal, never a silent fallback.** If the configured adapter is not
  installed, is disabled, or lacks a capability the role requires, dispatch
  raises and names the role, the adapter, and what is missing. It never picks a
  different adapter.
- **A declared trait nobody can honour is refused.** The selected adapter's own
  unsupported-trait report is checked; if the genome carries a trait it cannot
  honour, dispatch refuses unless the role explicitly sets ``allow_partial:
  true`` (in which case the caller receives the input *and* the report).
- **Tenancy.** A document belongs to one company; dispatch refuses a company
  that does not match.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .adapters import ADAPTERS
from .contract import AdapterError, ModelInput, RenderAdapter, RenderRequest
from .genome import CanonicalGenome, load_genome
from .parameters import CANONICAL_PARAMETER_IDS

PROVIDER_REGISTRY_SCHEMA = "sid-render/provider-registry/1"
CREDENTIAL_SCHEMES = ("vault:", "env:", "kms:", "file:")

# Keys that would carry a value, not a reference. Refused by name.
SECRET_KEYS = frozenset(
    {
        "token",
        "api_key",
        "apikey",
        "secret",
        "password",
        "credential",
        "credentials",
        "bearer",
        "private_key",
    }
)

_ADAPTER_KEYS = frozenset({"enabled", "credential_ref"})
_ROLE_KEYS = frozenset(
    {"adapter", "required_traits", "required_parameters", "credential_ref", "allow_partial"}
)
_DOCUMENT_KEYS = frozenset({"schema", "company", "project", "adapters", "roles"})


class ProviderError(ValueError):
    """Base class for provider-registry refusals."""


class RegistryDocumentError(ProviderError):
    """The registry document is malformed or unsafe."""


class TenancyError(ProviderError):
    """The document belongs to another company."""


class AdapterUnavailable(ProviderError):
    """The role names an adapter that is not installed."""

    def __init__(self, role: str, adapter_id: str, installed: Iterable[str]):
        super().__init__(
            f"role {role!r} names adapter {adapter_id!r}, which is not installed "
            f"(installed: {', '.join(sorted(installed)) or 'none'}). "
            "Dispatch refuses; it does not fall back to another adapter."
        )
        self.role = role
        self.adapter_id = adapter_id


class AdapterDisabled(ProviderError):
    """The role names an adapter the document disables."""

    def __init__(self, role: str, adapter_id: str):
        super().__init__(
            f"role {role!r} names adapter {adapter_id!r}, which is disabled in the "
            "registry document. Dispatch refuses; it does not fall back."
        )
        self.role = role
        self.adapter_id = adapter_id


class CapabilityRefusal(ProviderError):
    """The configured adapter cannot honour what the role/genome requires."""

    def __init__(
        self,
        role: str,
        adapter_id: str,
        missing_traits: Iterable[str] = (),
        missing_parameters: Iterable[str] = (),
        genome_traits: Iterable[str] = (),
    ):
        parts: list[str] = []
        traits = sorted(missing_traits)
        parameters = sorted(missing_parameters)
        genome = sorted(genome_traits)
        if traits:
            parts.append(f"required traits it does not support: {', '.join(traits)}")
        if parameters:
            parts.append(f"required parameters it does not map: {', '.join(parameters)}")
        if genome:
            parts.append(
                "genome traits it cannot honour: "
                + ", ".join(genome)
                + " (set 'allow_partial': true on the role to accept a partial "
                "render; the unsupported report is still returned)"
            )
        detail = "; ".join(parts) or "no capability detail"
        super().__init__(
            f"role {role!r} selects adapter {adapter_id!r}, which cannot honour the "
            f"request: {detail}. Dispatch refuses; no other adapter is tried."
        )
        self.role = role
        self.adapter_id = adapter_id
        self.missing_traits = tuple(traits)
        self.missing_parameters = tuple(parameters)
        self.genome_traits = tuple(genome)


def _check_credential_ref(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RegistryDocumentError(f"{where}: credential_ref must be a non-empty string")
    if any(ch.isspace() for ch in value):
        raise RegistryDocumentError(
            f"{where}: credential_ref must be a single reference token, not a value"
        )
    if not value.startswith(CREDENTIAL_SCHEMES):
        # Never echo the value: a mis-pasted key must not be copied into an
        # error, a log line or a job record by this refusal.
        raise RegistryDocumentError(
            f"{where}: credential_ref must start with one of "
            f"{list(CREDENTIAL_SCHEMES)}; store a reference, never a value."
        )
    if len(value) > 200:
        raise RegistryDocumentError(f"{where}: credential_ref is too long to be a reference")
    return value


def _check_tenant_scope(reference: str | None, company: str, where: str) -> None:
    """A reference that declares a namespace must declare *this* company's.

    Without this, a registry document for one tenant can name another tenant's
    credential (`vault:globex/flux`) and dispatch it as its own. The rule is
    deliberately modest: a reference with no declared namespace segment stays
    legal, so existing host paths and bare names keep working, but a declared
    segment must match the document's `company`.
    """
    if reference is None:
        return
    rest = reference.split(":", 1)[1]
    if "/" in rest:
        declared, expected = rest.split("/", 1)[0], company
    elif "_" in rest:
        declared, expected = rest.split("_", 1)[0].upper(), company.upper()
    else:
        return
    if declared == "":  # an absolute path (file:/etc/...), no tenant segment
        return
    if declared != expected:
        raise TenancyError(
            f"{where}: credential_ref names namespace {declared!r}, not the "
            f"declaring company {company!r}; refusing a cross-tenant credential reference"
        )


def _reject_secret_keys(entry: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    for key in entry:
        if key in SECRET_KEYS:
            raise RegistryDocumentError(
                f"{where}: key {key!r} would store a credential value; "
                "use credential_ref with a scheme such as 'vault:…'"
            )
        if key not in allowed:
            raise RegistryDocumentError(
                f"{where}: unknown key {key!r} (allowed: {', '.join(sorted(allowed))})"
            )


@dataclass(frozen=True)
class AdapterEntry:
    """One adapter entry in the document: on/off, plus an optional credential."""

    adapter_id: str
    enabled: bool = True
    credential_ref: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"enabled": self.enabled}
        if self.credential_ref is not None:
            out["credential_ref"] = self.credential_ref
        return out


@dataclass(frozen=True)
class RoleBinding:
    """What one role (``final``, ``draft``, ``talking``, ...) selects."""

    role: str
    adapter_id: str
    required_traits: tuple[str, ...] = ()
    required_parameters: tuple[str, ...] = ()
    credential_ref: str | None = None
    allow_partial: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"adapter": self.adapter_id}
        if self.required_traits:
            out["required_traits"] = list(self.required_traits)
        if self.required_parameters:
            out["required_parameters"] = list(self.required_parameters)
        if self.credential_ref is not None:
            out["credential_ref"] = self.credential_ref
        if self.allow_partial:
            out["allow_partial"] = True
        return out


@dataclass(frozen=True)
class ProviderDocument:
    """A validated registry document."""

    company: str
    project: str
    adapters: Mapping[str, AdapterEntry]
    roles: Mapping[str, RoleBinding]
    schema: str = PROVIDER_REGISTRY_SCHEMA

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ProviderDocument":
        if not isinstance(data, Mapping):
            raise RegistryDocumentError("provider registry must be a JSON object")
        _reject_secret_keys(data, _DOCUMENT_KEYS, "document")
        if data.get("schema") != PROVIDER_REGISTRY_SCHEMA:
            raise RegistryDocumentError(
                f"provider registry schema must be {PROVIDER_REGISTRY_SCHEMA!r}; "
                f"got {data.get('schema')!r}"
            )
        company = data.get("company")
        project = data.get("project")
        for label, value in (("company", company), ("project", project)):
            if not isinstance(value, str) or not value.strip():
                raise RegistryDocumentError(f"provider registry requires a non-empty {label!r}")

        adapters_raw = data.get("adapters", {})
        if not isinstance(adapters_raw, Mapping) or not adapters_raw:
            raise RegistryDocumentError("provider registry requires at least one adapter entry")
        adapters: dict[str, AdapterEntry] = {}
        for adapter_id, entry in adapters_raw.items():
            where = f"adapters.{adapter_id}"
            if not isinstance(entry, Mapping):
                raise RegistryDocumentError(f"{where}: must be an object")
            _reject_secret_keys(entry, _ADAPTER_KEYS, where)
            enabled = entry.get("enabled", True)
            if not isinstance(enabled, bool):
                raise RegistryDocumentError(f"{where}: 'enabled' must be true or false")
            credential_ref = _check_credential_ref(entry.get("credential_ref"), where)
            _check_tenant_scope(credential_ref, company, where)
            adapters[str(adapter_id)] = AdapterEntry(
                adapter_id=str(adapter_id),
                enabled=enabled,
                credential_ref=credential_ref,
            )

        roles_raw = data.get("roles")
        if not isinstance(roles_raw, Mapping) or not roles_raw:
            raise RegistryDocumentError("provider registry requires at least one role")
        roles: dict[str, RoleBinding] = {}
        for role, entry in roles_raw.items():
            where = f"roles.{role}"
            if not isinstance(entry, Mapping):
                raise RegistryDocumentError(f"{where}: must be an object")
            _reject_secret_keys(entry, _ROLE_KEYS, where)
            adapter_id = entry.get("adapter")
            if not isinstance(adapter_id, str) or not adapter_id.strip():
                raise RegistryDocumentError(f"{where}: 'adapter' must be a non-empty id")
            required_traits = entry.get("required_traits", ())
            required_parameters = entry.get("required_parameters", ())
            for label, value in (
                ("required_traits", required_traits),
                ("required_parameters", required_parameters),
            ):
                if not isinstance(value, (list, tuple)) or not all(
                    isinstance(item, str) and item.strip() for item in value
                ):
                    raise RegistryDocumentError(
                        f"{where}: {label} must be a list of non-empty strings"
                    )
            unknown = sorted(set(required_parameters) - set(CANONICAL_PARAMETER_IDS))
            if unknown:
                raise RegistryDocumentError(
                    f"{where}: required_parameters names parameters outside the "
                    f"canonical set: {unknown}"
                )
            allow_partial = entry.get("allow_partial", False)
            if not isinstance(allow_partial, bool):
                raise RegistryDocumentError(f"{where}: 'allow_partial' must be true or false")
            role_credential = _check_credential_ref(entry.get("credential_ref"), where)
            _check_tenant_scope(role_credential, company, where)
            roles[str(role)] = RoleBinding(
                role=str(role),
                adapter_id=adapter_id,
                required_traits=tuple(required_traits),
                required_parameters=tuple(required_parameters),
                credential_ref=role_credential,
                allow_partial=allow_partial,
            )

        return cls(
            company=company,
            project=project,
            adapters=adapters,
            roles=roles,
        )

    @property
    def digest(self) -> str:
        """Stable fingerprint of the document (what config was in force)."""
        body = {
            "schema": self.schema,
            "company": self.company,
            "project": self.project,
            "adapters": {
                key: self.adapters[key].to_dict() for key in sorted(self.adapters)
            },
            "roles": {key: self.roles[key].to_dict() for key in sorted(self.roles)},
        }
        encoded = json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "company": self.company,
            "project": self.project,
            "adapters": {
                key: self.adapters[key].to_dict() for key in sorted(self.adapters)
            },
            "roles": {key: self.roles[key].to_dict() for key in sorted(self.roles)},
        }


@dataclass(frozen=True)
class DispatchResult:
    """What a provider-selected render resolved to."""

    role: str
    adapter_id: str
    adapter_version: str
    credential_ref: str | None
    registry_digest: str
    model_input: ModelInput
    allow_partial: bool = False

    @property
    def unsupported(self) -> tuple[str, ...]:
        return tuple(trait.name for trait in self.model_input.unsupported)

    def summary_line(self) -> str:
        """One line naming the config, the adapter and any refused trait."""
        head = (
            f"role {self.role} -> {self.adapter_id} {self.adapter_version} "
            f"(registry {self.registry_digest[:12]}"
            f"{', partial' if self.allow_partial else ''})"
        )
        if not self.unsupported:
            return f"{head}: nothing refused"
        return f"{head}: refused {len(self.unsupported)}: {', '.join(self.unsupported)}"


class ProviderRegistry:
    """A registry document read from disk *at job time*.

    ``document()`` stats the file and re-reads it when it changed, so editing the
    file is enough to swap a provider — no restart, no new object.
    """

    def __init__(
        self,
        path: str | pathlib.Path,
        adapters: Mapping[str, RenderAdapter] | None = None,
        audit: object | None = None,
    ) -> None:
        self.path = pathlib.Path(path)
        # Optional append-only decision log (§13): with one present every
        # dispatch records allow or refuse before planning, and a log that
        # cannot be written refuses the dispatch instead of running unlogged.
        self._audit = audit
        self._adapters = dict(ADAPTERS if adapters is None else adapters)
        self._cached: ProviderDocument | None = None
        self._stamp: tuple[int, int] | None = None

    # -- document ------------------------------------------------------

    def _stamp_of(self) -> tuple[int, int]:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            raise RegistryDocumentError(
                f"provider registry not found: {self.path}"
            ) from None
        return (stat.st_mtime_ns, stat.st_size)

    def document(self) -> ProviderDocument:
        stamp = self._stamp_of()
        if self._cached is None or stamp != self._stamp:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                raise RegistryDocumentError(
                    f"provider registry not found: {self.path}"
                ) from None
            except json.JSONDecodeError as exc:
                raise RegistryDocumentError(
                    f"provider registry is not valid JSON ({self.path}): {exc}"
                ) from None
            self._cached = ProviderDocument.from_mapping(data)
            self._stamp = stamp
        return self._cached

    def reload(self) -> ProviderDocument:
        """Force a re-read on the next :meth:`document` call."""
        self._cached = None
        self._stamp = None
        return self.document()

    # -- resolution ----------------------------------------------------

    def resolve(
        self, role: str, *, company: str | None = None
    ) -> tuple[RoleBinding, RenderAdapter]:
        document = self.document()
        if company is not None and company != document.company:
            raise TenancyError(
                f"registry document belongs to company {document.company!r}, "
                f"not {company!r}; refusing to dispatch across tenants"
            )
        if role not in document.roles:
            raise ProviderError(
                f"role {role!r} is not defined in the registry document "
                f"({self.path}); roles: {', '.join(sorted(document.roles))}"
            )
        binding = document.roles[role]
        adapter = self._adapters.get(binding.adapter_id)
        if adapter is None:
            raise AdapterUnavailable(role, binding.adapter_id, self._adapters)
        entry = document.adapters.get(binding.adapter_id)
        if entry is not None and not entry.enabled:
            raise AdapterDisabled(role, binding.adapter_id)
        return binding, adapter

    # -- dispatch ------------------------------------------------------

    def _record(self, entry: dict[str, Any]) -> None:
        if self._audit is not None:
            self._audit.append(entry)

    def dispatch(
        self,
        genome: CanonicalGenome | Mapping[str, Any],
        role: str,
        *,
        request: RenderRequest | None = None,
        company: str | None = None,
    ) -> DispatchResult:
        """Build the model input through the adapter the document selects."""
        try:
            document = self.document()
            binding, adapter = self.resolve(role, company=company)
        except (TenancyError, RegistryDocumentError) as exc:
            self._record(
                {
                    "decision": "refuse",
                    "code": "tenancy.refused" if isinstance(exc, TenancyError) else "registry.refused",
                    "surface": "ProviderRegistry.dispatch",
                    "actor": role,
                    "sid": None,
                    "tenant": company,
                    "note": str(exc),
                }
            )
            raise
        self._record(
            {
                "decision": "allow",
                "code": "dispatch.allowed",
                "surface": "ProviderRegistry.dispatch",
                "actor": role,
                "sid": None,
                "tenant": document.company,
                "note": f"{role} -> {adapter.name}",
            }
        )
        document = self.document()
        request = request or RenderRequest()

        # Role-level capability requirements, checked before anything renders.
        missing_traits = sorted(set(binding.required_traits) - set(adapter.supported_traits))
        missing_parameters = sorted(
            set(binding.required_parameters) - set(adapter.supported_parameters)
        )
        if missing_traits or missing_parameters:
            raise CapabilityRefusal(
                role, adapter.name, missing_traits, missing_parameters
            )

        view = genome if isinstance(genome, CanonicalGenome) else load_genome(genome)

        # Genome-level traits: refuse rather than hand back a partial render.
        present = adapter.present_traits(view, request)
        if present and not binding.allow_partial:
            raise CapabilityRefusal(
                role, adapter.name, genome_traits=[trait.name for trait in present]
            )

        try:
            model_input = adapter.build_input(view, request)
        except AdapterError as exc:
            raise CapabilityRefusal(role, adapter.name) from exc

        entry = document.adapters.get(adapter.name)
        credential_ref = binding.credential_ref or (
            entry.credential_ref if entry is not None else None
        )
        return DispatchResult(
            role=role,
            adapter_id=adapter.name,
            adapter_version=adapter.version,
            credential_ref=credential_ref,
            registry_digest=document.digest,
            model_input=model_input,
            allow_partial=binding.allow_partial,
        )


def load_registry(
    path: str | pathlib.Path,
    adapters: Mapping[str, RenderAdapter] | None = None,
) -> ProviderRegistry:
    """Convenience constructor (the document itself is still read lazily)."""
    return ProviderRegistry(path, adapters=adapters)
