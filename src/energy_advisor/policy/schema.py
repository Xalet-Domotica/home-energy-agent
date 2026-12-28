"""Policy models and the strict loader for ``default_policy.yaml``.

The loader fails closed: a file that cannot be read, is empty, repeats or adds a
key, or holds a wrong type or an empty list raises, so it never turns into a
more permissive policy.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from importlib import resources
from importlib.resources.abc import Traversable
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, TypeAdapter, ValidationError

_YAML_KEYS = frozenset({"allowed_actions", "protected_entities"})

# "domain.service"
ActionName = Annotated[str, Field(strict=True, pattern=r"^[a-z0-9_]+\.[a-z0-9_]+$")]
# A glob over entity ids, matched case-sensitively. Entity ids are lowercase, so an
# uppercase pattern would protect nothing and is rejected.
EntityPattern = Annotated[str, Field(strict=True, pattern=r"^[a-z0-9_*?]+\.[a-z0-9_*?]+$")]


class Policy(BaseModel):
    """Which actions are allowed and which entities no action may touch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allow_automation_apply: StrictBool = False
    allowed_actions: tuple[ActionName, ...]
    protected_entities: tuple[EntityPattern, ...]


class PolicyReason(BaseModel):
    """Why a proposal got its outcome. ``subject`` is an action, an entity id or empty."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: Literal[
        "action_not_allowed",
        "entity_protected",
        "automation_apply_disabled",
        "evaluation_failed",
    ]
    subject: str = ""


class PolicyDecision(BaseModel):
    """The authorization result for one proposal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: Literal["read_only", "proposal_only", "approval_required", "blocked"]
    reasons: tuple[PolicyReason, ...] = ()


class _StrictLoader(yaml.SafeLoader):
    """``SafeLoader`` that refuses a repeated key instead of keeping the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        keys = [key.value for key, _ in node.value if isinstance(key, yaml.ScalarNode)]
        if len(keys) != len(set(keys)):
            raise ValueError("policy file repeats a key")
        return super().construct_mapping(node, deep=deep)


def load_default_policy(
    *, allow_automation_apply: bool = False, extra_protected: Sequence[str] = ()
) -> Policy:
    """Load the packaged policy.

    ``allow_automation_apply`` comes from the add-on option only; the YAML may not set it.
    ``extra_protected`` globs are added to the packaged ones and can never remove one.
    An invalid glob raises ``ValueError``.
    """
    source = resources.files("energy_advisor.policy").joinpath("default_policy.yaml")
    policy = _load_policy(source, allow_automation_apply=allow_automation_apply)
    _check_extra_protected(extra_protected)
    unique = tuple(dict.fromkeys((*policy.protected_entities, *extra_protected)))
    return policy.model_copy(update={"protected_entities": unique})


def _check_extra_protected(globs: Sequence[str]) -> None:
    """Reject a bad user glob by its position in the user's own list, in plain words."""
    adapter = TypeAdapter(EntityPattern)
    for position, glob in enumerate(globs, start=1):
        try:
            adapter.validate_python(glob)
        except ValidationError:
            raise ValueError(
                f"protected_entities item {position} ({glob!r}) is not a valid glob: use lowercase "
                "letters, digits, _, * and ?, with exactly one dot, such as switch.*pump*"
            ) from None


def _load_policy(source: Traversable, *, allow_automation_apply: bool) -> Policy:
    raw = yaml.load(source.read_text(encoding="utf-8"), Loader=_StrictLoader)
    if not isinstance(raw, dict) or set(raw) != _YAML_KEYS:
        raise ValueError(f"policy file must be a mapping with exactly {sorted(_YAML_KEYS)}")
    policy = Policy.model_validate({**raw, "allow_automation_apply": allow_automation_apply})
    if not policy.allowed_actions or not policy.protected_entities:
        raise ValueError("policy file lists must not be empty")
    return policy
