"""Immutable, CPU-only ontology evidence contracts.

The contract intentionally does not infer truth from a quote. It checks record
identity, source lineage, exact spans, human review binding, supported schema
fields, and conflicts before an assertion can be retrieved.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
import hashlib
import json
import re
from typing import Any, Literal, Mapping

VERSION = "author_claim.v1"
AUTHOR = "Jason Lemkin"


class ContractError(ValueError):
    pass


class StrEnum(str, Enum):
    pass


class State(StrEnum):
    PENDING = "pending_review"; ELIGIBLE = "eligible"; QUARANTINED = "quarantined"
    REJECTED = "rejected"; DUPLICATE = "duplicate"; CONFLICT = "conflict"


class AdmissionState(StrEnum):
    PENDING = "pending_review"; ADMITTED = "admitted"; QUARANTINED = "quarantined"; REJECTED = "rejected"


class ReviewState(StrEnum):
    PENDING = "pending"; APPROVED = "approved"; REJECTED = "rejected"


class Lifecycle(StrEnum):
    CANDIDATE = "candidate"; REVIEWED = "reviewed"; QUARANTINED = "quarantined"; REJECTED = "rejected"


class Kind(StrEnum):
    PERSON = "person"; ORGANIZATION = "organization"; PRODUCT = "product"; ROLE = "role"; ACTION = "action"; CONCEPT = "concept"


class Predicate(StrEnum):
    METRIC = "has_metric"; ROLE = "has_role"; RECOMMENDS = "recommends"; DISCOURAGES = "discourages"


class Polarity(StrEnum):
    POSITIVE = "positive"; NEGATIVE = "negative"


class Modality(StrEnum):
    ASSERTED = "asserted"; QUALIFIED = "qualified"; POSSIBLE = "possible"


class TimeKind(StrEnum):
    EXPLICIT = "explicit"; UNDATED = "not_stated"; UNKNOWN = "unknown"


class ConditionKind(StrEnum):
    EXPLICIT = "explicit"; NONE = "not_stated"; UNKNOWN = "unknown"


class Comparator(StrEnum):
    EQ = "eq"; LT = "lt"; LE = "le"; GT = "gt"; GE = "ge"


class Reason(StrEnum):
    INVALID_RECORD = "invalid_record"; WRONG_VERSION = "wrong_version"; INVALID_IDENTITY = "invalid_identity"
    EXCLUDED_SOURCE = "excluded_source"; INELIGIBLE_LINEAGE = "ineligible_lineage"; BODY_HASH = "body_hash_mismatch"
    MISSING_ATTRIBUTION = "missing_attribution"; CONFLICTING_AUTHORS = "conflicting_author_signals"
    STALE_REVIEW = "missing_or_stale_review"; PENDING_REVIEW = "human_review_pending"; NOT_ADMITTED = "document_not_admitted"
    INVALID_OFFSETS = "invalid_passage_or_span_offsets"; SPAN_HASH = "unsupported_source_span"; MISSING_ENTITY = "missing_entity"
    AMBIGUOUS_ALIAS = "ambiguous_alias"; MISSING_BINDING = "missing_assertion_binding"; WRONG_SUBJECT = "wrong_company_or_subject_binding"
    WRONG_TIME = "wrong_temporal_scope"; UNSUPPORTED_RELATION = "unsupported_relationship"; UNSUPPORTED_QUANTITY = "unsupported_quantity"
    UNSUPPORTED_BINDING = "unsupported_binding"; UNKNOWN_SCOPE = "uncertain_condition_or_time"; QUARANTINED = "quarantined_claim"
    REJECTED = "rejected_claim"; DUPLICATE = "duplicate_assertion"; CONFLICT = "unresolved_conflicting_assertions"
    INVALID_LEDGER = "invalid_admission_history"


@dataclass(frozen=True)
class Provenance:
    source_file: str; source_line: int; raw_file_sha256: str; cleaned_file_sha256: str
    cleaned_record_sha256: str; dataset_sha256: str; split_sha256: str; gold_sha256: str
    selection_code_sha256: str; row_ids: tuple[int, ...]; group_ids: tuple[str, ...]
    split: str = "train"; selection_eligible: bool = False


@dataclass(frozen=True)
class Document:
    provenance: Provenance; source_url: str; body_sha256: str; publication_date: str | None = None
    author_signals: tuple[str, ...] = (); content_kind: str = "blog"; body_locator: str = "cleaned.content.unmodified"
    @property
    def id(self):
        p = self.provenance
        return identity("document", (p.source_file, p.cleaned_file_sha256, p.source_line, self.body_sha256, self.body_locator))


@dataclass(frozen=True)
class Review:
    subject_sha256: str; status: ReviewState = ReviewState.PENDING; reviewer: str | None = None
    reviewed_at: str | None = None; reference: str | None = None


@dataclass(frozen=True)
class AdmissionDecision:
    document_id: str; document_sha256: str; status: AdmissionState = AdmissionState.PENDING
    author: str | None = None; authorship_proof_sha256: str | None = None; proof_source_url: str | None = None
    review: Review | None = None; reasons: tuple[Reason, ...] = (); previous_decision_id: str | None = None
    @property
    def id(self): return identity("admission", self)


@dataclass(frozen=True)
class Passage:
    document_id: str; start: int; end: int; text_sha256: str
    @property
    def id(self): return identity("passage", self)


@dataclass(frozen=True)
class Span:
    passage_id: str; start: int; end: int; text_sha256: str
    @property
    def id(self): return identity("span", self)


@dataclass(frozen=True)
class Entity:
    kind: Kind; canonical_name: str; aliases: tuple[str, ...] = ()
    @property
    def id(self): return identity("entity", (self.kind, self.canonical_name.casefold()))


@dataclass(frozen=True)
class TimeScope:
    kind: TimeKind = TimeKind.UNDATED; period: str | None = None


@dataclass(frozen=True)
class Condition:
    subject_id: str; attribute: str; comparator: Comparator; value: str; unit: str | None = None


@dataclass(frozen=True)
class Conditions:
    kind: ConditionKind = ConditionKind.NONE; operator: str = "all"; clauses: tuple[Condition, ...] = ()


@dataclass(frozen=True)
class Quantity:
    subject_id: str; metric: str; surface: str; canonical: str; time: TimeScope; basis: str


@dataclass(frozen=True)
class Statement:
    subject_id: str; predicate: Predicate; speaker_id: str; object_id: str | None = None
    organization_id: str | None = None; quantity: Quantity | None = None
    time: TimeScope = TimeScope(); conditions: Conditions = Conditions()
    polarity: Polarity = Polarity.POSITIVE; modality: Modality = Modality.ASSERTED
    scope: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SlotEvidence:
    slot: str; span_id: str


@dataclass(frozen=True)
class SupportBinding:
    statement: Statement; evidence: tuple[SlotEvidence, ...]
    @property
    def id(self): return identity("support", self)


@dataclass(frozen=True)
class Assertion:
    statement: Statement; text: str; support_id: str; lifecycle: Lifecycle = Lifecycle.CANDIDATE; review: Review | None = None
    @property
    def id(self): return identity("assertion", (asdict(self.statement), self.text, self.support_id))


@dataclass(frozen=True)
class Conflict:
    assertion_ids: tuple[str, ...]; reason: str


@dataclass(frozen=True)
class Snapshot:
    documents: tuple[Document, ...] = (); decisions: tuple[AdmissionDecision, ...] = (); passages: tuple[Passage, ...] = ()
    spans: tuple[Span, ...] = (); entities: tuple[Entity, ...] = (); supports: tuple[SupportBinding, ...] = ()
    assertions: tuple[Assertion, ...] = (); conflicts: tuple[Conflict, ...] = (); schema_version: str = VERSION


@dataclass(frozen=True)
class Eligibility:
    record_id: str; state: State; reasons: tuple[Reason, ...] = ()
    @property
    def retrievable(self): return self.state is State.ELIGIBLE


@dataclass(frozen=True)
class Validation:
    documents: tuple[Eligibility, ...]; assertions: tuple[Eligibility, ...]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(value: Any) -> str:
    payload = asdict(value) if is_dataclass(value) else value
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")))


def identity(namespace: str, value: Any) -> str:
    payload = asdict(value) if is_dataclass(value) else value
    return f"{namespace}:" + fingerprint({"schema": VERSION, "value": payload})


def admission_subject(document: Document, decision: AdmissionDecision) -> str:
    payload = asdict(decision); payload.pop("review", None)
    return fingerprint({"document": asdict(document), "decision": payload})


def append_decision(history: tuple[AdmissionDecision, ...], decision: AdmissionDecision) -> tuple[AdmissionDecision, ...]:
    prior = [row for row in history if row.document_id == decision.document_id]
    expected = prior[-1].id if prior else None
    if decision.previous_decision_id != expected or any(row.id == decision.id for row in history):
        raise ContractError(Reason.INVALID_LEDGER.value)
    return history + (decision,)


def _decode(annotation, value, strict=False):
    """Strict-enough JSON decoder for the frozen dataclass contract."""
    from typing import get_args, get_origin, Union
    if value is None: return None
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (tuple,):
        item_type = args[0] if args else Any
        return tuple(_decode(item_type, item, strict) for item in value)
    if origin in (Union, getattr(__import__('types'), 'UnionType')):
        for option in args:
            if option is type(None): continue
            try: return _decode(option, value, strict)
            except (ValueError, TypeError, KeyError): pass
        return value
    if isinstance(annotation, type) and issubclass(annotation, Enum): return annotation(value)
    if isinstance(annotation, type) and is_dataclass(annotation):
        return _from_dict(annotation, value, strict)
    return value


def _from_dict(cls, payload: dict, strict=True):
    if not isinstance(payload, dict): raise ContractError("expected object")
    declared = {f.name: f.type for f in fields(cls)}
    if strict and set(payload) - set(declared): raise ContractError("unknown contract field")
    import typing
    hints = typing.get_type_hints(cls)
    return cls(**{key: _decode(hints[key], item, strict) for key, item in payload.items() if key in declared})


def snapshot_from_dict(payload: dict) -> Snapshot:
    if payload.get("schema_version") != VERSION: raise ContractError(Reason.WRONG_VERSION.value)
    return _from_dict(Snapshot, payload, True)


def _hash(value: str | None) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def quantity_canonical(surface: str, unit: str) -> str | None:
    raw = re.search(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", surface)
    if not raw: return None
    try:
        value = Decimal(raw.group().replace(",", ""))
        with __import__("decimal").localcontext() as ctx:
            ctx.prec = 28
            return str(value.normalize()) + (unit or "")
    except InvalidOperation: return None


def _approved(review: Review | None, subject: str) -> bool:
    if not review or review.status is not ReviewState.APPROVED or review.subject_sha256 != subject: return False
    try:
        at = datetime.fromisoformat(review.reviewed_at or "")
        return bool(review.reviewer and review.reviewer.strip() and review.reference and review.reference.strip() and at.tzinfo)
    except ValueError: return False


def validate_admission(document: Document, decision: AdmissionDecision, body: str,
                       proofs: Mapping[str, str] | None = None) -> Eligibility:
    errors: list[Reason] = []
    if decision.document_id != document.id or decision.document_sha256 != fingerprint(document): errors.append(Reason.INVALID_IDENTITY)
    p = document.provenance
    lineage_hashes = (p.raw_file_sha256, p.cleaned_file_sha256, p.cleaned_record_sha256, p.dataset_sha256,
                      p.split_sha256, p.gold_sha256, p.selection_code_sha256, document.body_sha256)
    if not all(_hash(item) for item in lineage_hashes): errors.append(Reason.INELIGIBLE_LINEAGE)
    if p.split != "train" or not p.selection_eligible or not p.row_ids or not p.group_ids: errors.append(Reason.INELIGIBLE_LINEAGE)
    if sha256(body) != document.body_sha256: errors.append(Reason.BODY_HASH)
    if decision.status is AdmissionState.REJECTED: return Eligibility(document.id, State.REJECTED, (Reason.NOT_ADMITTED,))
    if decision.status is not AdmissionState.ADMITTED: errors.append(Reason.PENDING_REVIEW)
    if not decision.author or decision.author.casefold() != AUTHOR.casefold(): errors.append(Reason.MISSING_ATTRIBUTION)
    if document.author_signals and not any(AUTHOR.casefold() in item.casefold() for item in document.author_signals): errors.append(Reason.CONFLICTING_AUTHORS)
    expected_proof = (proofs or {}).get(decision.authorship_proof_sha256 or "", "")
    subject = admission_subject(document, decision)
    if not _approved(decision.review, subject): errors.append(Reason.STALE_REVIEW)
    if (not _hash(decision.authorship_proof_sha256) or not expected_proof
            or sha256(expected_proof) != decision.authorship_proof_sha256
            or AUTHOR.casefold() not in expected_proof.casefold()
            or decision.proof_source_url != document.source_url):
        errors.append(Reason.MISSING_ATTRIBUTION)
    if errors:
        state = State.PENDING if Reason.PENDING_REVIEW in errors or Reason.STALE_REVIEW in errors else State.QUARANTINED
        return Eligibility(document.id, state, tuple(dict.fromkeys(errors)))
    return Eligibility(document.id, State.ELIGIBLE)


def _indexed(records):
    result = {}
    for row in records:
        if row.id in result: raise ContractError(Reason.INVALID_IDENTITY.value)
        result[row.id] = row
    return result


def _span_text(span: Span, passages: dict, documents: dict, bodies: Mapping[str, str]) -> str:
    passage = passages.get(span.passage_id)
    if passage is None: raise ContractError(Reason.INVALID_OFFSETS.value)
    doc = documents.get(passage.document_id)
    if doc is None or doc.id not in bodies: raise ContractError(Reason.INVALID_OFFSETS.value)
    body = bodies[doc.id]
    if not (0 <= passage.start < passage.end <= len(body) and 0 <= span.start < span.end <= passage.end - passage.start):
        raise ContractError(Reason.INVALID_OFFSETS.value)
    passage_text = body[passage.start:passage.end]
    if sha256(passage_text) != passage.text_sha256: raise ContractError(Reason.SPAN_HASH.value)
    text = passage_text[span.start:span.end]
    if sha256(text) != span.text_sha256: raise ContractError(Reason.SPAN_HASH.value)
    return text


def assertion_subject(assertion: Assertion, snapshot: Snapshot) -> str:
    support_rows = [row for row in snapshot.supports if row.id == assertion.support_id]
    span_ids = {item.span_id for row in support_rows for item in row.evidence}
    span_rows = [row for row in snapshot.spans if row.id in span_ids]
    passage_ids = {row.passage_id for row in span_rows}
    passage_rows = [row for row in snapshot.passages if row.id in passage_ids]
    document_ids = {row.document_id for row in passage_rows}
    documents = [asdict(row) for row in snapshot.documents if row.id in document_ids]
    decisions = {row.document_id: asdict(row) for row in snapshot.decisions if row.document_id in document_ids}
    statements = [assertion.statement, *(row.statement for row in support_rows)]
    entity_ids: set[str | None] = set()
    for statement in statements:
        entity_ids.update((statement.subject_id, statement.speaker_id, statement.object_id, statement.organization_id))
        entity_ids.update(condition.subject_id for condition in statement.conditions.clauses)
    entity_rows = [asdict(row) for row in snapshot.entities if row.id in entity_ids]
    claim = asdict(assertion); claim.pop("review", None)
    registry = {
        "schema": snapshot.schema_version,
        "documents": documents,
        "decisions": [decisions[key] for key in sorted(decisions)],
        "passages": [asdict(row) for row in passage_rows],
        "spans": [asdict(row) for row in span_rows],
        "supports": [asdict(row) for row in support_rows],
        "entities": entity_rows,
    }
    return fingerprint({"schema": VERSION, "claim": claim, "evidence_registry": registry})


def _statement_errors(statement: Statement, entities: dict) -> list[Reason]:
    errors=[]
    if statement.subject_id not in entities or statement.speaker_id not in entities: errors.append(Reason.MISSING_ENTITY)
    if statement.object_id is not None and statement.object_id not in entities: errors.append(Reason.MISSING_ENTITY)
    if statement.predicate not in Predicate: errors.append(Reason.UNSUPPORTED_RELATION)
    if statement.predicate in {Predicate.RECOMMENDS, Predicate.DISCOURAGES} and statement.subject_id != statement.speaker_id:
        errors.append(Reason.WRONG_SUBJECT)
    if statement.time.kind is TimeKind.UNKNOWN or statement.conditions.kind is ConditionKind.UNKNOWN: errors.append(Reason.UNKNOWN_SCOPE)
    if statement.quantity:
        if statement.quantity.subject_id not in entities or not statement.quantity.metric or not statement.quantity.surface:
            errors.append(Reason.UNSUPPORTED_QUANTITY)
        elif not quantity_canonical(statement.quantity.surface, ""):
            errors.append(Reason.UNSUPPORTED_QUANTITY)
    return errors


EligibilityPolicy = Literal["human_reviewed_v1", "automatic_checked_v1"]


def validate_snapshot(snapshot: Snapshot, bodies: Mapping[str, str], proofs: Mapping[str, str] | None = None,
                      *, policy: EligibilityPolicy = "human_reviewed_v1") -> Validation:
    if policy not in {"human_reviewed_v1", "automatic_checked_v1"}:
        raise ContractError("unknown ontology eligibility policy")
    if snapshot.schema_version != VERSION: raise ContractError(Reason.WRONG_VERSION.value)
    documents=_indexed(snapshot.documents); decisions=_indexed(snapshot.decisions); passages=_indexed(snapshot.passages)
    spans=_indexed(snapshot.spans); entities=_indexed(snapshot.entities); supports=_indexed(snapshot.supports); assertions=_indexed(snapshot.assertions)
    doc_results={}
    for doc in snapshot.documents:
        body=bodies.get(doc.id, "")
        history=[d for d in snapshot.decisions if d.document_id == doc.id]
        if not history:
            doc_results[doc.id]=Eligibility(doc.id,State.PENDING,(Reason.PENDING_REVIEW,)); continue
        try:
            for a,b in zip(history,history[1:]):
                if b.previous_decision_id != a.id: raise ContractError(Reason.INVALID_LEDGER.value)
            doc_results[doc.id]=validate_admission(doc,history[-1],body,proofs)
        except ContractError:
            doc_results[doc.id]=Eligibility(doc.id,State.QUARANTINED,(Reason.INVALID_LEDGER,))
    results={}
    semantic={}
    entity_names={key:e.canonical_name for key,e in entities.items()}
    alias_owners={}
    for key,entity in entities.items():
        for name in (entity.canonical_name,*entity.aliases): alias_owners.setdefault(name.casefold(),set()).add(key)
    for assertion in snapshot.assertions:
        reasons=[]; support=supports.get(assertion.support_id)
        if assertion.lifecycle is Lifecycle.REJECTED:
            results[assertion.id]=Eligibility(assertion.id,State.REJECTED,(Reason.REJECTED,)); continue
        if assertion.lifecycle is Lifecycle.QUARANTINED:
            results[assertion.id]=Eligibility(assertion.id,State.QUARANTINED,(Reason.QUARANTINED,)); continue
        if not support: reasons.append(Reason.MISSING_BINDING)
        else:
            reasons.extend(_statement_errors(assertion.statement,entities))
            if support.statement != assertion.statement: reasons.append(Reason.UNSUPPORTED_BINDING)
            evidence_text=[]
            for binding in support.evidence:
                span=spans.get(binding.span_id)
                if span is None: reasons.append(Reason.UNSUPPORTED_BINDING); continue
                try: evidence_text.append(_span_text(span,passages,documents,bodies))
                except ContractError: reasons.append(Reason.SPAN_HASH)
            if not support.evidence: reasons.append(Reason.MISSING_BINDING)
            docids={passages[spans[x.span_id].passage_id].document_id for x in support.evidence
                    if x.span_id in spans and spans[x.span_id].passage_id in passages}
            if len(docids)!=1: reasons.append(Reason.UNSUPPORTED_BINDING)
            elif next(iter(docids)) not in doc_results or not doc_results[next(iter(docids))].retrievable: reasons.append(Reason.NOT_ADMITTED)
            text=" ".join(evidence_text).casefold()
            for entity_id in (assertion.statement.subject_id,assertion.statement.speaker_id,assertion.statement.object_id):
                name=entity_names.get(entity_id or "")
                if name and name.casefold() != AUTHOR.casefold() and name.casefold() not in text:
                    reasons.append(Reason.WRONG_SUBJECT)
            if assertion.statement.time.kind is TimeKind.EXPLICIT and assertion.statement.time.period:
                if assertion.statement.time.period.casefold() not in text: reasons.append(Reason.WRONG_TIME)
            if assertion.statement.conditions.clauses:
                for condition in assertion.statement.conditions.clauses:
                    if condition.value.casefold() not in text: reasons.append(Reason.UNKNOWN_SCOPE); break
            if assertion.statement.quantity:
                q=assertion.statement.quantity
                qtext=" ".join((q.surface,q.canonical,q.metric,q.basis)).casefold()
                if not any(piece.strip() and piece.strip() in text for piece in (q.surface,q.metric,q.basis)):
                    reasons.append(Reason.UNSUPPORTED_QUANTITY)
        if assertion.lifecycle is Lifecycle.CANDIDATE and policy == "human_reviewed_v1":
            reasons.append(Reason.PENDING_REVIEW)
        if assertion.lifecycle is Lifecycle.CANDIDATE and policy == "automatic_checked_v1" and support:
            slots = {binding.slot for binding in support.evidence}
            required = {"speaker", "predicate", "object", "polarity", "modality"}
            if assertion.statement.quantity is not None:
                required.update({"quantity", "time"})
            if assertion.statement.conditions.clauses:
                required.add("conditions")
            if assertion.statement.time.kind is TimeKind.EXPLICIT:
                required.add("time")
            if not required.issubset(slots):
                reasons.append(Reason.MISSING_BINDING)
            if assertion.statement.predicate is Predicate.METRIC and assertion.statement.quantity is None:
                reasons.append(Reason.UNSUPPORTED_QUANTITY)
        if assertion.lifecycle is Lifecycle.REVIEWED and not _approved(assertion.review,assertion_subject(assertion,snapshot)):
            reasons.append(Reason.STALE_REVIEW)
        permitted_lifecycle = assertion.lifecycle is Lifecycle.REVIEWED or (
            policy == "automatic_checked_v1" and assertion.lifecycle is Lifecycle.CANDIDATE)
        state=State.ELIGIBLE if not reasons and permitted_lifecycle else State.PENDING if Reason.PENDING_REVIEW in reasons else State.QUARANTINED
        results[assertion.id]=Eligibility(assertion.id,state,tuple(dict.fromkeys(reasons)))
    # Identical statements are deduplicated deterministically; explicit conflict
    # groups quarantine all members, so no side of a contradiction is served.
    groups={}
    for i,assertion in enumerate(snapshot.assertions):
        groups.setdefault(fingerprint(assertion.statement),[]).append(i)
    for indexes in groups.values():
        for i in sorted(indexes,key=lambda i:snapshot.assertions[i].id)[1:]:
            a=snapshot.assertions[i]; results[a.id]=Eligibility(a.id,State.DUPLICATE,(Reason.DUPLICATE,))
    by_id={a.id:a for a in snapshot.assertions}
    for conflict in snapshot.conflicts:
        if len(set(conflict.assertion_ids))<2 or not conflict.reason.strip() or any(x not in by_id for x in conflict.assertion_ids):
            raise ContractError(Reason.CONFLICT.value)
        for key in conflict.assertion_ids:
            if results[key].retrievable: results[key]=Eligibility(key,State.CONFLICT,(Reason.CONFLICT,))
    return Validation(tuple(doc_results.values()),tuple(results[a.id] for a in snapshot.assertions))


def retrievable_assertions(snapshot: Snapshot, bodies: Mapping[str, str], proofs: Mapping[str, str] | None = None,
                           *, policy: EligibilityPolicy = "human_reviewed_v1") -> tuple[Assertion, ...]:
    validation=validate_snapshot(snapshot,bodies,proofs,policy=policy)
    eligible={item.record_id for item in validation.assertions if item.retrievable}
    return tuple(item for item in snapshot.assertions if item.id in eligible)
