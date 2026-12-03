"""Canonical Entity Registry and NetworkX cross-source relationship graph."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import networkx as nx

from src.ingestion.pipeline import IngestionBundle
from src.schemas import EntityEdge, EntityRecord


class EntityResolver:
    """Deterministic + alias-aware + uncertainty-tracked cross-source identity layer."""

    def __init__(self) -> None:
        self.entities: dict[str, EntityRecord] = {}
        self.alias_index: dict[str, str] = {}
        self.edges: list[EntityEdge] = []
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.ip_to_employees: dict[str, list[str]] = {}
        self.record_links: dict[str, list[str]] = {}  # entity_id -> list of citations

    def _register_entity(self, rec: EntityRecord) -> None:
        existing = self.entities.get(rec.entity_id)
        if existing is None:
            self.entities[rec.entity_id] = rec
            self.graph.add_node(rec.entity_id, **rec.model_dump())
        else:
            merged_aliases = sorted(set(existing.aliases) | set(rec.aliases))
            merged_cites = sorted(set(existing.source_citations) | set(rec.source_citations))
            merged_attrs = {**existing.attributes, **rec.attributes}
            updated = existing.model_copy(
                update={
                    "aliases": merged_aliases,
                    "source_citations": merged_cites,
                    "attributes": merged_attrs,
                }
            )
            self.entities[rec.entity_id] = updated
            self.graph.add_node(rec.entity_id, **updated.model_dump())

        for alias in [rec.entity_id, rec.canonical_name, *rec.aliases]:
            if alias:
                self.alias_index[alias.strip().lower()] = rec.entity_id

    def _add_edge(self, edge: EntityEdge) -> None:
        self.edges.append(edge)
        self.graph.add_edge(
            edge.source_id,
            edge.target_id,
            relation=edge.relation,
            match_type=edge.match_type,
            confidence=edge.confidence,
            uncertainty_note=edge.uncertainty_note,
            evidence_citations=edge.evidence_citations,
        )

    def _link_citation(self, entity_id: str, citation: str) -> None:
        lst = self.record_links.setdefault(entity_id, [])
        if citation not in lst:
            lst.append(citation)

    def build_from_ingestion(self, bundle: IngestionBundle, artifacts_dir: Path | None = None) -> None:
        """Construct canonical identity nodes & edges from SQLite, Slack, Emails, Logs, and Documents."""
        # 1. Index SQLite canonical tables first
        sqlite_by_table: dict[str, list[dict[str, Any]]] = {}
        for rec in bundle.sqlite_records:
            tbl = rec.metadata["table"]
            sqlite_by_table.setdefault(tbl, []).append({**rec.raw_payload, "_citation": rec.citation})

        # Employees (canonical person anchor)
        email_to_emp: dict[str, str] = {}
        for row in sqlite_by_table.get("employees", []):
            eid = row["emp_id"]
            em = (row.get("email") or "").lower()
            ip = row.get("workstation_ip")
            aliases = [a for a in (row.get("name"), em, ip) if a]
            self._register_entity(
                EntityRecord(
                    entity_id=eid,
                    entity_type="employee",
                    canonical_name=row["name"],
                    aliases=aliases,
                    attributes={
                        "role": row.get("role"),
                        "department": row.get("department"),
                        "email": em,
                        "manager_id": row.get("manager_id"),
                        "workstation_ip": ip,
                    },
                    source_citations=[row["_citation"]],
                )
            )
            if em:
                email_to_emp[em] = eid
            if ip:
                self.ip_to_employees.setdefault(ip, []).append(eid)
                self._register_entity(
                    EntityRecord(
                        entity_id=ip,
                        entity_type="ip_address",
                        canonical_name=ip,
                        attributes={"kind": "corporate_workstation"},
                        source_citations=[row["_citation"]],
                    )
                )
                self._add_edge(
                    EntityEdge(
                        source_id=eid,
                        target_id=ip,
                        relation="assigned_workstation_ip",
                        match_type="deterministic",
                        confidence=1.0,
                        evidence_citations=[row["_citation"]],
                    )
                )
            if row.get("manager_id"):
                self._add_edge(
                    EntityEdge(
                        source_id=eid,
                        target_id=row["manager_id"],
                        relation="reports_to",
                        match_type="deterministic",
                        confidence=1.0,
                        evidence_citations=[row["_citation"]],
                    )
                )

        # Slack users -> deterministic join to EMP-xxx
        for uid, u in bundle.slack_users.items():
            emp_id = u.get("emp_id")
            em = (u.get("email") or "").lower()
            self._register_entity(
                EntityRecord(
                    entity_id=uid,
                    entity_type="slack_user",
                    canonical_name=u.get("name") or uid,
                    aliases=[x for x in (u.get("display_name"), em) if x],
                    attributes={
                        "emp_id": emp_id,
                        "role": u.get("role"),
                        "department": u.get("department"),
                        "is_admin": u.get("is_admin"),
                    },
                    source_citations=[f"[SQL: employees:{emp_id}]"] if emp_id else [],
                )
            )
            if emp_id and emp_id in self.entities:
                self._register_entity(
                    self.entities[emp_id].model_copy(update={"aliases": [*self.entities[emp_id].aliases, uid, u.get("display_name", "")]})
                )
                self._add_edge(
                    EntityEdge(
                        source_id=uid,
                        target_id=emp_id,
                        relation="slack_identity_of",
                        match_type="deterministic",
                        confidence=1.0,
                    )
                )

        # Agencies
        for row in sqlite_by_table.get("agencies", []):
            ag_id = row["agency_id"]
            self._register_entity(
                EntityRecord(
                    entity_id=ag_id,
                    entity_type="agency",
                    canonical_name=row["name"],
                    aliases=[x for x in (row.get("contact_email"),) if x],
                    attributes={
                        "commission_pct": row.get("commission_pct"),
                        "contact_email": row.get("contact_email"),
                        "created_at": row.get("created_at"),
                    },
                    source_citations=[row["_citation"]],
                )
            )

        # Creators
        for row in sqlite_by_table.get("creators", []):
            cr_id = row["creator_id"]
            self._register_entity(
                EntityRecord(
                    entity_id=cr_id,
                    entity_type="creator",
                    canonical_name=row["handle"],
                    aliases=[row["handle"]],
                    attributes={
                        "tier": row.get("tier"),
                        "watch_hours_q3": row.get("watch_hours_q3"),
                        "kyc_status": row.get("kyc_status"),
                        "agency_id": row.get("agency_id"),
                        "ad_split_pct": row.get("ad_split_pct"),
                    },
                    source_citations=[row["_citation"]],
                )
            )
            if row.get("agency_id"):
                self._add_edge(
                    EntityEdge(
                        source_id=cr_id,
                        target_id=row["agency_id"],
                        relation="represented_by",
                        match_type="deterministic",
                        confidence=1.0,
                        evidence_citations=[row["_citation"]],
                    )
                )

        # Payouts, Incidents, Projects, DMCA Strikes, Fraud Overrides, Transactions
        for row in sqlite_by_table.get("payouts", []):
            pid = row["payout_id"]
            self._register_entity(
                EntityRecord(
                    entity_id=pid,
                    entity_type="payout",
                    canonical_name=pid,
                    attributes=row,
                    source_citations=[row["_citation"]],
                )
            )
            self._add_edge(
                EntityEdge(
                    source_id=pid,
                    target_id=row["creator_id"],
                    relation="payout_for_creator",
                    match_type="deterministic",
                    confidence=1.0,
                    evidence_citations=[row["_citation"]],
                )
            )
            if row.get("approved_by"):
                self._add_edge(
                    EntityEdge(
                        source_id=row["approved_by"],
                        target_id=pid,
                        relation="approved_payout",
                        match_type="deterministic",
                        confidence=1.0,
                        evidence_citations=[row["_citation"]],
                    )
                )

        for row in sqlite_by_table.get("incidents", []):
            iid = row["incident_id"]
            self._register_entity(
                EntityRecord(
                    entity_id=iid,
                    entity_type="incident",
                    canonical_name=row["title"],
                    attributes=row,
                    source_citations=[row["_citation"]],
                )
            )
            if row.get("owner_id"):
                self._add_edge(
                    EntityEdge(
                        source_id=row["owner_id"],
                        target_id=iid,
                        relation="owns_incident",
                        match_type="deterministic",
                        confidence=1.0,
                        evidence_citations=[row["_citation"]],
                    )
                )

        for row in sqlite_by_table.get("projects", []):
            pr_id = row["project_id"]
            self._register_entity(
                EntityRecord(
                    entity_id=pr_id,
                    entity_type="project",
                    canonical_name=row["name"],
                    attributes=row,
                    source_citations=[row["_citation"]],
                )
            )
            if row.get("lead_emp_id"):
                self._add_edge(
                    EntityEdge(
                        source_id=row["lead_emp_id"],
                        target_id=pr_id,
                        relation="leads_project",
                        match_type="deterministic",
                        confidence=1.0,
                        evidence_citations=[row["_citation"]],
                    )
                )

        for row in sqlite_by_table.get("dmca_strikes", []):
            sid = row["strike_id"]
            self._register_entity(
                EntityRecord(
                    entity_id=sid,
                    entity_type="dmca_strike",
                    canonical_name=f"{sid} ({row['claimant']})",
                    attributes=row,
                    source_citations=[row["_citation"]],
                )
            )
            self._add_edge(
                EntityEdge(
                    source_id=sid,
                    target_id=row["creator_id"],
                    relation="strike_against_creator",
                    match_type="deterministic",
                    confidence=1.0,
                    evidence_citations=[row["_citation"]],
                )
            )

        for row in sqlite_by_table.get("fraud_overrides", []):
            oid = row["override_id"]
            self._register_entity(
                EntityRecord(
                    entity_id=oid,
                    entity_type="fraud_override",
                    canonical_name=oid,
                    attributes=row,
                    source_citations=[row["_citation"]],
                )
            )
            self._add_edge(
                EntityEdge(
                    source_id=row["analyst_id"],
                    target_id=oid,
                    relation="issued_override",
                    match_type="deterministic",
                    confidence=1.0,
                    evidence_citations=[row["_citation"]],
                )
            )
            self._add_edge(
                EntityEdge(
                    source_id=oid,
                    target_id=row["creator_id"],
                    relation="override_for_creator",
                    match_type="deterministic",
                    confidence=1.0,
                    evidence_citations=[row["_citation"]],
                )
            )

        # Deterministic TXN <-> PGW mapping from payment_gateway.csv
        pgw_by_txn: dict[str, set[str]] = {}
        for pg_row in bundle.parsed_logs.get("payment_gateway.csv", []):
            tid = pg_row.get("txn_id")
            gref = pg_row.get("gateway_ref")
            if tid and gref:
                pgw_by_txn.setdefault(tid, set()).add(gref)

        for row in sqlite_by_table.get("transactions", []):
            tid = row["txn_id"]
            grefs = sorted(pgw_by_txn.get(tid, set()))
            self._register_entity(
                EntityRecord(
                    entity_id=tid,
                    entity_type="transaction",
                    canonical_name=tid,
                    aliases=grefs,
                    attributes={**row, "gateway_refs": grefs},
                    source_citations=[row["_citation"]],
                )
            )
            for gref in grefs:
                self._register_entity(
                    EntityRecord(
                        entity_id=gref,
                        entity_type="gateway_ref",
                        canonical_name=gref,
                        aliases=[tid],
                        attributes={"txn_id": tid},
                        source_citations=[row["_citation"]],
                    )
                )
                self._add_edge(
                    EntityEdge(
                        source_id=tid,
                        target_id=gref,
                        relation="settled_via_gateway_ref",
                        match_type="deterministic",
                        confidence=1.0,
                    )
                )

        # Link all EvidenceRecords to mentioned canonical entities
        for rec in bundle.all_evidence_records:
            for ent in rec.entities:
                canon = self.alias_index.get(ent.lower(), ent)
                self._link_citation(canon, rec.citation)
                if canon in self.entities:
                    if rec.citation not in self.entities[canon].source_citations and len(self.entities[canon].source_citations) < 100:
                        self.entities[canon].source_citations.append(rec.citation)

        # Correlate notable cloud_acl_audit IPs cautiously (never claiming identity from IP alone)
        for rec in bundle.notable_log_records:
            if rec.source_name == "cloud_acl_audit.json":
                ip = rec.metadata.get("actor_ip")
                explicit_emp = rec.metadata.get("emp_id")
                resource = rec.metadata.get("resource")
                if resource:
                    self._register_entity(
                        EntityRecord(
                            entity_id=resource,
                            entity_type="s3_resource",
                            canonical_name=resource,
                            source_citations=[rec.citation],
                        )
                    )
                if ip and not explicit_emp and ip in self.ip_to_employees:
                    for emp_id in self.ip_to_employees[ip]:
                        self._add_edge(
                            EntityEdge(
                                source_id=ip,
                                target_id=emp_id,
                                relation="possible_workstation_ip_match",
                                match_type="inferred_correlation",
                                confidence=0.65,
                                uncertainty_note=(
                                    f"IP {ip} matches employees.workstation_ip for {emp_id}, "
                                    "but cloud_acl_audit details did not explicitly record actor emp_id; "
                                    "corroborate with auth_access.log before attributing action."
                                ),
                                evidence_citations=[rec.citation, f"[SQL: employees:{emp_id}]"],
                            )
                        )

        if artifacts_dir is not None:
            ent_dir = Path(artifacts_dir) / "entities"
            ent_dir.mkdir(parents=True, exist_ok=True)
            with (ent_dir / "entities.jsonl").open("w", encoding="utf-8") as f:
                for eid in sorted(self.entities):
                    f.write(self.entities[eid].model_dump_json() + "\n")
            with (ent_dir / "edges.jsonl").open("w", encoding="utf-8") as f:
                for edge in self.edges:
                    f.write(edge.model_dump_json() + "\n")

    def lookup(self, identifier_or_alias: str) -> dict[str, Any]:
        """Resolve an ID, name, handle, email, or IP to canonical entity, neighborhood, and citations."""
        key = identifier_or_alias.strip()
        canon_id = self.alias_index.get(key.lower())
        if not canon_id:
            # Substring fallback across aliases/names
            low = key.lower()
            for alias, cid in self.alias_index.items():
                if low in alias:
                    canon_id = cid
                    break

        if not canon_id or canon_id not in self.entities:
            return {"found": False, "query": identifier_or_alias, "entity": None, "neighbors": [], "citations": []}

        ent = self.entities[canon_id]
        neighbors: list[dict[str, Any]] = []
        for _, target, data in self.graph.out_edges(canon_id, data=True):
            neighbors.append({"direction": "outgoing", "entity_id": target, **data})
        for src, _, data in self.graph.in_edges(canon_id, data=True):
            neighbors.append({"direction": "incoming", "entity_id": src, **data})

        citations = list(dict.fromkeys([*ent.source_citations, *self.record_links.get(canon_id, [])]))
        return {
            "found": True,
            "query": identifier_or_alias,
            "entity": ent.model_dump(),
            "neighbors": neighbors[:50],
            "citations": citations[:80],
        }
