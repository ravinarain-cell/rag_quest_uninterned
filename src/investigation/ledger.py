"""Structured Investigation Ledger separating confirmed facts, inferred links, and contradictions."""

from __future__ import annotations

from typing import Any

from src.schemas import InvestigationLedgerEntry


def build_investigation_ledger(
    tool_outputs: dict[str, dict[str, Any]],
    discovered_entities: list[str],
) -> list[InvestigationLedgerEntry]:
    """Construct structured ledger entries from deterministic SQL, policy checks, entity edges, and semantic hits."""
    entries: list[InvestigationLedgerEntry] = []
    idx = 1

    def _next_id() -> str:
        nonlocal idx
        val = f"LED-{idx:03d}"
        idx += 1
        return val

    for out in tool_outputs.values():
        # 1. Policy comparison deterministic findings -> CONFIRMED or CONTRADICTED
        det = out.get("deterministic_checks")
        if isinstance(det, dict):
            kyc_bad = det.get("kyc_unverified_paid_payouts", {}).get("rows") or []
            for r in kyc_bad:
                entries.append(
                    InvestigationLedgerEntry(
                        entry_id=_next_id(),
                        claim=(
                            f"Payout {r['payout_id']} (INR {r['net_inr']:,.2f} net / INR {r['gross_inr']:,.2f} gross) "
                            f"for creator {r['creator_id']} ({r['handle']}) was PAID despite kyc_status='{r['kyc_status']}'."
                        ),
                        supporting_evidence=[f"[SQL: payouts:{r['payout_id']}]", f"[SQL: creators:{r['creator_id']}]"],
                        contradictory_evidence=["Violates POL-MON-004 mandatory VERIFIED KYC pre-disbursement gate."],
                        relevant_entities=[r["payout_id"], r["creator_id"], str(r.get("approved_by") or "")],
                        timestamp_utc=r.get("paid_at"),
                        source_identifiers=[f"[SQL: payouts:{r['payout_id']}]", f"[SQL: creators:{r['creator_id']}]"],
                        verification_status="CONTRADICTED",
                        uncertainty="Confirmed database mismatch against monetization policy; intent/cause requires email/Slack corroboration.",
                    )
                )

            split_bad = det.get("payout_split_discrepancies", {}).get("rows") or []
            for r in split_bad[:10]:
                entries.append(
                    InvestigationLedgerEntry(
                        entry_id=_next_id(),
                        claim=(
                            f"Payout {r['payout_id']} ({r['creator_id']}, {r['handle']}) applied {r['actual_creator_pct']}% creator split "
                            f"vs contracted ad_split_pct={r['ad_split_pct']}% (status={r['status']})."
                        ),
                        supporting_evidence=[f"[SQL: payouts:{r['payout_id']}]", f"[SQL: creators:{r['creator_id']}]"],
                        contradictory_evidence=[f"Expected {r['ad_split_pct']}% split per creators table; observed {r['actual_creator_pct']}%."],
                        relevant_entities=[r["payout_id"], r["creator_id"], str(r.get("agency_id") or "")],
                        timestamp_utc=r.get("paid_at"),
                        source_identifiers=[f"[SQL: payouts:{r['payout_id']}]", f"[SQL: creators:{r['creator_id']}]"],
                        verification_status="CONTRADICTED",
                        uncertainty="Arithmetic discrepancy deterministically verified in SQL; root cause must be checked in emails/Slack.",
                    )
                )

            acl_changes = det.get("public_bucket_acl_changes", {}).get("rows") or []
            for r in acl_changes:
                entries.append(
                    InvestigationLedgerEntry(
                        entry_id=_next_id(),
                        claim=f"Cloud ACL change on {r['resource']}: {r['details']} (actor_ip={r['actor_ip']}).",
                        supporting_evidence=[r["citation"]],
                        relevant_entities=[r["resource"], r["actor_ip"]],
                        timestamp_utc=r.get("timestamp_utc"),
                        source_identifiers=[r["citation"]],
                        verification_status="CONFIRMED",
                        uncertainty="Event confirmed in cloud_acl_audit.json; actor identity from IP alone is circumstantial unless corroborated by auth logs.",
                    )
                )

        # 2. Entity lookup inferred edges -> INFERRED with explicit uncertainty
        if out.get("found") and isinstance(out.get("neighbors"), list):
            ent_id = (out.get("entity") or {}).get("entity_id", "")
            for nb in out["neighbors"]:
                if nb.get("match_type") == "inferred_correlation":
                    entries.append(
                        InvestigationLedgerEntry(
                            entry_id=_next_id(),
                            claim=f"Inferred link ({nb['relation']}): {ent_id} <-> {nb['entity_id']}.",
                            supporting_evidence=nb.get("evidence_citations") or [],
                            relevant_entities=[ent_id, nb["entity_id"]],
                            source_identifiers=nb.get("evidence_citations") or [],
                            verification_status="INFERRED",
                            uncertainty=nb.get("uncertainty_note") or "IP/timestamp correlation alone does not prove identity or causation.",
                        )
                    )

        # 3. Direct SQL query rows -> CONFIRMED deterministic facts
        if out.get("ok") and isinstance(out.get("rows"), list) and out["rows"]:
            cites = out.get("citations") or []
            entries.append(
                InvestigationLedgerEntry(
                    entry_id=_next_id(),
                    claim=out.get("explanation") or f"Deterministic SQL query returned {len(out['rows'])} record(s).",
                    supporting_evidence=cites[:12],
                    relevant_entities=discovered_entities[:8],
                    source_identifiers=cites[:12],
                    verification_status="CONFIRMED",
                    uncertainty="Computed deterministically via read-only SQL execution.",
                )
            )

        # 4. Semantic / Email / Slack / Log evidence -> CONFIRMED primary items
        for it in (out.get("items") or [])[:6]:
            cit = it.get("citation")
            if not cit:
                continue
            entries.append(
                InvestigationLedgerEntry(
                    entry_id=_next_id(),
                    claim=str(it.get("text") or "").replace("\n", " ")[:220],
                    supporting_evidence=[cit],
                    relevant_entities=it.get("entities") or [],
                    timestamp_utc=it.get("timestamp_utc"),
                    source_identifiers=[cit],
                    verification_status="CONFIRMED",
                    uncertainty="Primary retrieved record; cross-source causation still requires corroboration.",
                )
            )

    # Deduplicate by (verification_status, claim[:80])
    deduped: list[InvestigationLedgerEntry] = []
    seen: set[tuple[str, str]] = set()
    for e in entries:
        key = (e.verification_status, e.claim[:80])
        if key not in seen:
            seen.add(key)
            deduped.append(e)
    return deduped[:25]
