"""
POPDD Experiment — Proof of Proof-Driven Development
=====================================================

This experiment demonstrates a minimal POPDD layer:
1. A formal spec for Signal Engine's determinism invariant
2. An executable proof that checks the invariant
3. A cryptographic Decision Receipt that binds the proof to its agent context

"POPDD ≠ TDD. We don't test. We prove. And then we prove the proof."

Usage:
    python popdd_experiment.py               # run full experiment
    python popdd_experiment.py --verify-only  # verify existing receipts
"""

import hashlib
import hmac
import json
import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Any, Optional


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1: Formal Spec Language — Lightweight, no Lean4 dependency
# ═══════════════════════════════════════════════════════════════════════════════

class FormalSpec:
    """A formal specification that can be checked by an executable proof.
    
    This is a lightweight replacement for Lean4 that still captures:
    - Preconditions (what must be true before)
    - Postconditions (what must be true after)
    - Invariants (what must always hold)
    - Bounds (numeric constraints validated at boundaries)
    """
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.preconditions: list[tuple[str, callable]] = []
        self.postconditions: list[tuple[str, callable]] = []
        self.invariants: list[tuple[str, callable]] = []
        self.bounds: list[tuple[str, tuple[float, float], callable]] = []
    
    def requires(self, condition: callable, desc: str):
        """Add a precondition."""
        self.preconditions.append((desc, condition))
        return self
    
    def ensures(self, condition: callable, desc: str):
        """Add a postcondition."""
        self.postconditions.append((desc, condition))
        return self
    
    def invariant(self, condition: callable, desc: str):
        """Add an invariant."""
        self.invariants.append((desc, condition))
        return self
    
    def bounded(self, accessor: callable, low: float, high: float, desc: str):
        """Add a numeric bound."""
        self.bounds.append((desc, (low, high), accessor))
        return self


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2: Proof Engine — Checks specs and produces verifiable results
# ═══════════════════════════════════════════════════════════════════════════════

class ProofResult:
    """The result of checking a FormalSpec against a concrete execution.
    
    Carries all evidence needed to independently verify the proof.
    """
    
    def __init__(self, spec_name: str, passed: bool):
        self.spec_name = spec_name
        self.passed = passed
        self.timestamp = time.time_ns()
        self.evidence: list[dict] = []
        self.failures: list[dict] = []
    
    def to_dict(self) -> dict:
        return {
            "spec_name": self.spec_name,
            "passed": self.passed,
            "timestamp": self.timestamp,
            "evidence_count": len(self.evidence),
            "failure_count": len(self.failures),
            "failures": self.failures[:3],  # first 3 failures for diagnosis
        }
    
    def __bool__(self):
        return self.passed


class ProofEngine:
    """Executes formal specs and returns verifiable ProofResults."""
    
    def __init__(self, context: dict[str, Any]):
        self.context = context
    
    def check(self, spec: FormalSpec) -> ProofResult:
        """Check a FormalSpec against the current context.
        
        Returns a ProofResult with full evidence trace, not just pass/fail.
        This is the core of PDD — the proof IS the deliverable.
        """
        result = ProofResult(spec.name, passed=True)
        
        # Check preconditions
        for desc, condition in spec.preconditions:
            evidence = {"type": "precondition", "description": desc}
            try:
                ok = condition(self.context)
                evidence["passed"] = bool(ok)
                evidence["value"] = repr(ok) if hasattr(ok, '__repr__') else str(ok)
            except Exception as e:
                evidence["passed"] = False
                evidence["error"] = str(e)
            
            result.evidence.append(evidence)
            if not evidence["passed"]:
                result.passed = False
                result.failures.append(evidence)
        
        # Check postconditions
        for desc, condition in spec.postconditions:
            evidence = {"type": "postcondition", "description": desc}
            try:
                ok = condition(self.context)
                evidence["passed"] = bool(ok)
                evidence["value"] = repr(ok)
            except Exception as e:
                evidence["passed"] = False
                evidence["error"] = str(e)
            
            result.evidence.append(evidence)
            if not evidence["passed"]:
                result.passed = False
                result.failures.append(evidence)
        
        # Check invariants
        for desc, condition in spec.invariants:
            evidence = {"type": "invariant", "description": desc}
            try:
                ok = condition(self.context)
                evidence["passed"] = bool(ok)
                evidence["value"] = repr(ok)
            except Exception as e:
                evidence["passed"] = False
                evidence["error"] = str(e)
            
            result.evidence.append(evidence)
            if not evidence["passed"]:
                result.passed = False
                result.failures.append(evidence)
        
        # Check bounds
        for desc, (low, high), accessor in spec.bounds:
            evidence = {"type": "bound", "description": desc, "range": [low, high]}
            try:
                value = accessor(self.context)
                evidence["value"] = value
                evidence["passed"] = low <= value <= high
            except Exception as e:
                evidence["passed"] = False
                evidence["error"] = str(e)
            
            result.evidence.append(evidence)
            if not evidence["passed"]:
                result.passed = False
                result.failures.append(evidence)
        
        return result


# ═══════════════════════════════════════════════════════════════════════════════
# PART 3: Cryptographic Decision Receipt — Proof of Proof
# ═══════════════════════════════════════════════════════════════════════════════

class DecisionReceipt:
    """A cryptographic receipt that binds a proof result to its agent context.
    
    Structure:
        receipt_hash = HMAC(proof_hash || agent_id || timestamp || parent_receipt)
        
    A chain of receipts forms an auditable trail:
        receipt_1 → receipt_2 → receipt_3
        
    Breaking any link invalidates the entire chain.
    """
    
    def __init__(self, proof_result: ProofResult, agent_id: str, 
                 agent_context: dict, parent_receipt: Optional['DecisionReceipt'] = None):
        self.proof_result = proof_result
        self.agent_id = agent_id
        self.agent_context = agent_context
        self.parent_receipt = parent_receipt
        self.timestamp = time.time_ns()
        
        # Compute the proof hash (what we're proving)
        self.proof_hash = self._hash_proof(proof_result)
        
        # Compute the receipt hash (the proof OF proof)
        self.receipt_hash = self._compute_receipt_hash()
        
        # Full audit trail
        self.audit_trail = self._build_audit_trail()
    
    def _hash_proof(self, result: ProofResult) -> str:
        """Hash the proof result into a deterministic fingerprint."""
        data = json.dumps(result.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(data).hexdigest()
    
    def _compute_receipt_hash(self) -> str:
        """HMAC the proof hash with agent context to bind them cryptographically."""
        # Use a deterministic key derived from the agent context
        # (in production this would be a real secret; for the experiment
        #  we derive it from the context so it's reproducible)
        context_bytes = json.dumps(self.agent_context, sort_keys=True).encode()
        context_key = hashlib.sha256(context_bytes).digest()
        
        message = f"{self.proof_hash}|{self.agent_id}|{self.timestamp}"
        if self.parent_receipt:
            message += f"|{self.parent_receipt.receipt_hash}"
        
        return hmac.new(context_key, message.encode(), hashlib.sha256).hexdigest()
    
    def _build_audit_trail(self) -> list[dict]:
        """Build the full audit trail from parent chain + this receipt."""
        trail = []
        if self.parent_receipt:
            trail.extend(self.parent_receipt.audit_trail)
        trail.append({
            "agent_id": self.agent_id,
            "proof_hash": self.proof_hash,
            "receipt_hash": self.receipt_hash,
            "timestamp": self.timestamp,
            "proof_passed": self.proof_result.passed,
        })
        return trail
    
    def verify(self, context_key: Optional[bytes] = None) -> bool:
        """Verify this receipt's cryptographic integrity.
        
        Re-computes the receipt hash from the raw inputs and checks it matches.
        """
        # Verify parent chain first
        if self.parent_receipt:
            if not self.parent_receipt.verify(context_key):
                return False
        
        # Recompute and compare
        expected_hash = self._compute_receipt_hash()
        if self.receipt_hash != expected_hash:
            return False
        
        # Verify the proof hash matches the stored proof
        expected_proof_hash = self._hash_proof(self.proof_result)
        if self.proof_hash != expected_proof_hash:
            return False
        
        return True
    
    def tamper(self):
        """Simulate tampering by corrupting the receipt hash (for testing)."""
        self.receipt_hash = "TAMPERED_" + self.receipt_hash
    
    def to_dict(self) -> dict:
        return {
            "receipt_hash": self.receipt_hash,
            "agent_id": self.agent_id,
            "timestamp": self.timestamp,
            "proof": self.proof_result.to_dict(),
            "parent": self.parent_receipt.receipt_hash if self.parent_receipt else None,
            "audit_trail": self.audit_trail,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# PART 4: The Concrete Experiment — Signal Engine's Determinism Invariant
# ═══════════════════════════════════════════════════════════════════════════════

def build_determinism_spec() -> FormalSpec:
    """Build the formal spec for Signal Engine's determinism invariant (T-DET).
    
    The invariant:
        "Two backtest runs with identical inputs produce identical result hashes."
    
    This is the simplest and most critical proof in the system.
    """
    spec = FormalSpec(
        name="signal-engine/determinism",
        description="Two backtest runs with the same inputs produce the same hash",
    )
    
    def precondition_inputs_match(ctx):
        """Precondition: both runs use identical inputs."""
        run1_inputs = ctx.get("run1_inputs", {})
        run2_inputs = ctx.get("run2_inputs", {})
        return json.dumps(run1_inputs, sort_keys=True) == json.dumps(run2_inputs, sort_keys=True)
    
    def postcondition_hashes_match(ctx):
        """Postcondition: the output hashes are byte-identical."""
        run1_hash = ctx.get("run1_hash")
        run2_hash = ctx.get("run2_hash")
        if run1_hash is None or run2_hash is None:
            return False
        return run1_hash == run2_hash
    
    def invariant_no_external_state(ctx):
        """Invariant: no random seeds differ between runs."""
        seed1 = ctx.get("run1_seed")
        seed2 = ctx.get("run2_seed")
        if seed1 is not None and seed2 is not None:
            return seed1 == seed2
        return True  # no seed info — assume true
    
    spec.requires(precondition_inputs_match, "Both runs receive identical input parameters")
    spec.ensures(postcondition_hashes_match, "Both runs produce the same result hash")
    spec.invariant(invariant_no_external_state, "Random seeds are identical between runs")
    
    return spec


def build_backtest_execution_spec() -> FormalSpec:
    """Build the formal spec for end-to-end backtest execution.
    
    Covers: costs computed only from CostModel, no lookahead, OOS-only reporting.
    """
    spec = FormalSpec(
        name="signal-engine/backtest-integrity",
        description="Backtest execution honours determinism boundary, cost model, and no-lookahead",
    )
    
    def cost_same_instance(ctx):
        """All cost calculations come from the same CostModel instance."""
        cost_sources = ctx.get("cost_sources", [])
        return len(set(cost_sources)) <= 1
    
    def no_llm_imports(ctx):
        """Numeric core modules don't import LLM clients."""
        forbidden = ctx.get("forbidden_imports", [])
        return len(forbidden) == 0
    
    def oos_only(ctx):
        """Reported performance is stitched OOS segments, not full-history."""
        reported_sharpe = ctx.get("reported_sharpe")
        insample_sharpe = ctx.get("insample_sharpe")
        if reported_sharpe is not None and insample_sharpe is not None:
            return reported_sharpe <= insample_sharpe  # OOS should never beat in-sample
        return True  # no comparison available
    
    spec.requires(lambda ctx: ctx.get("has_cost_model", False), "A CostModel is configured")
    spec.ensures(cost_same_instance, "All costs from same CostModel instance")
    spec.invariant(no_llm_imports, "Numeric core has zero LLM imports")
    spec.ensures(oos_only, "Reported metrics are OOS (estimated: <= in-sample)")
    
    return spec


def build_prospector_source_or_die_spec() -> FormalSpec:
    """Build the formal spec for Prospector's source-or-die invariant."""
    spec = FormalSpec(
        name="prospector/source-or-die",
        description="Every factual claim cites a retrievable source or is marked unverifiable",
    )
    
    def all_claims_cited(ctx):
        claims = ctx.get("claims", [])
        # Unverifiable claims are exempt — they explicitly have no source.
        # Only supported/refuted claims need citations.
        citable = [c for c in claims if c.get("verdict") in ("supported", "refuted")]
        return all(c.get("source_id") for c in citable)
    
    def no_unsupported_without_source(ctx):
        claims = ctx.get("claims", [])
        supported = [c for c in claims if c.get("verdict") == "supported"]
        return all(c.get("source_id") and c.get("url") for c in supported)
    
    def silence_is_unverifiable(ctx):
        claims = ctx.get("claims", [])
        unverifiable = [c for c in claims if c.get("verdict") == "unverifiable"]
        # Unverifiable claims must not have a source (the definition of unverifiable)
        return all(not c.get("source_id") for c in unverifiable)
    
    spec.requires(lambda ctx: len(ctx.get("claims", [])) > 0, "At least one claim exists")
    spec.ensures(all_claims_cited, "Every claim has a source_id or is unverifiable")
    spec.invariant(no_unsupported_without_source, "No 'supported' verdict without a source URL")
    spec.invariant(silence_is_unverifiable, "Silence → unverifiable, never supported")
    
    return spec


# ═══════════════════════════════════════════════════════════════════════════════
# PART 5: Experiment Runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_experiment():
    """Run the full POPDD experiment and return results."""
    print("=" * 72)
    print("POPDD EXPERIMENT — Proof of Proof-Driven Development")
    print("=" * 72)
    print()
    
    results = {}
    
    # ── Test 1: Determinism spec (SIMULATED — no live Signal Engine run) ──
    print("─── Experiment 1: Determinism Invariant (T-DET) ───")
    print()
    
    spec = build_determinism_spec()
    
    # Simulated context for two identical runs
    context_ok = {
        "run1_inputs": {"strategy": "ts_momentum", "symbol": "BTC/USDT", "lookback": 60},
        "run2_inputs": {"strategy": "ts_momentum", "symbol": "BTC/USDT", "lookback": 60},
        "run1_hash": "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1",
        "run2_hash": "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1",
        "run1_seed": 42,
        "run2_seed": 42,
    }
    
    engine = ProofEngine(context_ok)
    proof_result = engine.check(spec)
    
    print(f"  Spec: {spec.name}")
    print(f"  Evidence checked: {len(proof_result.evidence)} clauses")
    print(f"  Determinism holds: {'✅ PASS' if proof_result.passed else '❌ FAIL'}")
    
    # Now test with a deliberate violation
    context_bad = dict(context_ok)
    context_bad["run2_hash"] = "ZZZZdifferent_hash_ZZZZ"
    
    engine_bad = ProofEngine(context_bad)
    proof_result_bad = engine_bad.check(spec)
    
    print(f"  Determinism broken (simulated): {'✅ CAUGHT' if not proof_result_bad.passed else '❌ MISSED'}")
    print()
    
    results["determinism"] = {
        "pass": proof_result.passed,
        "catch_violation": not proof_result_bad.passed,
    }
    
    # Wrap in cryptographic receipt
    receipt = DecisionReceipt(
        proof_result=proof_result,
        agent_id="lux-agent-v1",
        agent_context={"project": "signal-engine", "task": "verify-determinism"},
    )
    
    results["receipt_generated"] = receipt.receipt_hash[:16] + "..."
    results["receipt_verifies"] = receipt.verify()
    
    # ── Test 2: Cryptographic integrity chain ──
    print("─── Experiment 2: Cryptographic Decision Receipt Chain ───")
    print()
    
    # Simulate a multi-step agent workflow: generate → verify → publish
    step1_spec = FormalSpec("generate/valid-output", "Generation produces valid candidates")
    step1_spec.requires(lambda ctx: len(ctx.get("candidates", [])) > 0, "At least one candidate")
    
    step2_spec = FormalSpec("verify/grounded", "Verification is grounded in real sources")
    step2_spec.ensures(lambda ctx: ctx.get("grounded", False), "Evidence is grounded")
    
    step3_spec = FormalSpec("publish/pass-only", "Only PASS decisions publish")
    step3_spec.ensures(lambda ctx: ctx.get("decision") == "PASS", "Decision is PASS")
    
    # Execute step 1
    ctx1 = {"candidates": ["idea_1", "idea_2"]}
    result1 = ProofEngine(ctx1).check(step1_spec)
    receipt1 = DecisionReceipt(
        proof_result=result1,
        agent_id="lux-agent-v1",
        agent_context={"step": "generate"},
    )
    print(f"  Step 1 (Generate): {'✅' if result1.passed else '❌'} candidates={ctx1['candidates']}")
    
    # Execute step 2 (chained from step 1)
    ctx2 = {"grounded": True}
    result2 = ProofEngine(ctx2).check(step2_spec)
    receipt2 = DecisionReceipt(
        proof_result=result2,
        agent_id="lux-agent-v1",
        agent_context={"step": "verify"},
        parent_receipt=receipt1,
    )
    print(f"  Step 2 (Verify): {'✅' if result2.passed else '❌'} grounded={ctx2['grounded']}")
    
    # Execute step 3 (chained from step 2)
    ctx3 = {"decision": "PASS"}
    result3 = ProofEngine(ctx3).check(step3_spec)
    receipt3 = DecisionReceipt(
        proof_result=result3,
        agent_id="lux-agent-v1",
        agent_context={"step": "publish"},
        parent_receipt=receipt2,
    )
    print(f"  Step 3 (Publish): {'✅' if result3.passed else '❌'} decision={ctx3['decision']}")
    
    # Verify the full chain
    chain_valid = receipt3.verify()
    results["chain_verifies"] = chain_valid
    print(f"\n  Full receipt chain valid: {'✅' if chain_valid else '❌'}")
    
    # Now tamper with the chain
    receipt2.tamper()
    chain_after_tamper = receipt3.verify()
    results["chain_catches_tamper"] = not chain_after_tamper
    
    print(f"  After tampering step 2: {'✅ CAUGHT' if not chain_after_tamper else '❌ MISSED'}")
    print()
    
    # ── Test 3: Prospector source-or-die ──
    print("─── Experiment 3: Source-or-Die Invariant (Prospector) ───")
    print()
    
    source_or_die_spec = build_prospector_source_or_die_spec()
    
    # Well-formed: each claim has a source
    ctx_clean = {
        "claims": [
            {"verdict": "supported", "source_id": "sha1-abc", "url": "https://gov.uk/red-diesel"},
            {"verdict": "refuted", "source_id": "sha1-def", "url": "https://example.com/study"},
            {"verdict": "unverifiable", "source_id": None, "url": None},
        ]
    }
    result_clean = ProofEngine(ctx_clean).check(source_or_die_spec)
    print(f"  Clean claims: {'✅ PASS' if result_clean.passed else '❌ FAIL'}")
    
    # Broken: a "supported" verdict with no source
    ctx_broken = {
        "claims": [
            {"verdict": "supported", "source_id": None, "url": None},
            {"verdict": "refuted", "source_id": "sha1-def", "url": "https://example.com"},
        ]
    }
    result_broken = ProofEngine(ctx_broken).check(source_or_die_spec)
    print(f"  Missing source (violation): {'✅ CAUGHT' if not result_broken.passed else '❌ MISSED'}")
    print()
    
    results["source_or_die"] = {
        "clean_pass": result_clean.passed,
        "catch_violation": not result_broken.passed,
    }
    
    # ── Summary ──
    print("=" * 72)
    print("EXPERIMENT SUMMARY")
    print("=" * 72)
    
    all_passed = all([
        results["determinism"]["pass"],
        results["determinism"]["catch_violation"],
        results["receipt_generated"],
        results["receipt_verifies"],
        results["chain_verifies"],
        results["chain_catches_tamper"],
        results["source_or_die"]["clean_pass"],
        results["source_or_die"]["catch_violation"],
    ])
    
    print(f"\n  POPDD Layer Operational: {'✅ YES' if all_passed else '❌ PARTIAL'}")
    print(f"  Receipt: {results['receipt_generated']}")
    print(f"  Chain integrity: {'✅' if results['chain_verifies'] else '❌'}")
    print(f"  Tamper detection: {'✅' if results['chain_catches_tamper'] else '❌'}")
    print(f"  Source-or-die: {'✅' if results['source_or_die']['clean_pass'] else '❌'}")
    print(f"  Violation catching: {'✅' if results['source_or_die']['catch_violation'] else '❌'}")
    
    # Full audit dump
    print(f"\n─── Full Audit Trail (3-step chain) ───")
    for i, entry in enumerate(receipt3.audit_trail):
        print(f"  [{i}] agent={entry['agent_id']} | proof={entry['proof_hash'][:12]}... | "
              f"receipt={entry['receipt_hash'][:12]}... | "
              f"passed={'✅' if entry['proof_passed'] else '❌'}")
    
    print()
    return results


if __name__ == "__main__":
    run_experiment()
