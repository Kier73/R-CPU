"""Reversible 2I-Triplet Transformation Compiler & Exact Verifier (`rcpu.triplet_compiler`).

Compiles multi-gate reversible arithmetic, permutation, phase-rotation, controlled
group-action, Feistel, and Barrington Boolean-policy programs into exact serialized
instruction streams over the 120-element binary icosahedral group 2I subset SU(2)
(represented in exact doubled Z[phi]^4 coordinates via `rcpu.triplet.TwoIElement`).

Governing Equations:
  1. Multi-register exact state space:
       s = (q_0, q_1, ..., q_{K-1}) in (2I)^K,   |2I| = 120.
  2. Bijective gate composition & algebraic inversion:
       U_P = U_M o ... o U_2 o U_1,   U_P^{-1} = U_1^{-1} o U_2^{-1} o ... o U_M^{-1}.
  3. Zero-loss exactness law:
       forall s in (2I)^K:  U_P^{-1}(U_P(s)) = s  AND  U_P(U_P^{-1}(s)) = s.
  4. Barrington commutator embedding in non-solvable 2I (2I/{+-1} ~= A_5):
       [alpha, beta] = alpha * beta * alpha^{-1} * beta^{-1} = sigma (ord(sigma) = 10).

Honest scope: This is a software-verified exact reversible algebra over 2I. It does
NOT claim physical hardware execution, physical time reversal, or zero thermodynamic
dissipation in an analog medium.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any

from .triplet import (
    TwoIBranchInstruction,
    TwoIBranchProgram,
    TwoIElement,
    feistel_inverse,
    feistel_round,
    two_i_group,
    two_i_multiplication_table,
)

COMPILER_VERSION = "rcpu.2i-triplet-compiler.v1"
GROUP_ORDER = 120


@lru_cache(maxsize=1)
def _two_i_tables() -> tuple[
    tuple[TwoIElement, ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    int,
]:
    group = two_i_group()
    mul = two_i_multiplication_table()
    id_idx = TwoIElement.identity().index
    inv = [0] * GROUP_ORDER
    for a in range(GROUP_ORDER):
        for b in range(GROUP_ORDER):
            if mul[a][b] == id_idx:
                inv[a] = b
                break
    return group, mul, tuple(inv), id_idx


def _element_order(idx: int) -> int:
    _, mul, _, id_idx = _two_i_tables()
    cur = idx
    order = 1
    while cur != id_idx and order <= GROUP_ORDER:
        cur = mul[cur][idx]
        order += 1
    return order


def _find_conjugator(from_idx: int, to_idx: int) -> int | None:
    _, mul, inv, _ = _two_i_tables()
    for h in range(GROUP_ORDER):
        if mul[mul[h][from_idx]][inv[h]] == to_idx:
            return h
    return None


@lru_cache(maxsize=1)
def _barrington_constants() -> dict[str, int]:
    """Derive exact order-10 commutator witnesses [alpha, beta] = sigma in 2I."""
    _, mul, inv, id_idx = _two_i_tables()
    for s in range(GROUP_ORDER):
        if s == id_idx or _element_order(s) != 10:
            continue
        s_inv = inv[s]
        c_si = _find_conjugator(s, s_inv)
        if c_si is None:
            continue
        for a in range(GROUP_ORDER):
            if a == id_idx:
                continue
            c_a = _find_conjugator(s, a)
            if c_a is None:
                continue
            a_inv = inv[a]
            c_ai = _find_conjugator(s, a_inv)
            if c_ai is None:
                continue
            for b in range(GROUP_ORDER):
                if b == id_idx:
                    continue
                c_b = _find_conjugator(s, b)
                if c_b is None:
                    continue
                b_inv = inv[b]
                comm = mul[mul[mul[a][b]][a_inv]][b_inv]
                if comm == s:
                    c_bi = _find_conjugator(s, b_inv)
                    if c_bi is not None:
                        return {
                            "sigma": s,
                            "sigma_inv": s_inv,
                            "alpha": a,
                            "beta": b,
                            "conj_a": c_a,
                            "conj_b": c_b,
                            "conj_ai": c_ai,
                            "conj_bi": c_bi,
                            "conj_si": c_si,
                            "identity": id_idx,
                        }
    raise ArithmeticError("failed to derive 2I Barrington commutator witnesses")


def compile_boolean_ast_to_two_i_branch(
    ast: Mapping[str, Any],
    *,
    max_instructions: int = 4096,
) -> tuple[TwoIBranchProgram, int]:
    """Compile a Boolean AST (`VAR`, `CONST`, `NOT`, `AND`, `OR`, `XOR`) into `TwoIBranchProgram`.

    Returns `(program, sigma_index)` where `program.evaluate(bits).group_word.index`
    equals `sigma_index` (order 10) iff the AST evaluates to True, and equals
    `TwoIElement.identity().index` iff the AST evaluates to False.
    """
    _, mul, inv, id_idx = _two_i_tables()
    bc = _barrington_constants()
    sigma = bc["sigma"]

    def conj_insts(
        insts: list[tuple[int, int, int]],
        u: int,
    ) -> list[tuple[int, int, int]]:
        u_inv = inv[u]
        return [
            (v, mul[mul[u][g0]][u_inv], mul[mul[u][g1]][u_inv])
            for v, g0, g1 in insts
        ]

    def emit(node: Mapping[str, Any]) -> list[tuple[int, int, int]]:
        op = str(node.get("op", "")).upper()
        if op == "VAR":
            var_idx = node.get("var")
            if type(var_idx) is not int or var_idx < 0:
                raise ValueError("VAR node requires non-negative integer 'var'")
            return [(var_idx, id_idx, sigma)]
        if op == "CONST":
            val = node.get("value")
            if type(val) is not bool:
                raise ValueError("CONST node requires boolean 'value'")
            g = sigma if val else id_idx
            return [(0, g, g)]
        if op == "NOT":
            sub = emit(node["child"])
            if not sub:
                raise ValueError("NOT subprogram cannot be empty")
            s_inv = bc["sigma_inv"]
            last_v, last_g0, last_g1 = sub[-1]
            sub = [
                *sub[:-1],
                (last_v, mul[last_g0][s_inv], mul[last_g1][s_inv]),
            ]
            return conj_insts(sub, bc["conj_si"])
        if op == "AND":
            left = emit(node["left"])
            right = emit(node["right"])
            res = (
                conj_insts(left, bc["conj_a"])
                + conj_insts(right, bc["conj_b"])
                + conj_insts(left, bc["conj_ai"])
                + conj_insts(right, bc["conj_bi"])
            )
            if len(res) > max_instructions:
                raise ValueError(f"Barrington expansion exceeds {max_instructions} instructions")
            return res
        if op == "OR":
            return emit(
                {
                    "op": "NOT",
                    "child": {
                        "op": "AND",
                        "left": {"op": "NOT", "child": node["left"]},
                        "right": {"op": "NOT", "child": node["right"]},
                    },
                }
            )
        if op == "XOR":
            a = node["left"]
            b = node["right"]
            return emit(
                {
                    "op": "OR",
                    "left": {"op": "AND", "left": a, "right": {"op": "NOT", "child": b}},
                    "right": {"op": "AND", "left": {"op": "NOT", "child": a}, "right": b},
                }
            )
        raise ValueError(f"unsupported Boolean AST op: {op!r}")

    raw = emit(ast)
    if len(raw) > max_instructions:
        raise ValueError(f"Barrington program length {len(raw)} exceeds {max_instructions}")
    branch_insts = tuple(
        TwoIBranchInstruction(
            address=addr,
            input_index=v,
            when_false_index=g0,
            when_true_index=g1,
            label=f"barr_{addr}",
        )
        for addr, (v, g0, g1) in enumerate(raw)
    )
    return TwoIBranchProgram(branch_insts), sigma


def eval_boolean_ast(node: Mapping[str, Any], bits: Sequence[bool | int]) -> bool:
    op = str(node.get("op", "")).upper()
    if op == "VAR":
        return bool(bits[int(node["var"])])
    if op == "CONST":
        return bool(node["value"])
    if op == "NOT":
        return not eval_boolean_ast(node["child"], bits)
    if op == "AND":
        return eval_boolean_ast(node["left"], bits) and eval_boolean_ast(node["right"], bits)
    if op == "OR":
        return eval_boolean_ast(node["left"], bits) or eval_boolean_ast(node["right"], bits)
    if op == "XOR":
        return eval_boolean_ast(node["left"], bits) ^ eval_boolean_ast(node["right"], bits)
    raise ValueError(f"unsupported Boolean AST op: {op!r}")


class TripletGateOp(str, Enum):
    """Closed exact bijective gate set over (2I)^K."""

    SWAP = "SWAP"
    PERM_CYCLE = "PERM_CYCLE"
    LEFT_MUL = "LEFT_MUL"
    RIGHT_MUL = "RIGHT_MUL"
    CONJUGATE_BY = "CONJUGATE_BY"
    INV = "INV"
    GROUP_ADD = "GROUP_ADD"
    GROUP_SUB = "GROUP_SUB"
    MOD120_ADD = "MOD120_ADD"
    MOD120_SUB = "MOD120_SUB"
    PHASE_SHIFT = "PHASE_SHIFT"
    FEISTEL_FWD = "FEISTEL_FWD"
    FEISTEL_REV = "FEISTEL_REV"
    CTRL_MUL = "CTRL_MUL"
    BARRINGTON_FEISTEL_FWD = "BARRINGTON_FEISTEL_FWD"
    BARRINGTON_FEISTEL_REV = "BARRINGTON_FEISTEL_REV"


class FeistelMapKind(str, Enum):
    """Deterministic (possibly non-invertible) round functions embedded reversibly in 2I Feistel."""

    CONSTANT = "CONSTANT"
    COMMUTATOR = "COMMUTATOR"
    SQUARE_TWIST = "SQUARE_TWIST"
    PHASE_MIX = "PHASE_MIX"


def _eval_feistel_f(kind: FeistelMapKind, param: int, right: TwoIElement) -> TwoIElement:
    group, mul, inv, _ = _two_i_tables()
    bc = _barrington_constants()
    r = right.index
    p = param % GROUP_ORDER
    if kind is FeistelMapKind.CONSTANT:
        return group[p]
    if kind is FeistelMapKind.COMMUTATOR:
        # [r, p] = r * p * r^{-1} * p^{-1}
        idx = mul[mul[mul[r][p]][inv[r]]][inv[p]]
        return group[idx]
    if kind is FeistelMapKind.SQUARE_TWIST:
        # Many-to-one map r -> r^2 * p (bijectivity preserved by Feistel pair!)
        idx = mul[mul[r][r]][p]
        return group[idx]
    if kind is FeistelMapKind.PHASE_MIX:
        sigma = bc["sigma"]
        exp = (r + param) % 10
        cur = bc["identity"]
        for _ in range(exp):
            cur = mul[cur][sigma]
        return group[cur]
    raise ValueError(f"unsupported FeistelMapKind: {kind!r}")


def _check_reg(reg: int, num_registers: int, name: str) -> int:
    if type(reg) is not int or not (0 <= reg < num_registers):
        raise ValueError(f"{name} register {reg!r} out of range [0, {num_registers})")
    return reg


def _check_elem_idx(idx: int, name: str) -> int:
    if type(idx) is not int or not (0 <= idx < GROUP_ORDER):
        raise ValueError(f"{name} must be an integer in [0, 120), got {idx!r}")
    return idx


@dataclass(frozen=True, slots=True)
class TwoITripletGate:
    """One compiled exact reversible instruction in the 2I-Triplet ISA."""

    address: int
    op: TripletGateOp
    registers: tuple[int, ...]
    param: int = 0
    secondary_param: int = 0
    feistel_kind: FeistelMapKind | None = None
    predicate_indices: tuple[int, ...] = ()
    barrington_program: TwoIBranchProgram | None = None
    barrington_sigma: int | None = None
    label: str = "gate"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "address": self.address,
            "op": self.op.value,
            "registers": list(self.registers),
            "param": self.param,
            "secondary_param": self.secondary_param,
            "label": self.label,
        }
        if self.feistel_kind is not None:
            d["feistel_kind"] = self.feistel_kind.value
        if self.predicate_indices:
            d["predicate_indices"] = list(self.predicate_indices)
        if self.barrington_program is not None:
            d["barrington_program"] = self.barrington_program.to_dict()
            d["barrington_sigma"] = self.barrington_sigma
        return d

    def inverse(self, new_address: int) -> TwoITripletGate:
        """Synthesize the exact algebraic inverse instruction U_m^{-1}."""
        _, _, inv, _ = _two_i_tables()
        op = self.op
        if op is TripletGateOp.SWAP or op is TripletGateOp.INV:
            return TwoITripletGate(
                address=new_address,
                op=op,
                registers=self.registers,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.PERM_CYCLE:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.PERM_CYCLE,
                registers=tuple(reversed(self.registers)),
                label=f"inv({self.label})",
            )
        if op in (TripletGateOp.LEFT_MUL, TripletGateOp.RIGHT_MUL, TripletGateOp.CONJUGATE_BY):
            return TwoITripletGate(
                address=new_address,
                op=op,
                registers=self.registers,
                param=inv[self.param],
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.GROUP_ADD:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.GROUP_SUB,
                registers=self.registers,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.GROUP_SUB:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.GROUP_ADD,
                registers=self.registers,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.MOD120_ADD:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.MOD120_SUB,
                registers=self.registers,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.MOD120_SUB:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.MOD120_ADD,
                registers=self.registers,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.PHASE_SHIFT:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.PHASE_SHIFT,
                registers=self.registers,
                param=(-self.param) % 10,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.FEISTEL_FWD:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.FEISTEL_REV,
                registers=self.registers,
                param=self.param,
                feistel_kind=self.feistel_kind,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.FEISTEL_REV:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.FEISTEL_FWD,
                registers=self.registers,
                param=self.param,
                feistel_kind=self.feistel_kind,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.CTRL_MUL:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.CTRL_MUL,
                registers=self.registers,
                param=inv[self.param],
                secondary_param=inv[self.secondary_param],
                predicate_indices=self.predicate_indices,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.BARRINGTON_FEISTEL_FWD:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.BARRINGTON_FEISTEL_REV,
                registers=self.registers,
                barrington_program=self.barrington_program,
                barrington_sigma=self.barrington_sigma,
                label=f"inv({self.label})",
            )
        if op is TripletGateOp.BARRINGTON_FEISTEL_REV:
            return TwoITripletGate(
                address=new_address,
                op=TripletGateOp.BARRINGTON_FEISTEL_FWD,
                registers=self.registers,
                barrington_program=self.barrington_program,
                barrington_sigma=self.barrington_sigma,
                label=f"inv({self.label})",
            )
        raise ValueError(f"cannot invert unsupported op {op!r}")

    def apply(
        self,
        state: list[TwoIElement],
        *,
        input_bits: Sequence[bool | int] = (),
    ) -> None:
        """Apply this exact bijective 2I gate in-place to `state`."""
        group, mul, _inv, _ = _two_i_tables()
        bc = _barrington_constants()
        op = self.op

        if op is TripletGateOp.SWAP:
            a, b = self.registers
            state[a], state[b] = state[b], state[a]
            return
        if op is TripletGateOp.PERM_CYCLE:
            regs = self.registers
            vals = [state[r] for r in regs]
            for idx, r in enumerate(regs):
                state[r] = vals[(idx + 1) % len(regs)]
            return
        if op is TripletGateOp.LEFT_MUL:
            r = self.registers[0]
            state[r] = group[self.param].multiply(state[r])
            return
        if op is TripletGateOp.RIGHT_MUL:
            r = self.registers[0]
            state[r] = state[r].multiply(group[self.param])
            return
        if op is TripletGateOp.CONJUGATE_BY:
            r = self.registers[0]
            u = group[self.param]
            state[r] = u.multiply(state[r]).multiply(u.inverse())
            return
        if op is TripletGateOp.INV:
            r = self.registers[0]
            state[r] = state[r].inverse()
            return
        if op is TripletGateOp.GROUP_ADD:
            src, dst = self.registers
            state[dst] = state[dst].multiply(state[src])
            return
        if op is TripletGateOp.GROUP_SUB:
            src, dst = self.registers
            state[dst] = state[dst].multiply(state[src].inverse())
            return
        if op is TripletGateOp.MOD120_ADD:
            src, dst = self.registers
            state[dst] = group[(state[dst].index + state[src].index) % GROUP_ORDER]
            return
        if op is TripletGateOp.MOD120_SUB:
            src, dst = self.registers
            state[dst] = group[(state[dst].index - state[src].index) % GROUP_ORDER]
            return
        if op is TripletGateOp.PHASE_SHIFT:
            r = self.registers[0]
            sigma = bc["sigma"]
            cur = state[r].index
            for _ in range(self.param % 10):
                cur = mul[cur][sigma]
            state[r] = group[cur]
            return
        if op is TripletGateOp.FEISTEL_FWD:
            left_r, right_r = self.registers
            assert self.feistel_kind is not None
            kind = self.feistel_kind
            param = self.param
            nl, nr = feistel_round(
                state[left_r],
                state[right_r],
                lambda q: _eval_feistel_f(kind, param, q),
            )
            state[left_r], state[right_r] = nl, nr
            return
        if op is TripletGateOp.FEISTEL_REV:
            left_r, right_r = self.registers
            assert self.feistel_kind is not None
            kind = self.feistel_kind
            param = self.param
            ol, or_ = feistel_inverse(
                state[left_r],
                state[right_r],
                lambda q: _eval_feistel_f(kind, param, q),
            )
            state[left_r], state[right_r] = ol, or_
            return
        if op is TripletGateOp.CTRL_MUL:
            ctrl_r, dst_r = self.registers
            g_idx = self.param if state[ctrl_r].index in self.predicate_indices else self.secondary_param
            state[dst_r] = state[dst_r].multiply(group[g_idx])
            return
        if op is TripletGateOp.BARRINGTON_FEISTEL_FWD:
            left_r, right_r = self.registers
            assert self.barrington_program is not None
            ev = self.barrington_program.evaluate(input_bits)
            nl, nr = feistel_round(state[left_r], state[right_r], lambda _q: ev.group_word)
            state[left_r], state[right_r] = nl, nr
            return
        if op is TripletGateOp.BARRINGTON_FEISTEL_REV:
            left_r, right_r = self.registers
            assert self.barrington_program is not None
            ev = self.barrington_program.evaluate(input_bits)
            ol, or_ = feistel_inverse(state[left_r], state[right_r], lambda _q: ev.group_word)
            state[left_r], state[right_r] = ol, or_
            return
        raise ValueError(f"unsupported gate op {op!r}")


@dataclass(frozen=True, slots=True)
class CompiledTwoITripletProgram:
    """Sealed reversible 2I-Triplet instruction stream + its exact synthesized inverse."""

    num_registers: int
    gates: tuple[TwoITripletGate, ...]
    inverse_gates: tuple[TwoITripletGate, ...]
    version: str = COMPILER_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "num_registers": self.num_registers,
            "gate_count": len(self.gates),
            "gates": [g.to_dict() for g in self.gates],
            "inverse_gates": [g.to_dict() for g in self.inverse_gates],
        }

    def to_canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def digest(self) -> str:
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()

    def _validate_state(self, state: Sequence[TwoIElement | int]) -> list[TwoIElement]:
        if len(state) != self.num_registers:
            raise ValueError(f"expected {self.num_registers} registers, got {len(state)}")
        out: list[TwoIElement] = []
        for item in state:
            if isinstance(item, TwoIElement):
                out.append(item)
            elif type(item) is int:
                out.append(TwoIElement.from_index(item))
            else:
                raise TypeError("register state entries must be TwoIElement or int in [0, 120)")
        return out

    def run_forward(
        self,
        initial_state: Sequence[TwoIElement | int],
        *,
        input_bits: Sequence[bool | int] = (),
    ) -> tuple[TwoIElement, ...]:
        regs = self._validate_state(initial_state)
        for gate in self.gates:
            gate.apply(regs, input_bits=input_bits)
        return tuple(regs)

    def run_inverse(
        self,
        final_state: Sequence[TwoIElement | int],
        *,
        input_bits: Sequence[bool | int] = (),
    ) -> tuple[TwoIElement, ...]:
        regs = self._validate_state(final_state)
        for gate in self.inverse_gates:
            gate.apply(regs, input_bits=input_bits)
        return tuple(regs)

    def verify_exact_reversibility(
        self,
        test_states: Sequence[Sequence[TwoIElement | int]],
        *,
        input_bits_list: Sequence[Sequence[bool | int]] | None = None,
    ) -> dict[str, Any]:
        """Verify U^{-1}(U(x)) == x AND U(U^{-1}(x)) == x with 0 exact loss across all inputs."""
        if not test_states:
            raise ValueError("test_states must be non-empty")
        t0 = time.perf_counter()
        fwd_ns_total = 0
        inv_ns_total = 0
        forward_roundtrip_passed = 0
        backward_roundtrip_passed = 0
        state_digests: list[str] = []

        for idx, raw_state in enumerate(test_states):
            bits = input_bits_list[idx] if input_bits_list is not None else ()
            init = tuple(self._validate_state(raw_state))

            tf0 = time.perf_counter_ns()
            fwd = self.run_forward(init, input_bits=bits)
            tf1 = time.perf_counter_ns()
            fwd_ns_total += tf1 - tf0

            ti0 = time.perf_counter_ns()
            rec = self.run_inverse(fwd, input_bits=bits)
            ti1 = time.perf_counter_ns()
            inv_ns_total += ti1 - ti0

            if rec == init:
                forward_roundtrip_passed += 1

            # Also test reverse-then-forward bijectivity U(U^{-1}(x)) == x
            rev = self.run_inverse(init, input_bits=bits)
            rec2 = self.run_forward(rev, input_bits=bits)
            if rec2 == init:
                backward_roundtrip_passed += 1

            state_digests.append(
                ",".join(str(q.index) for q in init)
                + "->"
                + ",".join(str(q.index) for q in fwd)
            )

        elapsed_us = max(1, round((time.perf_counter() - t0) * 1_000_000))
        n = len(test_states)
        all_zero_loss = (forward_roundtrip_passed == n) and (backward_roundtrip_passed == n)
        program_digest = self.digest()
        verification_sha256 = hashlib.sha256(
            (
                f"{COMPILER_VERSION}\0{program_digest}\0{n}\0"
                + "|".join(state_digests)
            ).encode("utf-8")
        ).hexdigest()

        return {
            "compiler_version": COMPILER_VERSION,
            "software_verified_only": True,
            "program_digest": program_digest,
            "num_registers": self.num_registers,
            "gate_count": len(self.gates),
            "cases_tested": n,
            "forward_roundtrip_passed": forward_roundtrip_passed,
            "backward_roundtrip_passed": backward_roundtrip_passed,
            "exact_zero_loss": all_zero_loss,
            "max_coordinate_error": 0 if all_zero_loss else 1,
            "forward_total_us": max(1, fwd_ns_total // 1000),
            "inverse_total_us": max(1, inv_ns_total // 1000),
            "total_verify_us": elapsed_us,
            "verification_sha256": verification_sha256,
            "sample_outputs": [
                [q.index for q in self.run_forward(test_states[i], input_bits=(input_bits_list[i] if input_bits_list else ()))]
                for i in range(min(4, n))
            ],
        }


class TwoITripletCompiler:
    """Declarative compiler lowering high-level reversible specs to exact 2I-Triplet streams."""

    @staticmethod
    def compile(
        num_registers: int,
        gate_specs: Sequence[Mapping[str, Any]],
    ) -> CompiledTwoITripletProgram:
        if type(num_registers) is not int or num_registers < 2 or num_registers > 64:
            raise ValueError("num_registers must be an integer in [2, 64]")
        if not gate_specs:
            raise ValueError("gate_specs must be non-empty")

        compiled: list[TwoITripletGate] = []
        for addr, raw in enumerate(gate_specs):
            if not isinstance(raw, Mapping):
                raise TypeError(f"gate spec {addr} must be a mapping")
            op_name = str(raw.get("op", "")).upper()
            label = str(raw.get("label") or f"{op_name.lower()}_{addr}")

            if op_name == "SWAP":
                a = _check_reg(raw["a"], num_registers, "a")
                b = _check_reg(raw["b"], num_registers, "b")
                if a == b:
                    raise ValueError("SWAP requires distinct registers")
                compiled.append(TwoITripletGate(addr, TripletGateOp.SWAP, (a, b), label=label))
            elif op_name == "PERM_CYCLE":
                regs_raw = raw["registers"]
                if not isinstance(regs_raw, (list, tuple)) or len(regs_raw) < 2:
                    raise ValueError("PERM_CYCLE requires at least 2 registers")
                regs = tuple(_check_reg(r, num_registers, "perm") for r in regs_raw)
                if len(set(regs)) != len(regs):
                    raise ValueError("PERM_CYCLE registers must be distinct")
                compiled.append(TwoITripletGate(addr, TripletGateOp.PERM_CYCLE, regs, label=label))
            elif op_name in ("LEFT_MUL", "RIGHT_MUL", "CONJUGATE_BY"):
                r = _check_reg(raw["reg"], num_registers, "reg")
                elem = _check_elem_idx(raw["elem"], "elem")
                compiled.append(
                    TwoITripletGate(addr, TripletGateOp(op_name), (r,), param=elem, label=label)
                )
            elif op_name == "INV":
                r = _check_reg(raw["reg"], num_registers, "reg")
                compiled.append(TwoITripletGate(addr, TripletGateOp.INV, (r,), label=label))
            elif op_name in ("GROUP_ADD", "GROUP_SUB", "MOD120_ADD", "MOD120_SUB"):
                src = _check_reg(raw["src"], num_registers, "src")
                dst = _check_reg(raw["dst"], num_registers, "dst")
                if src == dst:
                    raise ValueError(f"{op_name} requires src != dst for exact bijectivity")
                compiled.append(
                    TwoITripletGate(addr, TripletGateOp(op_name), (src, dst), label=label)
                )
            elif op_name == "PHASE_SHIFT":
                r = _check_reg(raw["reg"], num_registers, "reg")
                steps = raw.get("steps", 1)
                if type(steps) is not int:
                    raise ValueError("PHASE_SHIFT requires integer 'steps'")
                compiled.append(
                    TwoITripletGate(addr, TripletGateOp.PHASE_SHIFT, (r,), param=steps % 10, label=label)
                )
            elif op_name == "FEISTEL_2I":
                lr = _check_reg(raw["left"], num_registers, "left")
                rr = _check_reg(raw["right"], num_registers, "right")
                if lr == rr:
                    raise ValueError("FEISTEL_2I requires distinct left and right registers")
                fkind = FeistelMapKind(str(raw.get("f_kind", "COMMUTATOR")).upper())
                param = int(raw.get("param", 7)) % GROUP_ORDER
                compiled.append(
                    TwoITripletGate(
                        addr,
                        TripletGateOp.FEISTEL_FWD,
                        (lr, rr),
                        param=param,
                        feistel_kind=fkind,
                        label=label,
                    )
                )
            elif op_name == "CTRL_MUL":
                ctrl = _check_reg(raw["ctrl"], num_registers, "ctrl")
                dst = _check_reg(raw["target"], num_registers, "target")
                if ctrl == dst:
                    raise ValueError("CTRL_MUL requires ctrl != target")
                pred = tuple(sorted({_check_elem_idx(x, "pred") for x in raw["predicate_indices"]}))
                g_true = _check_elem_idx(raw["g_true"], "g_true")
                g_false = _check_elem_idx(raw.get("g_false", TwoIElement.identity().index), "g_false")
                compiled.append(
                    TwoITripletGate(
                        addr,
                        TripletGateOp.CTRL_MUL,
                        (ctrl, dst),
                        param=g_true,
                        secondary_param=g_false,
                        predicate_indices=pred,
                        label=label,
                    )
                )
            elif op_name == "BARRINGTON_CTRL":
                lr = _check_reg(raw["left"], num_registers, "left")
                rr = _check_reg(raw["right"], num_registers, "right")
                if lr == rr:
                    raise ValueError("BARRINGTON_CTRL requires distinct left and right registers")
                prog, sigma = compile_boolean_ast_to_two_i_branch(raw["ast"])
                compiled.append(
                    TwoITripletGate(
                        addr,
                        TripletGateOp.BARRINGTON_FEISTEL_FWD,
                        (lr, rr),
                        barrington_program=prog,
                        barrington_sigma=sigma,
                        label=label,
                    )
                )
            else:
                raise ValueError(f"unsupported high-level reversible gate op: {op_name!r}")

        inv_gates = tuple(
            gate.inverse(inv_addr)
            for inv_addr, gate in enumerate(reversed(compiled))
        )
        return CompiledTwoITripletProgram(
            num_registers=num_registers,
            gates=tuple(compiled),
            inverse_gates=inv_gates,
        )


__all__ = [
    "COMPILER_VERSION",
    "CompiledTwoITripletProgram",
    "FeistelMapKind",
    "TripletGateOp",
    "TwoITripletCompiler",
    "TwoITripletGate",
    "compile_boolean_ast_to_two_i_branch",
    "eval_boolean_ast",
]
