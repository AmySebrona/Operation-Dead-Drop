"""fol.py
First‑order logic engine for Operation DEAD DROP (Level 2).
Implements terms, atoms, unification (with occurs check), forward and backward chaining,
and a small resolution demonstration.
All logic is hand‑written – no external SAT/logic libraries are used.
"""

from __future__ import annotations
from typing import List, Dict, Tuple, Set, Optional, Any

# ---------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------
class Variable:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self):
        return self.name

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return isinstance(other, Variable) and self.name == other.name


def is_variable(x: Any) -> bool:
    return isinstance(x, Variable)

# ---------------------------------------------------------------------
# Atoms (predicates)
# ---------------------------------------------------------------------
class Atom:
    def __init__(self, pred: str, args: Tuple[Any, ...] = ()):  # args can be Variables or constants
        self.pred = pred
        self.args = args

    def __repr__(self):
        if self.args:
            return f"{self.pred}({', '.join(map(str, self.args))})"
        return f"{self.pred}()"

    def __hash__(self):
        return hash((self.pred, self.args))

    def __eq__(self, other):
        return isinstance(other, Atom) and self.pred == other.pred and self.args == other.args

# ---------------------------------------------------------------------
# Substitution handling
# ---------------------------------------------------------------------
Subst = Dict[Variable, Any]

def apply_subst(term: Any, subst: Subst) -> Any:
    """Recursively apply a substitution to a term (Variable, constant or Atom)."""
    if is_variable(term):
        return subst.get(term, term)
    if isinstance(term, Atom):
        new_args = tuple(apply_subst(a, subst) for a in term.args)
        return Atom(term.pred, new_args)
    # constants (including tuples for cells) are unchanged
    return term

def occurs_check(var: Variable, term: Any, subst: Subst) -> bool:
    """Return True if *var* occurs in *term* after applying current substitution.
    Prevents infinite regress in unification.
    """
    term = apply_subst(term, subst)
    if var == term:
        return True
    if isinstance(term, Atom):
        return any(occurs_check(var, a, subst) for a in term.args)
    return False

def unify(x: Any, y: Any, theta: Subst) -> Optional[Subst]:
    """ Unify two terms under substitution *theta*.
    Returns an extended substitution or None if unification fails.
    """
    x = apply_subst(x, theta)
    y = apply_subst(y, theta)
    if x == y:
        return theta
    if is_variable(x):
        if occurs_check(x, y, theta):
            return None
        new_theta = theta.copy()
        new_theta[x] = y
        return new_theta
    if is_variable(y):
        return unify(y, x, theta)
    if isinstance(x, Atom) and isinstance(y, Atom):
        if x.pred != y.pred or len(x.args) != len(y.args):
            return None
        for a, b in zip(x.args, y.args):
            theta = unify(a, b, theta)
            if theta is None:
                return None
        return theta
    # both are constants but not equal
    return None

# ---------------------------------------------------------------------
# Horn clause representation
# ---------------------------------------------------------------------
# a rule is (head: Atom, body: List[Atom])
Rule = Tuple[Atom, List[Atom]]

def substitute_atom(atom: Atom, subst: Subst) -> Atom:
    return apply_subst(atom, subst)

# ---------------------------------------------------------------------
# Forward chaining – data‑driven inference to a fixed point
# ---------------------------------------------------------------------
def forward_chain(kb_facts: Set[Atom], rules: List[Rule]) -> Tuple[Set[Atom], Dict[Atom, Tuple[Rule, Subst]]]:
    """Derive all reachable facts from *kb_facts* using *rules*.
    Returns the full set of facts and a proof dictionary mapping each derived fact
    to the (rule, substitution) that produced it.
    """
    derived = set(kb_facts)
    proof: Dict[Atom, Tuple[Rule, Subst]] = {}
    changed = True
    while changed:
        changed = False
        for head, body in rules:
            # try to unify each atom in body with known facts
            # we perform a simple backtracking search over body literals
            def backtrack(i: int, theta: Subst) -> Optional[Subst]:
                if i == len(body):
                    return theta
                atom = body[i]
                # generate candidates from derived facts that match predicate
                candidates = [f for f in derived if f.pred == atom.pred]
                for cand in candidates:
                    new_theta = unify(atom, cand, theta)
                    if new_theta is not None:
                        res = backtrack(i + 1, new_theta)
                        if res is not None:
                            return res
                return None

            theta0: Subst = {}
            theta_res = backtrack(0, theta0)
            if theta_res is not None:
                new_fact = substitute_atom(head, theta_res)
                if new_fact not in derived:
                    derived.add(new_fact)
                    proof[new_fact] = ((head, body), theta_res)
                    changed = True
    return derived, proof

# ---------------------------------------------------------------------
# Backward chaining – goal driven proof search
# ---------------------------------------------------------------------
def backward_chain(query: Atom, kb_facts: Set[Atom], rules: List[Rule], depth: int = 0) -> Tuple[bool, Optional[Any]]:
    """Attempt to prove *query* from *kb_facts* and *rules*.
    Returns (True, proof_tree) on success, (False, None) otherwise.
    The proof tree is represented as nested tuples (Rule, substitution, subproofs).
    """
    if query in kb_facts:
        return True, query
    # try to find a rule whose head unifies with the query
    for head, body in rules:
        theta = unify(head, query, {})
        if theta is None:
            continue
        # prove each body atom recursively
        subproofs = []
        succeeded = True
        for atom in body:
            instantiated = apply_subst(atom, theta)
            ok, sub = backward_chain(instantiated, kb_facts, rules, depth + 1)
            if not ok:
                succeeded = False
                break
            subproofs.append(sub)
        if succeeded:
            return True, (head, theta, subproofs)
    return False, None

# ---------------------------------------------------------------------
# Sample Horn clause database for the domain
# ---------------------------------------------------------------------
# Helper to create variables quickly
def V(name: str) -> Variable:
    return Variable(name)

# Rules (as data, not hard‑coded logic)
RULES: List[Rule] = [
    # Safe(x) <= Visited(x)
    (Atom('Safe', (V('x'),)), [Atom('Visited', (V('x'),))]),
    # Safe(x) <= Adjacent(x,y) & Visited(y) & NoTremor(y)
    (Atom('Safe', (V('x'),)), [Atom('Adjacent', (V('x'), V('y'))), Atom('Visited', (V('y'),)), Atom('NoTremor', (V('y'),))]),
    # Mine(x) <= Adjacent(x,y) & Visited(y) & Tremor(y)
    (Atom('Mine', (V('x'),)), [Atom('Adjacent', (V('x'), V('y'))), Atom('Visited', (V('y'),)), Atom('Tremor', (V('y'),))]),
    # Eliminated(x) <= Visited(y) & NoSignal(y) & Within2(x,y)
    (Atom('Eliminated', (V('x'),)), [Atom('Visited', (V('y'),)), Atom('NoSignal', (V('y'),)), Atom('Within2', (V('x'), V('y')))]),
    # Safe(x) <= Adjacent(x,y) & Visited(y) & Tremor(y) & AllSafeNeighbors(y)
    # For simplicity we skip the AllSafeNeighbors helper in this demo.
]

# ---------------------------------------------------------------------
# Resolution demonstration (toy example)
# ---------------------------------------------------------------------
def resolution_demo() -> None:
    """Show a small resolution refutation.
    Example: two signal readings pin down the file location.
    """
    # Clauses are sets of literals; a literal is (positive?, Atom)
    # For brevity we encode only a tiny example.
    # Suppose we have:
    #   ¬SignalStrong(A) ∨ FileAt(B)   (if strong at A then file not at A -> file at B)
    #   ¬SignalWeak(C) ∨ Within2(C,B)   (weak at C means file within distance 2 of C)
    #   SignalStrong(A)                (we observed strong at A)
    #   SignalWeak(C)                  (we observed weak at C)
    #   ¬Within2(C,B) ∨ ¬FileAt(B)     (if not within 2 then not file at B)
    # Resolve to derive contradiction (¬FileAt(B) ∧ FileAt(B)).

    # Represent literals as (sign, Atom) where sign=True means positive.
    def lit(pos: bool, pred: str, *args):
        return (pos, Atom(pred, args))

    clause1 = {lit(False, 'SignalStrong', (1, 1)), lit(True, 'FileAt', (2, 2))}
    clause2 = {lit(False, 'SignalWeak', (8, 8)), lit(True, 'Within2', (8, 8), (2, 2))}
    clause3 = {lit(True, 'SignalStrong', (1, 1))}
    clause4 = {lit(True, 'SignalWeak', (8, 8))}
    clause5 = {lit(False, 'Within2', (8, 8), (2, 2)), lit(False, 'FileAt', (2, 2))}

    clauses = [clause1, clause2, clause3, clause4, clause5]
    print('Resolution demo start:')
    # Simple resolution loop: look for complementary literals between two clauses
    def resolve(c1, c2):
        for (sign1, lit1) in c1:
            for (sign2, lit2) in c2:
                if sign1 != sign2 and lit1.pred == lit2.pred and lit1.args == lit2.args:
                    # combine the remaining literals
                    new_clause = (c1 - {(sign1, lit1)}) | (c2 - {(sign2, lit2)})
                    return new_clause
        return None

    # Perform a few resolution steps manually for illustration
    step1 = resolve(clause1, clause3)  # resolves SignalStrong
    print('Step 1:', step1)
    step2 = resolve(clause2, clause4)  # resolves SignalWeak
    print('Step 2:', step2)
    step3 = resolve(step1, step2)      # combine FileAt and Within2
    print('Step 3:', step3)
    step4 = resolve(step3, clause5)   # resolves Within2 -> contradiction on FileAt
    print('Step 4 (empty clause indicates refutation):', step4)
    print('Resolution demo finished.')

# ---------------------------------------------------------------------
# Helper to turn percepts into FOL facts (used by the agent)
# ---------------------------------------------------------------------
def percept_to_facts(percept: Dict) -> Set[Atom]:
    pos = percept['pos']
    facts: Set[Atom] = {Atom('Visited', (pos,))}
    if percept['tremor']:
        facts.add(Atom('Tremor', (pos,)))
    else:
        facts.add(Atom('NoTremor', (pos,)))
    if percept['signal'] == 'NONE':
        facts.add(Atom('NoSignal', (pos,)))
    # Adjacent relationships are encoded elsewhere (static knowledge)
    return facts
"""
