"""Step 4E. A rule compares a field with one field or a two-field calculation."""
from dataclasses import dataclass
from decimal import Decimal, DecimalException
import operator

from dq_tool.profiler import K_INT, K_FLOAT, K_DATE, K_TEXT, K_BOOL

COMPARE = {">": operator.gt, ">=": operator.ge, "<": operator.lt,
           "<=": operator.le, "==": operator.eq, "!=": operator.ne}
CALCULATE = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
WORDS = {">": "greater than", ">=": "at least", "<": "less than",
         "<=": "at most", "==": "equal to", "!=": "different from"}
DATES = {">": "after", ">=": "on or after", "<": "before", "<=": "on or before",
         "==": "the same date as", "!=": "a different date from"}


@dataclass(frozen=True)
class CrossRule:
    left: str
    op: str
    right: str
    arithmetic: str = ""
    second: str = ""

    @property
    def columns(self):
        return (self.left, self.right, self.second) if self.arithmetic else (self.left, self.right)

    @property
    def expression(self):
        return f"{self.left} {self.op} {self.right} {self.arithmetic} {self.second}".strip()

    def validate(self, columns):
        if self.op not in COMPARE or (self.arithmetic and self.arithmetic not in CALCULATE):
            raise ValueError("Choose a supported comparison and calculation.")
        if bool(self.second) != bool(self.arithmetic) or any(c not in columns for c in self.columns):
            raise ValueError("Select an available field for every part of the rule.")

    def compare(self, kinds, values):
        """Return (passes, expectation), or None for incompatible operands."""
        try:
            if all(k in (K_INT, K_FLOAT) for k in kinds):
                left, right, *extra = map(Decimal, values)
                if extra:
                    right = CALCULATE[self.arithmetic](right, extra[0])
                if not left.is_finite() or not right.is_finite():
                    return None
            elif self.arithmetic:
                return None
            elif kinds == (K_DATE, K_DATE):
                left, right = values
            elif self.op in ("==", "!=") and kinds[0] == kinds[1] and kinds[0] in (K_TEXT, K_BOOL):
                left, right = values
            else:
                return None
            words = DATES if kinds[0] == K_DATE else WORDS
            target = self.right
            if self.arithmetic:
                target += f" {self.arithmetic} {self.second} (calculated as {right})"
            return COMPARE[self.op](left, right), f"{self.left} should be {words[self.op]} {target}."
        except (DecimalException, TypeError, ValueError, OverflowError):
            return None
