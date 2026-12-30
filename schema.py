"""The exact JSON we want: fixed names, fixed types, nothing extra."""
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

ITEM_NAMES = ["revenue", "cost_of_sales", "gross_profit", "operating_expenses", "operating_profit", "interest", "tax", "net_profit"]


class Strict(BaseModel):
    # forbid: no extra fields. strict: "12" is not accepted where a number is needed.
    model_config = ConfigDict(extra="forbid", strict=True)


class Period(Strict):
    type: Literal["quarter", "year"]
    quarter: Literal[1, 2, 3, 4] | None
    year: int

    @model_validator(mode="after")
    def quarter_matches_type(self):
        if (self.type == "quarter") != (self.quarter is not None):
            raise ValueError("quarter must be 1-4 for a quarter and null for a year")
        return self


class Item(Strict):
    name: Literal[tuple(ITEM_NAMES)]
    amount: float
    change_percent: float | None


class Report(Strict):
    company: str
    period: Period
    currency: Literal["INR", "USD", "EUR"]
    unit: Literal["lakh", "crore", "million", "billion"]
    items: list[Item]


def to_json(report):
    """Always write the same data in the same way, so the model has one pattern to learn."""
    return json.dumps(report, ensure_ascii=False, separators=(", ", ": "))
