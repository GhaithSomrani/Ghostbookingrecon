"""Request and response models. Invalid bookings are rejected with HTTP 422."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Month = Literal[
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


class Booking(BaseModel):
    """A booking as the hotel knows it on the day it is made."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "hotel": "City Hotel",
                "lead_time": 120,
                "arrival_date_month": "July",
                "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 3,
                "adults": 2,
                "children": 0,
                "babies": 0,
                "meal": "BB",
                "country": "PRT",
                "market_segment": "Online TA",
                "distribution_channel": "TA/TO",
                "is_repeated_guest": 0,
                "previous_cancellations": 0,
                "previous_bookings_not_canceled": 0,
                "reserved_room_type": "A",
                "deposit_type": "No Deposit",
                "agent": 9,
                "company": None,
                "days_in_waiting_list": 0,
                "customer_type": "Transient",
                "adr": 135.5,
                "total_of_special_requests": 1,
            }
        },
    )

    hotel: Literal["City Hotel", "Resort Hotel"]
    lead_time: int = Field(ge=0, le=1000, description="Days between booking and arrival")
    arrival_date_month: Month
    stays_in_weekend_nights: int = Field(ge=0, le=30)
    stays_in_week_nights: int = Field(ge=0, le=60)
    adults: int = Field(ge=0, le=60)
    children: int = Field(default=0, ge=0, le=10)
    babies: int = Field(default=0, ge=0, le=10)
    meal: Literal["BB", "HB", "FB", "SC", "Undefined"] = "BB"
    country: str = Field(
        pattern=r"^([A-Z]{2,3}|Unknown)$", description="ISO 3166 alpha-3 code, e.g. PRT"
    )
    market_segment: Literal[
        "Online TA",
        "Offline TA/TO",
        "Groups",
        "Direct",
        "Corporate",
        "Complementary",
        "Aviation",
        "Undefined",
    ]
    distribution_channel: Literal["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
    is_repeated_guest: int = Field(default=0, ge=0, le=1)
    previous_cancellations: int = Field(default=0, ge=0, le=100)
    previous_bookings_not_canceled: int = Field(default=0, ge=0, le=100)
    reserved_room_type: str = Field(pattern=r"^[A-P]$")
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"]
    agent: float | None = Field(default=None, ge=0, description="Travel agency ID, if any")
    company: float | None = Field(default=None, ge=0, description="Company ID, if any")
    days_in_waiting_list: int = Field(default=0, ge=0, le=500)
    customer_type: Literal["Transient", "Contract", "Transient-Party", "Group"]
    adr: float = Field(ge=0, le=1000, description="Average daily rate, in euros")
    total_of_special_requests: int = Field(default=0, ge=0, le=10)


class BatchRequest(BaseModel):
    """Up to 1,000 bookings scored in one call."""

    bookings: list[Booking] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    """Score and the action it triggers at the front desk."""

    cancel_probability: float = Field(ge=0, le=1)
    will_cancel: bool
    risk_level: Literal["low", "medium", "high"]
    recommended_action: str
    model_version: str


class BatchResponse(BaseModel):
    """Predictions in the same order as the request."""

    predictions: list[Prediction]
    model_version: str
    count: int


class Health(BaseModel):
    """Liveness and model status."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    model_type: str | None
    model_source: str | None
    shadow_version: str | None
