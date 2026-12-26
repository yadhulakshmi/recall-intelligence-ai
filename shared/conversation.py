"""Session-local retrieval context, independent of generated answers."""
import json
import re
from collections import deque
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from shared.retrieval import CAMPAIGN, Filters, normalized

FOLLOWUP = re.compile(
    r"^(?:and\s+|what about\s+)?(?:what(?:'s| is| was| are| were)?\s+)?"
    r"(?:the |its |this |that )?(?:remedy|repair|fix|corrective action|"
    r"safety risk|risk|consequence|defect|hazard|recall|campaign)\b|"
    r"^(?:how (?:do they|is it|was it)|what (?:happens|did they do))", re.I)


class Rewrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=500)


class Session:
    def __init__(self, engine, options, history=5):
        if not 1 <= history <= 20:
            raise ValueError("History must be between 1 and 20")
        self.history = deque(maxlen=history)
        self.engine = engine
        self.options = options
        self.context = Filters()
        self.vehicles = {(c.record.make, c.record.model) for c in engine.items}

    def reset(self):
        self.history.clear()
        self.context = Filters()

    def ask(self, question, filters=None, provider=None):
        start = perf_counter()
        explicit = (filters or Filters()).resolve(question)
        text = normalized(question)
        vehicles = [(make, model) for make, model in self.vehicles
                    if make and model and normalized(make + " " + model) in text]
        if len(vehicles) > 1:
            raise ValueError("Ambiguous vehicle. Specify one make and model.")
        if vehicles:
            make, model = vehicles[0]
            for field, value in (("make", make), ("model", model)):
                requested = getattr(explicit, field)
                if requested and normalized(requested) != normalized(value):
                    raise ValueError("Vehicle conflicts with requested filters")
            explicit = explicit.model_copy(update={"make": make, "model": model})
        years = re.findall(r"\b(?:19|20)\d{2}\b", text)
        if vehicles and len(years) > 1:
            raise ValueError("Ambiguous model year")
        if vehicles and years and explicit.year and int(years[0]) != explicit.year:
            raise ValueError("Year conflicts with requested filters")
        if vehicles and len(years) == 1 and not explicit.year:
            explicit = explicit.model_copy(update={"year": int(years[0])})
        followup = (not explicit.model_dump(exclude_defaults=True) and
                    not years and FOLLOWUP.match(text) and
                    not re.search(r"\b(?:for|on|of|about|in)\s+(?!it\b|this\b|that\b)", text))
        active = self.context if followup else explicit
        query = question
        if followup and active.model_dump(exclude_defaults=True):
            if provider:
                prompt = json.dumps(dict(question=question,
                                         filters=active.model_dump(mode="json")))
                query = Rewrite.model_validate_json(provider.contextualize(prompt)).query.strip()
                if not query or any(x.upper() != active.campaign for x in CAMPAIGN.findall(query)):
                    raise ValueError("Invalid contextualization")
            details = [str(v) for v in active.model_dump(exclude_defaults=True).values()]
            query += " " + " ".join(details)
        result = self.engine.retrieve(query, "filtered", self.options, active)
        result.update(architecture="conversational", original=question, contextualized=query,
                      retrieval_ms=(perf_counter() - start) * 1000)
        self.context = active
        self.history.append(result)
        return result
