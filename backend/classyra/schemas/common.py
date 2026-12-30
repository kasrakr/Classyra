from pydantic import BaseModel


class FieldProblem(BaseModel):
    field: str
    message: str


class Problem(BaseModel):
    type: str = "about:blank"
    title: str
    status: int
    detail: str
    code: str
    fields: list[FieldProblem] | None = None


class Page[Item](BaseModel):
    items: list[Item]
    total: int
    limit: int
    offset: int
