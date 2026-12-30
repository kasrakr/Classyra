from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session


class Repository[Model]:
    """Persistence only. Callers own the transaction."""

    model: type[Model]

    def __init__(self, session: Session):
        self.session = session

    def add(self, item: Model) -> Model:
        self.session.add(item)
        self.session.flush()
        return item

    def get(self, item_id: str) -> Model | None:
        return self.session.get(self.model, item_id)

    def list(self, limit: int = 50, offset: int = 0) -> Sequence[Model]:
        query = select(self.model).order_by(self.model.created_at.desc()).limit(limit).offset(offset)
        return self.session.scalars(query).all()

    def count(self) -> int:
        return self.session.scalar(select(func.count()).select_from(self.model))
