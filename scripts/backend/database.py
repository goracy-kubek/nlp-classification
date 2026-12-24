import os
from datetime import datetime, timezone
from scripts.backend.constants import TEXT2ID

from sqlalchemy import DateTime, ForeignKey, String, create_engine, select
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    sessionmaker,
)

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://user:user@localhost:5432/comclassify"
)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False)

class Base(DeclarativeBase):
    pass

class Comment(Base):
    __tablename__ = "comment"

    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str] = mapped_column(String)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("prediction.id"))
    model_name: Mapped[str] = mapped_column(String)
    create_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    prediction: Mapped["Prediction"] = relationship(back_populates="comments")


class Prediction(Base):
    __tablename__ = "prediction"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String, unique=True)

    comments: Mapped[list["Comment"]] = relationship(back_populates="prediction")


def init_db():
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        existing = set(db.scalars(select(Prediction.id)))
        for name, id_ in TEXT2ID.items():
            if id_ not in existing:
                db.add(Prediction(id=id_, name=name))
        db.commit()
