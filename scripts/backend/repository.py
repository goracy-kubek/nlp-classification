import logging

from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import joinedload

from scripts.backend.database import Comment, SessionLocal


def add_comment(text: str, prediction_id: int, model_name: str):
    db = SessionLocal()

    try:
        db_obj = Comment(text=text, prediction_id=prediction_id, model_name=model_name)
        db.add(db_obj)
        db.commit()
        db.refresh(db_obj)
    except SQLAlchemyError as e:
        db.rollback()
        logging.error(f"Database saving error: {e}")
    finally:
        db.close()


def clear_comments() -> int:
    """Delete all comments (the prediction classes stay). Returns how many were deleted."""
    db = SessionLocal()

    try:
        deleted = db.execute(delete(Comment)).rowcount
        db.commit()
        return deleted
    except SQLAlchemyError as e:
        db.rollback()
        logging.error(f"Database clearing error: {e}")
        raise
    finally:
        db.close()


def get_comments(limit: int = 100) -> list[dict]:
    """Latest comments first, as plain dicts so they can be used after the session closes."""
    db = SessionLocal()

    try:
        query = (
            select(Comment)
            .options(joinedload(Comment.prediction))
            .order_by(Comment.create_at.desc())
            .limit(limit)
        )
        return [
            {
                "id": c.id,
                "text": c.text,
                "prediction": c.prediction.name,
                "model_name": c.model_name,
                "create_at": c.create_at.isoformat(),
            }
            for c in db.scalars(query)
        ]
    except SQLAlchemyError as e:
        logging.error(f"Database reading error: {e}")
        return []
    finally:
        db.close()
