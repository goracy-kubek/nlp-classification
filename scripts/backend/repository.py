import logging

from sqlalchemy.exc import SQLAlchemyError

from scripts.backend.database import SessionLocal, Comment

def add_comment(text: str, prediction_id: int):
    db = SessionLocal()

    try:
        db_obj = Comment(text=text, prediction_id=prediction_id)
        db.add(db_obj)
        db.commit()
        db.refresh(db_obj)
    except SQLAlchemyError as e:
        db.rollback()
        logging.error(f"Database saving error: {e}")
    finally:
        db.close()