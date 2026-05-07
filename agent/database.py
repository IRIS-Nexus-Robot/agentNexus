"""
SQLAlchemy models and query helpers matching the iris_db schema (init.sql).

Key relations for the agent:
  users  --[user_roles]--> roles
  users  --[professor_rooms]--> rooms
"""
from sqlalchemy import (
    create_engine, text,
    Column, Integer, String, Boolean, DateTime, Float, JSON, Enum, Table, ForeignKey,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import settings

_url = (
    f"mysql+pymysql://{settings.db_user}:{settings.db_password}"
    f"@{settings.db_host}:{settings.db_port}/{settings.db_name}"
    f"?charset=utf8mb4"
)
engine = create_engine(_url, echo=False, pool_pre_ping=True)


class Base(DeclarativeBase):
    pass


# ── Association tables ────────────────────────────────────────────────────────

professor_rooms = Table(
    "professor_rooms", Base.metadata,
    Column("user_id", Integer, ForeignKey("users.id"), primary_key=True),
    Column("room_id", Integer, ForeignKey("rooms.id"), primary_key=True),
)

user_roles_table = Table(
    "user_roles", Base.metadata,
    Column("user_id", Integer, ForeignKey("users.id"), primary_key=True),
    Column("role_id", Integer, ForeignKey("roles.id"), primary_key=True),
)


# ── ORM models ────────────────────────────────────────────────────────────────

class Role(Base):
    __tablename__ = "roles"
    id   = Column(Integer, primary_key=True)
    name = Column(String(50), nullable=False, unique=True)
    users = relationship("User", secondary=user_roles_table, back_populates="roles")


class Room(Base):
    __tablename__ = "rooms"
    id          = Column(Integer, primary_key=True)
    code        = Column(String(20), nullable=False, unique=True)
    floor       = Column(Integer)
    description = Column(String(255))
    professors  = relationship("User", secondary=professor_rooms, back_populates="rooms")


class User(Base):
    __tablename__ = "users"
    id            = Column(Integer, primary_key=True)
    name          = Column(String(100), nullable=False)
    email         = Column(String(150), nullable=False, unique=True)
    password_hash = Column(String(255), nullable=False)
    created_at    = Column(DateTime)
    roles = relationship("Role", secondary=user_roles_table, back_populates="users")
    rooms = relationship("Room", secondary=professor_rooms, back_populates="professors")


# ── Query helpers ─────────────────────────────────────────────────────────────

def _is_professor(user: User) -> bool:
    return any(r.name == "professeur" for r in user.roles)


def find_teacher(name: str) -> list[dict]:
    """Find professors whose name contains the search term."""
    with Session(engine) as session:
        users = (
            session.query(User)
            .filter(User.name.ilike(f"%{name}%"))
            .all()
        )
        results = []
        for u in users:
            if _is_professor(u):
                results.append({
                    "id":    u.id,
                    "name":  u.name,
                    "email": u.email,
                    "rooms": [{"code": r.code, "floor": r.floor, "description": r.description} for r in u.rooms],
                })
        return results


def get_teacher_rooms(teacher_name: str) -> list[dict]:
    """Return the rooms associated with a professor."""
    results = find_teacher(teacher_name)
    if not results:
        return []
    rows = []
    for teacher in results:
        for room in teacher["rooms"]:
            rows.append({"teacher": teacher["name"], **room})
    return rows


def get_room_teachers(room_code: str) -> list[dict]:
    """Return professors assigned to a given room code."""
    with Session(engine) as session:
        rooms = (
            session.query(Room)
            .filter(Room.code.ilike(f"%{room_code}%"))
            .all()
        )
        rows = []
        for room in rooms:
            for prof in room.professors:
                rows.append({
                    "room":  room.code,
                    "floor": room.floor,
                    "description": room.description,
                    "teacher": prof.name,
                    "email":   prof.email,
                })
        return rows


def list_all_teachers() -> list[dict]:
    """Return all professors with their rooms."""
    with Session(engine) as session:
        users = session.query(User).all()
        results = []
        for u in users:
            if _is_professor(u):
                results.append({
                    "name":  u.name,
                    "email": u.email,
                    "rooms": [r.code for r in u.rooms],
                })
        return results
