"""I-BFM behavior-distillation components."""

from .model import StudentActor, StudentConfig
from .teacher_query import TeacherQuery

__all__ = ["StudentActor", "StudentConfig", "TeacherQuery"]
