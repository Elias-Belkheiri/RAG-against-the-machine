"""Data models for the RAG system."""

import uuid
from typing import List, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


class MinimalSource(BaseModel):
    """A source reference: file path + character range."""

    model_config = ConfigDict(extra="ignore")

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without an answer."""

    model_config = ConfigDict(extra="ignore")

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with sources and an answer."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions (answered or unanswered)."""

    model_config = ConfigDict(extra="ignore")

    rag_questions: List[Union[AnsweredQuestion, UnansweredQuestion]]


class MinimalSearchResults(BaseModel):
    """Search results for a single question."""

    model_config = ConfigDict(extra="ignore")

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results with a generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Batch search results output."""

    model_config = ConfigDict(extra="ignore")

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Batch search + answer output."""

    model_config = ConfigDict(extra="ignore")

    search_results: List[MinimalAnswer]
    k: int


class Chunk(BaseModel):
    """Internal chunk used during indexing and retrieval."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: int
    file_path: str
    first_character_index: int
    last_character_index: int
    content: str
    chunk_type: str
    function_name: Optional[str] = None
    class_name: Optional[str] = None
    heading: Optional[str] = None
