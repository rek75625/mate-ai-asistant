from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_file: str = Field(
        description="The exact filename from the context block (e.g., 'notes.txt')."
    )
    chunk_id: str = Field(
        description="The exact chunk_id from the context block (e.g., 'notes.txt_chunk_0')."
    )


class RAGResponse(BaseModel):
    answer: str = Field(
        description="The grounded answer based strictly on the context, or 'I don't know.' if unsupported."
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="List of source citations supporting the answer. Empty list if answering 'I don't know.'",
    )