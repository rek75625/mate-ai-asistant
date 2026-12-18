# Prompt Grounding and Citation Rules
To prevent hallucinations, system prompts must instruct the model to answer using solely the retrieved chunks, attach exact source_file and chunk_id citations to every claim, and respond with 'I don't know.' with an empty citations list when context is insufficient.
