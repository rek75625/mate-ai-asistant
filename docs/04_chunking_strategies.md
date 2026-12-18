# Document Chunking Strategies for RAG
Fixed-size character chunking splits text into uniform blocks of 500 to 1,000 characters with a 10% to 20% overlap so sentences cut at boundaries preserve context. Recursive character splitting splits hierarchically using markdown headers and newlines. Semantic chunking splits when embedding similarity between consecutive sentences drops.
