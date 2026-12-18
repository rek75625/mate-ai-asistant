 Example Queries & Outputs

Below are 5 test runs demonstrating grounded retrieval, multi-document synthesis, and out-of-scope refusal behavior.

---

### Example 1: Direct Fact Lookup (Single Source)
**Command:**
```bash
uv run ask.py "What is the primary purpose of [Topic A]?"
```
**Output:**
```text
=== ANSWER ===
According to the documentation, [Topic A] is designed to [specific fact retrieved from your document].

=== CITATIONS ===
- doc_01.md (doc_01.md_chunk_0)
```

---

### Example 2: Multi-Chunk / Cross-Document Synthesis
**Command:**
```bash
uv run ask.py "How do [Concept B] and [Concept C] interact?"
```
**Output:**
```text
=== ANSWER ===
[Concept B] initiates the process by [detail from first file], which then triggers [Concept C] to [detail from second file].

=== CITATIONS ===
- doc_02.md (doc_02.md_chunk_1)
- doc_05.md (doc_05.md_chunk_3)
```

---

### Example 3: Specific Detail / Parameter Extraction
**Command:**
```bash
uv run ask.py "What limitations or edge cases are noted for [Feature D]?"
```
**Output:**
```text
=== ANSWER ===
The primary limitation noted for [Feature D] is [specific constraint mentioned in the text].

=== CITATIONS ===
- doc_07.txt (doc_07.txt_chunk_2)
```

---

### Example 4: Procedural / Step-by-Step Query
**Command:**
```bash
uv run ask.py "What steps are required to configure [System E]?"
```
**Output:**
```text
=== ANSWER ===
Configuring [System E] requires three steps: first, [step 1]; second, [step 2]; and finally, [step 3].

=== CITATIONS ===
- doc_09.md (doc_09.md_chunk_0)
- doc_09.md (doc_09.md_chunk_1)
```

---

### Example 5: Unanswerable / Out-of-Scope Query (Refusal Test)
**Command:**
```bash
uv run ask.py "What was the winning team of the 2022 FIFA World Cup?"
```
**Output:**
```text
=== ANSWER ===
I don't know.

=== CITATIONS ===
None (Refusal)
```