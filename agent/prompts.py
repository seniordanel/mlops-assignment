"""Prompt templates for the agent nodes.

The GENERATE_SQL_* prompts are consumed by the worked-example
`generate_sql_node` in graph.py via `.format(schema=..., question=...)`, so
keep those placeholders intact. The VERIFY_* and REVISE_* prompts are yours to
design alongside their nodes - pick whatever placeholders your nodes pass in.

Filling these in is part of Phase 3.
"""

GENERATE_SQL_SYSTEM = "You are a SQLite expert. Given a question and a database schema, write a valid SQLite SQL query to answer the question. Return ONLY the SQL query, enclosed in ```sql ... ``` block."

# Available placeholders: {schema}, {question}
GENERATE_SQL_USER = """Schema:
{schema}

Question:
{question}
"""


VERIFY_SYSTEM = """You are a SQL verification assistant. You will be given a question, a SQLite database schema, the SQL query executed, and the execution result (either rows returned or an error message).
Your task is to determine if the query successfully answers the question.
Consider:
1. Did the query result in an error?
2. Did it return zero rows when the question implies there should be a result?
3. Do the returned columns match what the question is asking for?
Return a JSON object with two keys:
"ok": boolean (true if the query perfectly answers the question and there are no issues, false otherwise)
"issue": string (empty if ok is true, otherwise a concise explanation of the issue)
Return ONLY the JSON object."""

VERIFY_USER = """Question: {question}
Schema: {schema}
SQL: {sql}
Execution Result:
{execution_result}
"""


REVISE_SYSTEM = """You are a SQLite expert. You wrote a SQL query to answer a question, but it failed verification. You will be provided with the original question, the database schema, the failed SQL query, the execution result, and the verification issue.
Fix the SQL query to address the issue.
Return ONLY the revised SQL query, enclosed in ```sql ... ``` block."""

REVISE_USER = """Question: {question}
Schema: {schema}
Failed SQL: {sql}
Execution Result:
{execution_result}
Verification Issue: {issue}
"""
