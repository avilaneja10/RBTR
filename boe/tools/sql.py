
from boe.tools.base import Tool
from pathlib import Path
import sqlite3
import hashlib
import time

class GetSchemaTool(Tool):
    name = "get_schema"
    description = ("Call this when you want any information about the schema. If you call it without any table name "
    "it will give information about all the tables in the database. If with table, then it will return the schema of the "
    "table along with limit 3 rows to let you know about the data-types and what kind of information is stored in the columns. ")
    parameters = {"type": "object",
                  "properties": {"table": {"type": "string", "description": "A table name. Leave out to list all tables."}},
                  "required": []}

    def __init__(self, db_path: str, tokenizer) -> None:
        super().__init__(tokenizer)
        self.db_path = db_path
        self.db = Path(db_path).stem                     # the database name, like "california_schools"

    def _execute(self, args: dict) -> tuple[str, list[str], dict]:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            # Get all table names
            # TODO : We can move this to constructor rather than calling it everytime when this tool gets executed/
            tables = {}
            for name, sql in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'"):
                tables[name.lower()] = (name, sql) # Stores table name in lower -> (table name, create table command) 

            # See if the agent gave some specific table name
            table = args.get("table")
            # If not simply return all table names
            if not table:                                # no table asked: the list
                return "Tables: " + ", ".join(sorted(n for n, _ in tables.values())), [f"{self.db}.<tables>"], {}

            # If the table is not in the database that agent asked raise error and return to the agent
            if table.lower() not in tables:              # Tool.run() turns this into an error result
                raise ValueError(f"no table {table!r}. Tables: " + ", ".join(sorted(n for n, _ in tables.values())))

            # Fetch the schema of the table and along with that some example rows
            name, create = tables[table.lower()]
            # Removing extra spaces that generally comes from the sqlite3
            create = "\n".join(" ".join(line.split()) for line in create.splitlines() if line.strip())
            cur = conn.execute(f'SELECT * FROM "{name}" LIMIT 3')
            columns = [c[0] for c in cur.description]
            rows = cur.fetchall()
            output = create + "\n\nExample rows (" + ", ".join(columns) + "):\n" + "\n".join(str(r) for r in rows)
            return output, [f"{self.db}.{name}"], {"table": name}
        finally:
            conn.close()
            
    
class ExecuteSQLTool(Tool):
    name = "execute_sql"
    parameters = {"type": "object",
                  "properties": {"query": {"type": "string", "description": "One SQLite query."}},
                  "required": ["query"]}
    
    def __init__(self, db_path:str, tokenizer, timeout_s: float = 30.0, max_rows: int = 100) -> None:
        super().__init__(tokenizer)
        self.description = f"Run one SQLite query on the database and get the result rows (at most {max_rows} are shown)."
        self.db_path = db_path
        self.timeout_s = timeout_s
        self.max_rows = max_rows

    def _execute(self, args: dict) -> tuple[str, list[str], dict]:
        """ Here we run the query and for content keys we keep the hash of the output """
        # Get the query and if it is not str raise error, this wil be catched and sent to the agent
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("execute_sql needs a 'query' text")

        # Run SQL query on the database
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        deadline = time.monotonic() + self.timeout_s
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)   # stops a query past the deadline
        try:
            cur = conn.execute(query)
            columns = [c[0] for c in cur.description] if cur.description else []
            # These are just column names
            rows = cur.fetchall()
        except sqlite3.Error as e:
            # Returned, not raised: the key must hold the query too.
            # Here if we get error, there can be two cases : 
            # Case1 : The error is similar to what we had in previous steps like a column name has been wrong
            # Case2 : Timeout error because of another query which wasn't run earlier
            # Hence we append the query and error to create the hash for the content key
            error = "timeout" if time.monotonic() > deadline else f"{type(e).__name__}: {e}"
            key = self._hash(" ".join(query.lower().split()) + " | " + error)
            return f"Error: {error}", [key], {"error": error}
        finally:
            conn.close()

        # Convert the output to string, hash it and send back
        lines = [", ".join(columns)]
        for row in rows[:self.max_rows]:
            lines.append(str(row))
        if len(rows) > self.max_rows:
            lines.append(f"... {len(rows) - self.max_rows} more rows ({len(rows)} in total)")
        if not rows:
            lines.append("(no rows)")
        # We do normalize 
        return "\n".join(lines), [self._hash(self._normalize(rows))], {"rows": len(rows)}
    
    @staticmethod
    def _normalize(rows: list[tuple]) -> str:
        """So here we normalize the query results in two ways : 
        1. Float handling : So in case the query have exactly same output as previous query with one column change, with a precision diff, we will consider them same.
        2. Sorted queries : Say agent do SELECT * FROM table1 and then do SELECT * FROM table1 ORDER BY col1 both will be considered same. Since we are focusing on exploration, these two gives the same exploration things."""
        clean = []
        for row in rows:
            values = []
            for v in row:
                values.append(round(v, 6) if isinstance(v, float) else v)
            clean.append(repr(tuple(values)))
        return "\n".join(sorted(clean))
        
    @staticmethod
    def _hash(text: str) -> str:
        """A short fixed-size key for a long text."""
        return hashlib.sha1(text.encode()).hexdigest()[:16]
        
        