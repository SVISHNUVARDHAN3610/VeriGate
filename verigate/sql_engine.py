"""Federated SQL execution engine with Trino dialect transpilation and RBAC."""

import importlib.util
import re
import sqlite3
from typing import Any, Dict, List, Optional, Set, Tuple

from verigate.schemas import SQLResult, VisibilityStatus

TABLE_SCHEMAS: Dict[str, List[Tuple[str, str]]] = {
    "revenue_orders": [
        ("order_id", "TEXT"),
        ("region", "TEXT"),
        ("segment", "TEXT"),
        ("order_date", "TEXT"),
        ("amount_usd", "REAL"),
        ("margin_pct", "REAL"),
        ("customer_tier", "TEXT"),
        ("sales_rep_email", "TEXT"),
    ],
    "customer_accounts": [
        ("account_id", "TEXT"),
        ("account_name", "TEXT"),
        ("region", "TEXT"),
        ("arr_usd", "REAL"),
        ("churn_risk_score", "REAL"),
        ("ssn_hash", "TEXT"),
        ("support_tier", "TEXT"),
    ],
    "fraud_incidents": [
        ("incident_id", "TEXT"),
        ("account_id", "TEXT"),
        ("region", "TEXT"),
        ("incident_date", "TEXT"),
        ("loss_usd", "REAL"),
        ("ml_risk_score", "REAL"),
        ("claim_status", "TEXT"),
        ("investigator_notes", "TEXT"),
    ],
}

RBAC_POLICIES: Dict[str, Dict[str, Any]] = {
    "admin": {
        "allowed_regions": None,
        "masked_columns": set(),
    },
    "analyst_emea": {
        "allowed_regions": ["EMEA"],
        "masked_columns": {"margin_pct", "ssn_hash", "investigator_notes"},
    },
    "finance_viewer": {
        "allowed_regions": None,
        "masked_columns": {
            "ml_risk_score",
            "investigator_notes",
            "ssn_hash",
            "sales_rep_email",
        },
    },
    "support_agent": {
        "allowed_regions": None,
        "masked_columns": {
            "amount_usd",
            "margin_pct",
            "arr_usd",
            "ssn_hash",
            "loss_usd",
        },
    },
}

_FORBIDDEN_SQL_KEYWORDS: Set[str] = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "GRANT",
    "REVOKE",
    "MERGE",
    "CALL",
    "EXEC",
    "EXECUTE",
}

_REVENUE_ORDERS_SEED: List[Tuple[Any, ...]] = [
    ("ORD-1001", "NA", "Enterprise", "2026-01-12", 240000.0, 0.34, "Platinum", "alex.chen@acme.io"),
    ("ORD-1002", "EMEA", "Enterprise", "2026-01-18", 185000.0, 0.31, "Platinum", "elena.rossi@acme.io"),
    ("ORD-1003", "APAC", "Mid-Market", "2026-01-25", 92000.0, 0.28, "Gold", "kenji.sato@acme.io"),
    ("ORD-1004", "LATAM", "SMB", "2026-02-04", 34000.0, 0.22, "Silver", "sofia.lima@acme.io"),
    ("ORD-1005", "NA", "Mid-Market", "2026-02-14", 115000.0, 0.29, "Gold", "marcus.lee@acme.io"),
    ("ORD-1006", "EMEA", "Mid-Market", "2026-02-22", 128000.0, 0.30, "Gold", "lukas.weber@acme.io"),
    ("ORD-1007", "APAC", "Enterprise", "2026-03-03", 310000.0, 0.37, "Platinum", "priya.nair@acme.io"),
    ("ORD-1008", "NA", "Enterprise", "2026-03-19", 275000.0, 0.36, "Platinum", "alex.chen@acme.io"),
    ("ORD-1009", "EMEA", "SMB", "2026-04-08", 48000.0, 0.24, "Silver", "claire.dubois@acme.io"),
    ("ORD-1010", "LATAM", "Mid-Market", "2026-04-21", 76000.0, 0.26, "Gold", "sofia.lima@acme.io"),
    ("ORD-1011", "NA", "SMB", "2026-05-11", 52000.0, 0.23, "Silver", "marcus.lee@acme.io"),
    ("ORD-1012", "EMEA", "Enterprise", "2026-05-27", 215000.0, 0.33, "Platinum", "elena.rossi@acme.io"),
    ("ORD-1013", "APAC", "SMB", "2026-06-09", 41000.0, 0.21, "Silver", "kenji.sato@acme.io"),
    ("ORD-1014", "NA", "Enterprise", "2026-06-24", 350000.0, 0.39, "Platinum", "alex.chen@acme.io"),
    ("ORD-1015", "EMEA", "Mid-Market", "2026-07-15", 142000.0, 0.29, "Gold", "lukas.weber@acme.io"),
    ("ORD-1016", "LATAM", "Enterprise", "2026-07-29", 160000.0, 0.32, "Platinum", "diego.ruiz@acme.io"),
    ("ORD-1017", "APAC", "Enterprise", "2026-08-12", 290000.0, 0.35, "Platinum", "priya.nair@acme.io"),
    ("ORD-1018", "NA", "Mid-Market", "2026-08-26", 132000.0, 0.30, "Gold", "marcus.lee@acme.io"),
    ("ORD-1019", "EMEA", "Enterprise", "2026-09-07", 260000.0, 0.35, "Platinum", "elena.rossi@acme.io"),
    ("ORD-1020", "APAC", "Mid-Market", "2026-09-19", 104000.0, 0.27, "Gold", "kenji.sato@acme.io"),
    ("ORD-1021", "NA", "Enterprise", "2026-10-05", 390000.0, 0.41, "Platinum", "alex.chen@acme.io"),
    ("ORD-1022", "EMEA", "SMB", "2026-10-16", 55000.0, 0.25, "Silver", "claire.dubois@acme.io"),
    ("ORD-1023", "LATAM", "Mid-Market", "2026-10-28", 88000.0, 0.27, "Gold", "diego.ruiz@acme.io"),
    ("ORD-1024", "NA", "Mid-Market", "2026-11-10", 145000.0, 0.31, "Gold", "marcus.lee@acme.io"),
]

_CUSTOMER_ACCOUNTS_SEED: List[Tuple[Any, ...]] = [
    ("ACC-001", "NorthStar Financial", "NA", 1250000.0, 0.18, "sha256:9f8a1b01", "Enterprise"),
    ("ACC-002", "Vanguard Logistics", "NA", 680000.0, 0.42, "sha256:7c2d4e02", "Priority"),
    ("ACC-003", "Summit Retail Corp", "NA", 420000.0, 0.76, "sha256:3b1f9a03", "Standard"),
    ("ACC-004", "Pacific BioLabs", "NA", 910000.0, 0.24, "sha256:8e4c2d04", "Enterprise"),
    ("ACC-005", "NordicGrid Energy", "EMEA", 1120000.0, 0.21, "sha256:5a7b8c05", "Enterprise"),
    ("ACC-006", "Alpine Pharma AG", "EMEA", 790000.0, 0.35, "sha256:2d9e1f06", "Priority"),
    ("ACC-007", "Thames Clearing House", "EMEA", 1480000.0, 0.14, "sha256:4f6a3b07", "Enterprise"),
    ("ACC-008", "Iberia Mobility SL", "EMEA", 310000.0, 0.68, "sha256:1c8d5e08", "Standard"),
    ("ACC-009", "Kyoto Robotics KK", "APAC", 980000.0, 0.29, "sha256:6b3c9d09", "Enterprise"),
    ("ACC-010", "Meridian Telecom SG", "APAC", 640000.0, 0.54, "sha256:0e7f2a10", "Priority"),
    ("ACC-011", "Southern Cross Mining", "APAC", 510000.0, 0.61, "sha256:9a1b4c11", "Standard"),
    ("ACC-012", "Bengaluru Cloud Systems", "APAC", 860000.0, 0.19, "sha256:8c5d6e12", "Enterprise"),
    ("ACC-013", "Andes FinTech SA", "LATAM", 540000.0, 0.47, "sha256:7d2e3f13", "Priority"),
    ("ACC-014", "Solaria Energy Brasil", "LATAM", 720000.0, 0.31, "sha256:4a9b1c14", "Enterprise"),
    ("ACC-015", "Caribe Payments Ltd", "LATAM", 290000.0, 0.82, "sha256:3e6f7a15", "Standard"),
    ("ACC-016", "Patagonia Freight", "LATAM", 370000.0, 0.58, "sha256:2b4c8d16", "Standard"),
]

_FRAUD_INCIDENTS_SEED: List[Tuple[Any, ...]] = [
    ("INC-501", "ACC-001", "NA", "2026-01-20", 45000.0, 0.91, "verified_claim", "Confirmed wire spoof via compromised vendor token."),
    ("INC-502", "ACC-002", "NA", "2026-02-11", 18500.0, 0.84, "under_review", "Awaiting customer affidavit on ACH reversal."),
    ("INC-503", "ACC-003", "NA", "2026-03-14", 62000.0, 0.95, "verified_claim", "Credential stuffing confirmed from anomalous ASN."),
    ("INC-504", "ACC-004", "NA", "2026-05-02", 9500.0, 0.42, "dismissed", "False positive triggered by CFO travel login."),
    ("INC-505", "ACC-005", "EMEA", "2026-02-28", 53000.0, 0.89, "verified_claim", "SEPA payout redirected; bank recall initiated."),
    ("INC-506", "ACC-006", "EMEA", "2026-04-17", 27000.0, 0.82, "ml_flagged", "High ML score but customer has not filed claim."),
    ("INC-507", "ACC-007", "EMEA", "2026-06-30", 81000.0, 0.93, "verified_claim", "API key exfiltration traced to CI runner."),
    ("INC-508", "ACC-008", "EMEA", "2026-08-19", 12000.0, 0.55, "dismissed", "Duplicate invoice test run by partner sandbox."),
    ("INC-509", "ACC-009", "APAC", "2026-03-22", 39000.0, 0.87, "verified_claim", "Compromised OAuth refresh token revoked."),
    ("INC-510", "ACC-010", "APAC", "2026-05-25", 24000.0, 0.81, "ml_flagged", "Velocity anomaly detected; ops review pending."),
    ("INC-511", "ACC-011", "APAC", "2026-07-11", 74000.0, 0.94, "verified_claim", "Unauthorized bulk export and refund loop."),
    ("INC-512", "ACC-012", "APAC", "2026-09-09", 6500.0, 0.36, "dismissed", "Legitimate load test from staging subnet."),
    ("INC-513", "ACC-013", "LATAM", "2026-04-05", 31000.0, 0.88, "verified_claim", "Card-testing burst confirmed by issuer."),
    ("INC-514", "ACC-014", "LATAM", "2026-06-14", 19000.0, 0.79, "under_review", "Borderline ML score; requesting invoice logs."),
    ("INC-515", "ACC-015", "LATAM", "2026-08-29", 58000.0, 0.92, "verified_claim", "Account takeover via SIM swap confirmed."),
    ("INC-516", "ACC-016", "LATAM", "2026-10-12", 14500.0, 0.83, "ml_flagged", "Automated flag on cross-border payout spike."),
]


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Remove string literals and comments to safely inspect SQL keywords/identifiers."""
    no_line_comments = re.sub(r"--[^\n]*", " ", sql)
    no_block_comments = re.sub(r"/\*.*?\*/", " ", no_line_comments, flags=re.DOTALL)
    no_single_quotes = re.sub(r"'(?:''|[^'])*'", "''", no_block_comments)
    return no_single_quotes


class FederatedSQLEngine:
    """Simulated federated SQL engine with Trino transpilation and RBAC enforcement."""

    def __init__(self, use_duckdb: bool = True) -> None:
        has_duckdb = importlib.util.find_spec("duckdb") is not None
        has_sqlglot = importlib.util.find_spec("sqlglot") is not None
        self._use_duckdb = bool(use_duckdb and has_duckdb and has_sqlglot)
        self.backend: str = "duckdb" if self._use_duckdb else "sqlite"

        self._role_conns: Dict[str, Any] = {}
        if self._use_duckdb:
            import duckdb  # type: ignore

            for role in RBAC_POLICIES:
                conn = duckdb.connect(":memory:")
                self._populate_role_db(conn, role)
                self._role_conns[role] = conn
        else:
            for role in RBAC_POLICIES:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._populate_role_db(conn, role)
                self._role_conns[role] = conn

    def _populate_role_db(self, conn: Any, role: str) -> None:
        policy = RBAC_POLICIES[role]
        allowed_regions: Optional[List[str]] = policy["allowed_regions"]
        masked_columns: Set[str] = policy["masked_columns"]

        datasets = {
            "revenue_orders": _REVENUE_ORDERS_SEED,
            "customer_accounts": _CUSTOMER_ACCOUNTS_SEED,
            "fraud_incidents": _FRAUD_INCIDENTS_SEED,
        }

        for table_name, cols in TABLE_SCHEMAS.items():
            col_defs = ", ".join(f"{col_name} {col_type}" for col_name, col_type in cols)
            conn.execute(f"CREATE TABLE {table_name} ({col_defs})")

            col_names = [c[0] for c in cols]
            region_idx = col_names.index("region")
            masked_indices = {i for i, c in enumerate(col_names) if c in masked_columns}

            filtered_rows: List[Tuple[Any, ...]] = []
            for row in datasets[table_name]:
                if allowed_regions is not None and row[region_idx] not in allowed_regions:
                    continue
                if masked_indices:
                    row = tuple(None if i in masked_indices else val for i, val in enumerate(row))
                filtered_rows.append(row)

            placeholders = ", ".join(["?"] * len(col_names))
            insert_sql = f"INSERT INTO {table_name} VALUES ({placeholders})"
            if self._use_duckdb:
                conn.executemany(insert_sql, filtered_rows)
            else:
                conn.executemany(insert_sql, filtered_rows)
                conn.commit()

    def transpile_trino(self, sql: str) -> str:
        """Transpile Trino-dialect SQL to the active backend dialect (DuckDB or SQLite)."""
        cleaned = sql.strip().rstrip(";").strip()
        if self._use_duckdb:
            import sqlglot  # type: ignore

            return sqlglot.transpile(cleaned, read="trino", write="duckdb")[0]

        out = cleaned

        # APPROX_DISTINCT(expr) -> COUNT(DISTINCT expr)
        out = re.sub(
            r"\bAPPROX_DISTINCT\s*\(",
            "COUNT(DISTINCT ",
            out,
            flags=re.IGNORECASE,
        )

        # DATE_TRUNC('unit', expr) -> SQLite strftime/date equivalent
        def _replace_date_trunc(match: re.Match[str]) -> str:
            unit = match.group(1).lower()
            expr = match.group(2).strip()
            if unit == "month":
                return f"strftime('%Y-%m-01', {expr})"
            if unit == "year":
                return f"strftime('%Y-01-01', {expr})"
            if unit == "day":
                return f"date({expr})"
            if unit == "quarter":
                return (
                    f"(strftime('%Y', {expr}) || '-Q' || "
                    f"((CAST(strftime('%m', {expr}) AS INTEGER) - 1) / 3 + 1))"
                )
            return f"date({expr})"

        out = re.sub(
            r"\bDATE_TRUNC\s*\(\s*'([a-zA-Z]+)'\s*,\s*([^)]+?)\s*\)",
            _replace_date_trunc,
            out,
            flags=re.IGNORECASE,
        )

        # TRY_CAST(expr AS type) -> CAST(expr AS type)
        out = re.sub(r"\bTRY_CAST\s*\(", "CAST(", out, flags=re.IGNORECASE)

        # Map Trino data types inside CAST(... AS <type>) to SQLite types
        type_map = {
            "VARCHAR": "TEXT",
            "CHAR": "TEXT",
            "DOUBLE": "REAL",
            "FLOAT": "REAL",
            "DECIMAL": "REAL",
            "BIGINT": "INTEGER",
            "INT": "INTEGER",
            "SMALLINT": "INTEGER",
            "TINYINT": "INTEGER",
            "BOOLEAN": "INTEGER",
        }

        def _replace_cast_type(match: re.Match[str]) -> str:
            raw_type = match.group(1).upper()
            mapped = type_map.get(raw_type, raw_type)
            return f"AS {mapped}"

        out = re.sub(
            r"\bAS\s+(VARCHAR|CHAR|DOUBLE|FLOAT|DECIMAL|BIGINT|INT|SMALLINT|TINYINT|BOOLEAN)(?:\s*\([^)]*\))?",
            _replace_cast_type,
            out,
            flags=re.IGNORECASE,
        )

        # CURRENT_DATE - INTERVAL 'N' DAY/MONTH/YEAR -> date(CURRENT_DATE, '-N days')
        def _replace_interval(match: re.Match[str]) -> str:
            sign = match.group(1)
            amount = match.group(2)
            unit = match.group(3).lower()
            if not unit.endswith("s"):
                unit += "s"
            return f"date(CURRENT_DATE, '{sign}{amount} {unit}')"

        out = re.sub(
            r"\bCURRENT_DATE\s*([+-])\s*INTERVAL\s*'(\d+)'\s*(DAY|MONTH|YEAR)S?\b",
            _replace_interval,
            out,
            flags=re.IGNORECASE,
        )

        # ILIKE -> LIKE (SQLite LIKE is case-insensitive for ASCII)
        out = re.sub(r"\bILIKE\b", "LIKE", out, flags=re.IGNORECASE)

        return out

    def get_visible_schema(self, user_role: str) -> Dict[str, List[str]]:
        """Return visible tables and columns for a given RBAC role."""
        if user_role not in RBAC_POLICIES:
            return {}
        masked: Set[str] = RBAC_POLICIES[user_role]["masked_columns"]
        return {
            table: [col for col, _ in cols if col not in masked]
            for table, cols in TABLE_SCHEMAS.items()
        }

    def _referenced_tables(self, stripped_sql: str) -> List[str]:
        lowered = stripped_sql.lower()
        return [
            table
            for table in TABLE_SCHEMAS
            if re.search(rf"\b{re.escape(table)}\b", lowered)
        ]

    def get_hidden_columns(self, sql: str, user_role: str) -> List[str]:
        """Identify masked columns touched by the SQL query for the given user role."""
        if user_role not in RBAC_POLICIES:
            return []
        masked: Set[str] = RBAC_POLICIES[user_role]["masked_columns"]
        if not masked:
            return []

        stripped = _strip_sql_literals_and_comments(sql)
        lowered = stripped.lower()
        hidden: List[str] = []

        # Explicitly referenced masked columns
        for col in sorted(masked):
            if re.search(rf"(?<![a-z0-9_]){re.escape(col)}(?![a-z0-9_])", lowered):
                hidden.append(col)

        # Wildcard SELECT * / table.* on tables that contain masked columns
        has_wildcard = bool(re.search(r"\bSELECT\b.*?\*", stripped, flags=re.IGNORECASE | re.DOTALL))
        # Exclude COUNT(*) as the only star
        star_without_count = re.sub(r"\bCOUNT\s*\(\s*\*\s*\)", "", stripped, flags=re.IGNORECASE)
        if has_wildcard and "*" in star_without_count:
            for table in self._referenced_tables(stripped):
                for col, _ in TABLE_SCHEMAS[table]:
                    if col in masked and col not in hidden:
                        hidden.append(col)

        return sorted(hidden)

    def _validate_read_only(self, sql: str) -> Optional[str]:
        """Validate that SQL is a single read-only SELECT/WITH statement."""
        if not sql or not sql.strip():
            return "Empty SQL query."

        stripped = _strip_sql_literals_and_comments(sql).strip().rstrip(";").strip()
        if not stripped:
            return "Empty SQL query."

        # Reject multi-statement queries
        if ";" in stripped:
            return "Multiple SQL statements are not permitted."

        # Must begin with SELECT or WITH
        first_token_match = re.match(r"^\s*([a-zA-Z_]+)", stripped)
        if not first_token_match or first_token_match.group(1).upper() not in {"SELECT", "WITH"}:
            return "Only read-only SELECT queries are permitted."

        # Reject any DDL/DML keywords anywhere in the statement
        tokens = set(re.findall(r"\b[A-Za-z_]+\b", stripped.upper()))
        blocked = sorted(tokens.intersection(_FORBIDDEN_SQL_KEYWORDS))
        if blocked:
            return f"Forbidden DDL/DML keyword(s) detected: {', '.join(blocked)}."

        return None

    def _run_on_conn(self, conn: Any, sql: str) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        cursor = conn.execute(sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        rows = [tuple(row) for row in cursor.fetchall()]
        return columns, rows

    def execute(self, sql: str, user_role: str = "admin") -> SQLResult:
        """Execute a read-only Trino SQL query under the specified user's RBAC policy."""
        if user_role not in RBAC_POLICIES:
            return SQLResult(
                success=False,
                sql_executed=sql,
                visibility_status=VisibilityStatus.DENIED,
                error=f"Unknown user role: '{user_role}'.",
            )

        validation_error = self._validate_read_only(sql)
        if validation_error is not None:
            return SQLResult(
                success=False,
                sql_executed=sql,
                visibility_status=VisibilityStatus.DENIED,
                error=validation_error,
            )

        transpiled = self.transpile_trino(sql)
        hidden_columns = self.get_hidden_columns(sql, user_role)

        try:
            columns, rows = self._run_on_conn(self._role_conns[user_role], transpiled)
        except Exception as exc:
            return SQLResult(
                success=False,
                sql_executed=transpiled,
                visibility_status=VisibilityStatus.DENIED,
                hidden_columns=hidden_columns,
                error=str(exc),
            )

        visibility_status = VisibilityStatus.FULL
        if hidden_columns:
            visibility_status = VisibilityStatus.PARTIAL_VISIBILITY
        elif RBAC_POLICIES[user_role]["allowed_regions"] is not None:
            # Check if row-level filtering hid rows relative to admin execution
            try:
                _, admin_rows = self._run_on_conn(self._role_conns["admin"], transpiled)
                if rows != admin_rows:
                    visibility_status = VisibilityStatus.PARTIAL_VISIBILITY
            except Exception:
                visibility_status = VisibilityStatus.PARTIAL_VISIBILITY

        return SQLResult(
            success=True,
            sql_executed=transpiled,
            columns=columns,
            rows=rows,
            visibility_status=visibility_status,
            hidden_columns=hidden_columns,
            error=None,
        )

    def execute_golden(self, sql: str) -> SQLResult:
        """Execute golden reference SQL with full admin visibility."""
        return self.execute(sql, user_role="admin")
