import sqlite3
import os

DB_NAME = "voters.db"


# =========================================================
# CONNECT DATABASE
# =========================================================

def connect_db():
    return sqlite3.connect(DB_NAME)


# =========================================================
# CREATE TABLES
# =========================================================

def create_table():

    conn = connect_db()
    cursor = conn.cursor()

    # ---------------- VOTERS ----------------

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS voters (

        voter_id TEXT PRIMARY KEY,

        name TEXT,

        email TEXT,

        phone TEXT,

        template BLOB,

        user_salt TEXT,

        has_voted INTEGER DEFAULT 0,

        registered INTEGER DEFAULT 0
    )
    """)

    # ---------------- CANDIDATES ----------------

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS candidates (

        voter_id TEXT PRIMARY KEY,

        name TEXT,

        email TEXT,

        phone TEXT,

        party TEXT,

        template BLOB,

        user_salt TEXT,

        status TEXT DEFAULT 'pending'
    )
    """)

    # ---------------- VOTES ----------------

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS votes (

        voter_id TEXT PRIMARY KEY,

        name TEXT NOT NULL,

        party TEXT NOT NULL,

        votes INTEGER DEFAULT 0,

        FOREIGN KEY(voter_id)
        REFERENCES candidates(voter_id)
    )
    """)

    conn.commit()
    conn.close()

    print("✅ Database tables created")


# =========================================================
# INSERT / REGISTER USER
# =========================================================
def insert_user(
    voter_id,
    name,
    email,
    phone,
    encrypted_template,
    user_salt
):
    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE voters
        SET
            name = ?,
            email = ?,
            phone = ?,
            template = ?,
            user_salt = ?,
            registered = 1
        WHERE LOWER(voter_id) = LOWER(?)
    """, (
        name,
        email,
        phone,
        encrypted_template,
        user_salt,
        voter_id
    ))

    conn.commit()
    conn.close()

    print(f"✅ User registered: {voter_id}")
# =========================================================
# GET ALL VOTERS
# =========================================================

def get_all_users():

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            voter_id,
            name,
            template,
            user_salt
        FROM voters
        WHERE registered = 1
    """)

    users = cursor.fetchall()

    conn.close()

    return users


# =========================================================
# GET USER SALT
# =========================================================

def get_user_salt(voter_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT user_salt
        FROM voters
        WHERE LOWER(voter_id) = LOWER(?)
    """, (voter_id,))

    row = cursor.fetchone()

    conn.close()

    if row:
        return row[0]

    return None


# =========================================================
# CHECK VOTER EXISTS
# =========================================================

def voter_exists(voter_id):

    conn = connect_db()
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM voters
        WHERE LOWER(voter_id) = LOWER(?)
    """, (voter_id,))

    voter = cursor.fetchone()

    conn.close()

    return voter


# =========================================================
# CHECK REGISTERED
# =========================================================

def is_registered(voter_id):

    conn = connect_db()
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT registered
        FROM voters
        WHERE LOWER(voter_id) = LOWER(?)
    """, (voter_id,))

    row = cursor.fetchone()

    conn.close()

    if row:
        return row["registered"] == 1

    return False


# =========================================================
# MARK VOTED
# =========================================================

def mark_voted(voter_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE voters
        SET has_voted = 1
        WHERE LOWER(voter_id) = LOWER(?)
    """, (voter_id,))

    conn.commit()
    conn.close()

    print(f"✅ Vote marked for {voter_id}")


# =========================================================
# CHECK WHETHER USER VOTED
# =========================================================

def has_user_voted(voter_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT has_voted
        FROM voters
        WHERE LOWER(voter_id) = LOWER(?)
    """, (voter_id,))

    row = cursor.fetchone()

    conn.close()

    if row:
        return row[0] == 1

    return False


# =========================================================
# INSERT CANDIDATE
# =========================================================

def insert_candidate(
    voter_id,
    name,
    email,
    phone,
    party,
    encoding,
    user_salt
):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO candidates
        (
            voter_id,
            name,
            email,
            phone,
            party,
            template,
            user_salt,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        voter_id,
        name,
        email,
        phone,
        party,
        encoding,
        user_salt,
        "pending"
    ))

    conn.commit()
    conn.close()

    print(f"✅ Candidate saved: {name}")


# =========================================================
# GET APPROVED CANDIDATES
# =========================================================

def get_candidates():

    conn = connect_db()
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            name,
            party
        FROM candidates
        WHERE status = 'approved'
    """)

    rows = cursor.fetchall()

    conn.close()

    candidates = []

    for row in rows:

        candidates.append({
            "name": row["name"],
            "party": row["party"],
            "symbol": "🗳️"
        })

    return candidates


# =========================================================
# UPDATE CANDIDATE STATUS
# =========================================================

def update_candidate_status(voter_id, status):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE candidates
        SET status = ?
        WHERE voter_id = ?
    """, (
        status,
        voter_id
    ))

    if status.lower() == "approved":

        cursor.execute("""
            INSERT OR IGNORE INTO votes
            (
                voter_id,
                name,
                party,
                votes
            )

            SELECT
                voter_id,
                name,
                party,
                0

            FROM candidates

            WHERE voter_id = ?
            AND status = 'approved'
        """, (voter_id,))

    conn.commit()
    conn.close()

    print(
        f"✅ Candidate status updated: "
        f"{voter_id} → {status}"
    )


# =========================================================
# GET CANDIDATE STATUS
# =========================================================

def get_candidate_status(voter_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT status
        FROM candidates
        WHERE voter_id = ?
    """, (voter_id,))

    row = cursor.fetchone()

    conn.close()

    if row:
        return row[0]

    return None


# =========================================================
# CAST VOTE
# =========================================================

def cast_vote(candidate_voter_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE votes
        SET votes = votes + 1
        WHERE voter_id = ?
    """, (candidate_voter_id,))

    conn.commit()
    conn.close()


# =========================================================
# GET RESULTS
# =========================================================

def get_results():

    conn = connect_db()
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            voter_id,
            name,
            party,
            votes
        FROM votes
        ORDER BY votes DESC
    """)

    results = cursor.fetchall()

    conn.close()

    return results


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    create_table()

    print("✅ Database setup complete")